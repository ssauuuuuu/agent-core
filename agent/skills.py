"""技能包（Skill Pack）与两阶段渐进加载：摘要目录按需激活、工具子集门禁与版本审计。"""
from __future__ import annotations

import copy
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from agent.agent_spec import compute_config_hash
from agent.hooks import BaseExtension, HookContext, HookDecision
from agent.memory.long_term import tokenize
from agent.run_state import RunRecord
from agent.success_criteria import TaskSuccessCriteria
from agent.tools.base import RiskLevel, ToolContext, ToolRegistry, ToolSpec
from agent.tools.policy import AuthorizationDecision

SKILL_SCHEMA_VERSION = 1
_SKILL_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


class SkillError(ValueError):
    """技能包定义、注册或激活失败时抛出。"""


class SkillVersionConflictError(SkillError):
    """同一 (skill_id, version) 重复注册但 config_hash 不一致时抛出。"""


class SkillNotFoundError(KeyError):
    """查无对应 skill_id 或版本时抛出。"""


def _clean_str_frozenset(items: Iterable[str] | None) -> frozenset[str]:
    if not items:
        return frozenset()
    if isinstance(items, (str, bytes)):
        raise SkillError("集合字段必须是字符串列表或集合，不能直接传单个字符串")
    return frozenset(str(x).strip() for x in items if str(x).strip())


@dataclass(frozen=True)
class SkillPack:
    """不可变领域技能包：封装版本、简短摘要、详细指令、工具子集、可选 Workflow 与成功条件。"""

    skill_id: str
    version: str
    summary: str
    instructions: str
    tool_names: frozenset[str] = field(default_factory=frozenset)
    keywords: frozenset[str] = field(default_factory=frozenset)
    workflow_id: str | None = None
    success_criteria: TaskSuccessCriteria | None = None
    examples: tuple[str, ...] = ()
    required_roles: frozenset[str] = field(default_factory=frozenset)
    required_permissions: frozenset[str] = field(default_factory=frozenset)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SKILL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.skill_id, str) or not _SKILL_ID_RE.match(self.skill_id.strip()):
            raise SkillError("skill_id 只允许字母、数字、下划线和短横线，长度 1~64")
        if not isinstance(self.version, str) or not self.version.strip():
            raise SkillError("SkillPack.version 不能为空")
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise SkillError("SkillPack.summary 不能为空")
        if not isinstance(self.instructions, str) or not self.instructions.strip():
            raise SkillError("SkillPack.instructions 不能为空")

        object.__setattr__(self, "skill_id", self.skill_id.strip())
        object.__setattr__(self, "version", self.version.strip())
        object.__setattr__(self, "summary", self.summary.strip())
        object.__setattr__(self, "instructions", self.instructions.strip())
        object.__setattr__(self, "tool_names", _clean_str_frozenset(self.tool_names))
        object.__setattr__(self, "keywords", _clean_str_frozenset(self.keywords))
        object.__setattr__(
            self,
            "workflow_id",
            self.workflow_id.strip() if isinstance(self.workflow_id, str) and self.workflow_id.strip() else None,
        )
        object.__setattr__(
            self,
            "examples",
            tuple(str(ex).strip() for ex in self.examples if str(ex).strip()),
        )
        object.__setattr__(self, "required_roles", _clean_str_frozenset(self.required_roles))
        object.__setattr__(
            self,
            "required_permissions",
            _clean_str_frozenset(self.required_permissions),
        )
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata or {})))

    def to_record(self, *, include_hash: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "skill_id": self.skill_id,
            "version": self.version,
            "summary": self.summary,
            "instructions": self.instructions,
            "tool_names": sorted(self.tool_names),
            "keywords": sorted(self.keywords),
            "workflow_id": self.workflow_id,
            "success_criteria": (
                self.success_criteria.to_record()
                if self.success_criteria is not None
                else None
            ),
            "examples": list(self.examples),
            "required_roles": sorted(self.required_roles),
            "required_permissions": sorted(self.required_permissions),
            "metadata": copy.deepcopy(self.metadata),
        }
        if include_hash:
            payload["config_hash"] = compute_config_hash(payload)
        return payload

    @property
    def config_hash(self) -> str:
        return compute_config_hash(self.to_record(include_hash=False))

    def to_version_ref(self) -> dict[str, str]:
        return {
            "skill_id": self.skill_id,
            "version": self.version,
            "config_hash": self.config_hash,
        }

    def to_summary_line(self) -> str:
        return f"- {self.skill_id}@{self.version}: {self.summary}"

    def render_detailed_prompt(self) -> str:
        lines = [
            f"### 已激活技能：{self.skill_id}@{self.version}",
            self.instructions,
        ]
        if self.tool_names:
            lines.append("关联工具：" + ", ".join(sorted(self.tool_names)))
        if self.examples:
            lines.append("参考样例：")
            for ex in self.examples:
                lines.append(f"- {ex}")
        return "\n".join(lines)


class SkillCatalog:
    """不可变技能包注册表：同版本同指纹幂等、异指纹拒绝覆盖，支持摘要目录渲染与关键词匹配。"""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], SkillPack] = {}
        self._versions: dict[str, list[str]] = {}

    def register(self, pack: SkillPack) -> SkillPack:
        key = (pack.skill_id, pack.version)
        existing = self._entries.get(key)
        if existing is not None:
            if existing.config_hash == pack.config_hash:
                return existing
            raise SkillVersionConflictError(
                f"技能 {pack.skill_id}@{pack.version} 冲突: "
                f"已注册指纹 {existing.config_hash}，新指纹 {pack.config_hash}"
            )
        self._entries[key] = pack
        self._versions.setdefault(pack.skill_id, []).append(pack.version)
        return pack

    def get(
        self,
        skill_id: str,
        version: str | None = None,
    ) -> SkillPack:
        versions = self._versions.get(skill_id)
        if not versions:
            raise SkillNotFoundError(f"未注册的技能: {skill_id!r}")
        target = versions[-1] if version is None else version
        pack = self._entries.get((skill_id, target))
        if pack is None:
            raise SkillNotFoundError(f"未找到技能版本: {skill_id}@{target}")
        return pack

    def list_latest(self) -> list[SkillPack]:
        return [
            self._entries[(sid, self._versions[sid][-1])]
            for sid in sorted(self._versions)
        ]

    def all_managed_tool_names(self) -> frozenset[str]:
        names: set[str] = set()
        for pack in self._entries.values():
            names.update(pack.tool_names)
        return frozenset(names)

    def render_summary_catalog(self) -> str:
        """阶段 1 轻量目录：仅输出极简一行摘要，不含详细指令与样例。"""
        packs = self.list_latest()
        if not packs:
            return ""
        lines = ["[可用技能目录（需先激活再加载详细指令与工具）]"]
        for pack in packs:
            lines.append(pack.to_summary_line())
        return "\n".join(lines)

    def match_query(
        self,
        query: str,
        *,
        top_k: int = 3,
    ) -> list[SkillPack]:
        q_tokens = set(tokenize(query or ""))
        if not q_tokens:
            return []
        scored: list[tuple[int, str, SkillPack]] = []
        for pack in self.list_latest():
            haystack = set(
                tokenize(
                    f"{pack.skill_id} {pack.summary} {' '.join(pack.keywords)}"
                )
            )
            overlap = len(q_tokens & haystack)
            if overlap > 0:
                scored.append((overlap, pack.skill_id, pack))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [pack for _, _, pack in scored[:top_k]]

    def __len__(self) -> int:
        return len(self._entries)


class ProgressiveSkillManager:
    """两阶段渐进加载管理器：初始仅暴露基础工具与目录摘要，激活后才开放对应工具与详细指令。"""

    def __init__(
        self,
        catalog: SkillCatalog,
        *,
        base_tools: Iterable[str] | None = None,
        activate_tool_name: str = "activate_skill",
    ) -> None:
        self.catalog = catalog
        self.base_tools = _clean_str_frozenset(base_tools)
        self.activate_tool_name = activate_tool_name
        self._active: dict[str, SkillPack] = {}

    @property
    def activated_skills(self) -> list[SkillPack]:
        return [self._active[k] for k in sorted(self._active)]

    def activated_version_refs(self) -> list[dict[str, str]]:
        return [pack.to_version_ref() for pack in self.activated_skills]

    def activate(
        self,
        skill_id: str,
        *,
        version: str | None = None,
        ctx: ToolContext | None = None,
    ) -> SkillPack:
        pack = self.catalog.get(skill_id, version=version)
        if pack.required_roles:
            roles = set(ctx.roles) if ctx is not None else set()
            if not (pack.required_roles & roles):
                raise PermissionError(f"激活技能 '{skill_id}' 缺少必要角色")
        if pack.required_permissions:
            perms = set(ctx.permissions) if ctx is not None else set()
            if not pack.required_permissions.issubset(perms):
                raise PermissionError(f"激活技能 '{skill_id}' 缺少必要权限")
        self._active[pack.skill_id] = pack
        return pack

    def deactivate(self, skill_id: str) -> bool:
        return self._active.pop(skill_id, None) is not None

    def allowed_tool_names(self) -> frozenset[str]:
        """当前阶段允许暴露和执行的工具集合（未激活技能的工具绝不暴露）。"""
        allowed = set(self.base_tools) | {self.activate_tool_name}
        for pack in self._active.values():
            allowed.update(pack.tool_names)
        return frozenset(allowed)

    def build_context_injection(self) -> str:
        """构造当前阶段的提示词补充：未激活时仅含简短目录，激活后附加对应技能详细指令。"""
        sections: list[str] = []
        summary = self.catalog.render_summary_catalog()
        if summary:
            sections.append(summary)
        for pack in self.activated_skills:
            sections.append(pack.render_detailed_prompt())
        return "\n\n".join(sections)

    def record_into_run(self, record: RunRecord) -> RunRecord:
        """将本次运行激活的技能版本清单写入 RunRecord.checkpoint 供审计追溯。"""
        if record.checkpoint is None:
            record.checkpoint = {}
        record.checkpoint["activated_skills"] = self.activated_version_refs()
        return record

    def as_tool_policy(self) -> SkillToolPolicy:
        return SkillToolPolicy(self)

    def as_hook_extension(
        self,
        *,
        executor: Any | None = None,
    ) -> ProgressiveSkillExtension:
        return ProgressiveSkillExtension(
            self,
            executor=executor,
        )

    def register_activate_tool(self, registry: ToolRegistry) -> ToolSpec:
        """向 ToolRegistry 注册只读元工具 activate_skill，供模型按需激活目标技能。"""
        manager = self

        def _activate_skill(
            skill_id: str,
            ctx: ToolContext,
        ) -> str:
            """激活指定技能包以加载其详细操作指南与关联工具（请从可用技能目录选择 skill_id）。"""
            try:
                pack = manager.activate(skill_id, ctx=ctx)
            except (SkillNotFoundError, PermissionError) as exc:
                return f"无法激活技能 '{skill_id}': {exc}"
            tools_str = ", ".join(sorted(pack.tool_names)) or "无新增工具"
            return (
                f"已激活技能 {pack.skill_id}@{pack.version}（指纹 {pack.config_hash}）。"
                f"已开放工具：{tools_str}。\n{pack.instructions}"
            )

        return registry.add(
            _activate_skill,
            name=self.activate_tool_name,
            risk_level=RiskLevel.READ_ONLY,
        )


class SkillToolPolicy:
    """实现 V2.0 ToolPolicy 协议：未激活技能归属的工具在可见列表与执行入口双门禁拦截，并复核调用方角色/权限。"""

    def __init__(self, manager: ProgressiveSkillManager) -> None:
        self.manager = manager

    def authorize(
        self,
        spec: ToolSpec,
        ctx: ToolContext,
    ) -> AuthorizationDecision:
        managed = self.manager.catalog.all_managed_tool_names()
        if spec.name not in managed:
            return AuthorizationDecision(allowed=True)
        if spec.name in self.manager.base_tools or spec.name == self.manager.activate_tool_name:
            return AuthorizationDecision(allowed=True)
        matching_packs = [
            pack
            for pack in self.manager.activated_skills
            if spec.name in pack.tool_names
        ]
        if not matching_packs:
            return AuthorizationDecision(
                allowed=False,
                code="skill_not_activated",
                reason=f"工具 '{spec.name}' 所属技能包尚未激活，请先通过 {self.manager.activate_tool_name} 激活对应技能",
            )
        caller_roles = set(ctx.roles)
        caller_perms = set(ctx.permissions)
        for pack in matching_packs:
            role_ok = (not pack.required_roles) or bool(pack.required_roles & caller_roles)
            perm_ok = (not pack.required_permissions) or pack.required_permissions.issubset(caller_perms)
            if role_ok and perm_ok:
                return AuthorizationDecision(allowed=True)
        return AuthorizationDecision(
            allowed=False,
            code="skill_permission_denied",
            reason=f"当前调用方缺少执行已激活技能工具 '{spec.name}' 所需的角色或权限",
        )


class ProgressiveSkillExtension(BaseExtension):
    """V2.0 Hook 扩展点：在 BEFORE_MODEL 阶段动态注入当前技能目录/激活指令，并按激活集裁剪/刷新 tools Schema。"""

    name = "progressive_skill_loader"
    priority = 20

    def __init__(
        self,
        manager: ProgressiveSkillManager,
        *,
        executor: Any | None = None,
    ) -> None:
        self.manager = manager
        self.executor = executor

    async def before_model(self, ctx: HookContext) -> HookDecision:
        addon = self.manager.build_context_injection()
        messages = list(ctx.payload.get("messages") or [])
        if addon:
            if messages and messages[0].get("role") == "system":
                first = dict(messages[0])
                first["content"] = f"{first.get('content', '')}\n\n{addon}".strip()
                messages[0] = first
            else:
                messages.insert(0, {"role": "system", "content": addon})

        tools = ctx.payload.get("tools")
        if self.executor is not None:
            tools = self.executor.openai_schemas()
        elif isinstance(tools, list):
            managed = self.manager.catalog.all_managed_tool_names()
            allowed = self.manager.allowed_tool_names()
            tools = [
                schema
                for schema in tools
                if schema.get("function", {}).get("name") not in managed
                or schema.get("function", {}).get("name") in allowed
            ]
        return HookDecision.allow(
            updates={
                "messages": messages,
                "tools": tools,
            }
        )
