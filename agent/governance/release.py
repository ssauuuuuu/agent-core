"""发布治理与应急开关：基于 AgentSpec + config_hash 的灰度路由/一键回滚与毫秒级 Kill Switch。"""
from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from agent.agent_spec import AgentCatalog, AgentSpec
from agent.hooks import (
    BaseExtension,
    HookContext,
    HookDecision,
    HookFailureMode,
)
from agent.run_state import RunRecord
from agent.tools.base import ToolContext, ToolSpec
from agent.tools.policy import AuthorizationDecision


@dataclass(frozen=True)
class CanaryReleasePlan:
    """单个 Agent 的灰度发布配置（支持比例分流与白名单租户定向灰度）。"""

    agent_id: str
    stable_version: str
    canary_version: str | None = None
    canary_weight: float = 0.0
    pinned_canary_tenants: frozenset[str] = field(default_factory=frozenset)
    previous_stable_version: str | None = None

    def __post_init__(self) -> None:
        if not (0.0 <= self.canary_weight <= 1.0):
            raise ValueError("canary_weight 必须在 [0.0, 1.0] 之间")
        if self.canary_weight > 0 and not self.canary_version:
            raise ValueError("canary_weight > 0 时必须指定 canary_version")
        object.__setattr__(
            self,
            "pinned_canary_tenants",
            frozenset(self.pinned_canary_tenants),
        )


def _deterministic_bucket(agent_id: str, routing_key: str) -> float:
    digest = hashlib.sha256(f"{agent_id}::{routing_key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


class CanaryRouter:
    """基于 AgentCatalog 的确定性灰度路由器与一键回滚控制器（挂起老运行保持出生版本）。"""

    def __init__(self, catalog: AgentCatalog) -> None:
        self.catalog = catalog
        self._lock = threading.Lock()
        self._plans: dict[str, CanaryReleasePlan] = {}
        self.release_history: list[dict[str, Any]] = []

    def configure(self, plan: CanaryReleasePlan) -> CanaryReleasePlan:
        # 校验目标版本均已在 AgentCatalog 注册
        stable = self.catalog.get(plan.agent_id, version=plan.stable_version)
        canary_hash = None
        if plan.canary_version is not None:
            canary = self.catalog.get(plan.agent_id, version=plan.canary_version)
            canary_hash = canary.config_hash
        with self._lock:
            self._plans[plan.agent_id] = plan
            self.release_history.append(
                {
                    "action": "configure",
                    "agent_id": plan.agent_id,
                    "stable_version": plan.stable_version,
                    "stable_hash": stable.config_hash,
                    "canary_version": plan.canary_version,
                    "canary_hash": canary_hash,
                    "canary_weight": plan.canary_weight,
                    "timestamp": time.time(),
                }
            )
        return plan

    def get_plan(self, agent_id: str) -> CanaryReleasePlan:
        with self._lock:
            plan = self._plans.get(agent_id)
            if plan is None:
                raise KeyError(f"未配置灰度计划的 agent_id: {agent_id}")
            return plan

    def resolve(
        self,
        agent_id: str,
        *,
        routing_key: str = "default",
        tenant_id: str = "default",
        existing_run: RunRecord | None = None,
    ) -> AgentSpec:
        """为新请求按确定性权重分流；对已存在/挂起恢复的老运行严格锁定出生版本与指纹。"""
        if existing_run is not None and existing_run.agent_version:
            birth_spec = self.catalog.get(agent_id, version=existing_run.agent_version)
            if existing_run.config_hash and birth_spec.config_hash != existing_run.config_hash:
                raise ValueError(
                    f"运行 {existing_run.run_id} 出生版本指纹不匹配: "
                    f"期望 {existing_run.config_hash}，实际 {birth_spec.config_hash}"
                )
            return birth_spec

        plan = self.get_plan(agent_id)
        if plan.canary_version is not None:
            if tenant_id in plan.pinned_canary_tenants:
                return self.catalog.get(agent_id, version=plan.canary_version)
            if plan.canary_weight >= 1.0:
                return self.catalog.get(agent_id, version=plan.canary_version)
            if plan.canary_weight > 0.0:
                bucket = _deterministic_bucket(agent_id, routing_key)
                if bucket < plan.canary_weight:
                    return self.catalog.get(agent_id, version=plan.canary_version)
        return self.catalog.get(agent_id, version=plan.stable_version)

    def promote_canary(self, agent_id: str) -> CanaryReleasePlan:
        with self._lock:
            plan = self._plans.get(agent_id)
            if plan is None or plan.canary_version is None:
                raise ValueError(f"Agent '{agent_id}' 当前无可转正的灰度版本")
            promoted = CanaryReleasePlan(
                agent_id=agent_id,
                stable_version=plan.canary_version,
                canary_version=None,
                canary_weight=0.0,
                previous_stable_version=plan.stable_version,
            )
            self._plans[agent_id] = promoted
            self.release_history.append(
                {
                    "action": "promote",
                    "agent_id": agent_id,
                    "new_stable": promoted.stable_version,
                    "previous_stable": promoted.previous_stable_version,
                    "timestamp": time.time(),
                }
            )
            return promoted

    def rollback(
        self,
        agent_id: str,
        *,
        reason: str = "manual_rollback",
    ) -> CanaryReleasePlan:
        """一键回滚：灰度中立刻切回 0% 稳定版；已转正则回退至上一个稳定版。"""
        with self._lock:
            plan = self._plans.get(agent_id)
            if plan is None:
                raise KeyError(f"未配置灰度计划的 agent_id: {agent_id}")
            if plan.canary_version is not None and (
                plan.canary_weight > 0.0 or plan.pinned_canary_tenants
            ):
                rolled = CanaryReleasePlan(
                    agent_id=agent_id,
                    stable_version=plan.stable_version,
                    canary_version=plan.canary_version,
                    canary_weight=0.0,
                    pinned_canary_tenants=frozenset(),
                    previous_stable_version=plan.previous_stable_version,
                )
            elif plan.previous_stable_version is not None:
                rolled = CanaryReleasePlan(
                    agent_id=agent_id,
                    stable_version=plan.previous_stable_version,
                    canary_version=None,
                    canary_weight=0.0,
                    previous_stable_version=None,
                )
            else:
                rolled = plan
            self._plans[agent_id] = rolled
            self.release_history.append(
                {
                    "action": "rollback",
                    "agent_id": agent_id,
                    "stable_version": rolled.stable_version,
                    "reason": reason,
                    "timestamp": time.time(),
                }
            )
            return rolled


class KillSwitch:
    """无需重新发版的运行期应急开关：毫秒级禁用指定工具、Agent、全局切备模或全局熔断。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._disabled_tools: dict[str, str] = {}
        self._disabled_agents: dict[str, str] = {}
        self._global_fallback_model: str | None = None
        self._global_freeze: tuple[bool, str] = (False, "")
        self.audit_log: list[dict[str, Any]] = []

    def _log(self, action: str, target: str, reason: str) -> None:
        self.audit_log.append(
            {
                "action": action,
                "target": target,
                "reason": reason,
                "timestamp": time.time(),
            }
        )

    def disable_tool(self, tool_name: str, *, reason: str = "emergency_disable") -> None:
        with self._lock:
            self._disabled_tools[tool_name] = reason
            self._log("disable_tool", tool_name, reason)

    def enable_tool(self, tool_name: str, *, reason: str = "recovered") -> None:
        with self._lock:
            self._disabled_tools.pop(tool_name, None)
            self._log("enable_tool", tool_name, reason)

    def disable_agent(self, agent_id: str, *, reason: str = "emergency_disable") -> None:
        with self._lock:
            self._disabled_agents[agent_id] = reason
            self._log("disable_agent", agent_id, reason)

    def enable_agent(self, agent_id: str, *, reason: str = "recovered") -> None:
        with self._lock:
            self._disabled_agents.pop(agent_id, None)
            self._log("enable_agent", agent_id, reason)

    def set_global_fallback_model(
        self,
        model: str | None,
        *,
        reason: str = "switch_fallback_model",
    ) -> None:
        with self._lock:
            self._global_fallback_model = model.strip() if isinstance(model, str) and model.strip() else None
            self._log("set_global_fallback_model", str(self._global_fallback_model), reason)

    def set_global_freeze(
        self,
        enabled: bool,
        *,
        reason: str = "emergency_freeze",
    ) -> None:
        with self._lock:
            self._global_freeze = (bool(enabled), reason)
            self._log("set_global_freeze", str(bool(enabled)), reason)

    def is_tool_disabled(self, tool_name: str) -> tuple[bool, str]:
        with self._lock:
            if tool_name in self._disabled_tools:
                return True, self._disabled_tools[tool_name]
            return False, ""

    def is_agent_disabled(self, agent_id: str) -> tuple[bool, str]:
        with self._lock:
            if agent_id in self._disabled_agents:
                return True, self._disabled_agents[agent_id]
            return False, ""

    def get_global_fallback_model(self) -> str | None:
        with self._lock:
            return self._global_fallback_model

    def is_globally_frozen(self) -> tuple[bool, str]:
        with self._lock:
            return self._global_freeze

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "disabled_tools": dict(self._disabled_tools),
                "disabled_agents": dict(self._disabled_agents),
                "global_fallback_model": self._global_fallback_model,
                "global_freeze": self._global_freeze[0],
                "global_freeze_reason": self._global_freeze[1],
            }


class KillSwitchToolPolicy:
    """实现 V2.0 ToolPolicy 协议：应急禁用工具立即在可见列表与执行入口双门禁生效。"""

    def __init__(self, switch: KillSwitch) -> None:
        self.switch = switch

    def authorize(
        self,
        spec: ToolSpec,
        ctx: ToolContext,
    ) -> AuthorizationDecision:
        frozen, freeze_reason = self.switch.is_globally_frozen()
        if frozen:
            return AuthorizationDecision(
                allowed=False,
                code="kill_switch_global_freeze",
                reason=f"全局应急熔断已启用: {freeze_reason}",
            )
        disabled, reason = self.switch.is_tool_disabled(spec.name)
        if disabled:
            return AuthorizationDecision(
                allowed=False,
                code="kill_switch_tool_disabled",
                reason=f"工具 '{spec.name}' 已被 KillSwitch 动态禁用: {reason}",
            )
        return AuthorizationDecision(allowed=True)


class KillSwitchHook(BaseExtension):
    """挂载至 16.4 HookManager 的应急开关扩展（拦截禁用 Agent/工具与动态切备模）。"""

    name = "kill_switch_governor"
    failure_mode = HookFailureMode.FAIL_CLOSED
    priority = 1

    def __init__(self, switch: KillSwitch) -> None:
        self.switch = switch

    def before_task(self, ctx: HookContext) -> HookDecision:
        frozen, reason = self.switch.is_globally_frozen()
        if frozen:
            return HookDecision.block(
                reason=f"全局应急熔断已开启: {reason}",
                code="kill_switch_global_freeze",
            )
        if ctx.agent_id:
            disabled, agent_reason = self.switch.is_agent_disabled(ctx.agent_id)
            if disabled:
                return HookDecision.block(
                    reason=f"Agent '{ctx.agent_id}' 已被应急停用: {agent_reason}",
                    code="kill_switch_agent_disabled",
                )
        return HookDecision.allow()

    def before_model(self, ctx: HookContext) -> HookDecision:
        fallback = self.switch.get_global_fallback_model()
        if fallback:
            return HookDecision.allow(
                updates={"model": fallback},
                metadata={"kill_switch_fallback_model": fallback},
            )
        return HookDecision.allow()

    def before_tool(self, ctx: HookContext) -> HookDecision:
        frozen, freeze_reason = self.switch.is_globally_frozen()
        if frozen:
            return HookDecision.block(
                reason=f"全局应急熔断已开启: {freeze_reason}",
                code="kill_switch_global_freeze",
            )
        tool_name = str(ctx.payload.get("tool_name") or ctx.payload.get("name") or "")
        if tool_name:
            disabled, reason = self.switch.is_tool_disabled(tool_name)
            if disabled:
                return HookDecision.block(
                    reason=f"工具 '{tool_name}' 已被 KillSwitch 实时禁用: {reason}",
                    code="kill_switch_tool_disabled",
                )
        return HookDecision.allow()
