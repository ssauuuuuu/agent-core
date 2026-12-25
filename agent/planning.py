"""显式计划与待办状态模型：TodoItem 生命周期、版本演进 Diff、证据门禁与 RunRecord.checkpoint 持久化。"""
from __future__ import annotations

import copy
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agent.engine.events import PLAN_UPDATED, AgentEvent
from agent.run_state import RunRecord
from agent.success_criteria import TaskSuccessCriteria

PLAN_SCHEMA_VERSION = 1
PLAN_CHECKPOINT_KEY = "execution_plan"


class PlanError(RuntimeError):
    """计划与待办执行层异常基类。"""

    default_code = "plan_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
    ) -> None:
        self.code = code or self.default_code
        super().__init__(message)


class PlanEvidenceRequiredError(PlanError):
    """强校验模式下尝试在无工具/证据支撑时将 Todo 标为 done 时抛出。"""

    default_code = "plan_evidence_required"


class PlanReplanLimitError(PlanError):
    """动态重规划次数超出 max_replans 上限时抛出。"""

    default_code = "replan_limit_exceeded"


class TodoStatus(str, Enum):
    """单个待办步骤的六态生命周期。"""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


_TERMINAL_TODO_STATUSES = frozenset(
    {
        TodoStatus.DONE,
        TodoStatus.SKIPPED,
        TodoStatus.FAILED,
    }
)


@dataclass(frozen=True)
class TodoEvidence:
    """支撑单个 Todo 完成的可追溯证据（关联工具调用、回执、产物或观测摘要）。"""

    kind: str  # "tool_result" | "action_receipt" | "artifact" | "verification"
    ref_id: str
    summary: str = ""
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("TodoEvidence.kind 不能为空")
        if not isinstance(self.ref_id, str) or not self.ref_id.strip():
            raise ValueError("TodoEvidence.ref_id 不能为空")
        object.__setattr__(self, "kind", self.kind.strip())
        object.__setattr__(self, "ref_id", self.ref_id.strip())
        object.__setattr__(self, "summary", (self.summary or "").strip())

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "ref_id": self.ref_id,
            "summary": self.summary,
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> TodoEvidence:
        return cls(
            kind=str(raw["kind"]),
            ref_id=str(raw["ref_id"]),
            summary=str(raw.get("summary", "")),
            created_at=float(raw.get("created_at", 0.0)),
        )


@dataclass
class TodoItem:
    """显式计划中的单个待办项（支持依赖、工具绑定、状态流转与证据强绑定）。"""

    todo_id: str
    title: str
    description: str = ""
    status: TodoStatus = TodoStatus.PENDING
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    depends_on: tuple[str, ...] = ()
    requires_evidence: bool = True
    evidence: list[TodoEvidence] = field(default_factory=list)
    output_summary: str = ""
    error_message: str | None = None
    attempts: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not isinstance(self.todo_id, str) or not self.todo_id.strip():
            raise ValueError("todo_id 不能为空")
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title 不能为空")
        self.todo_id = self.todo_id.strip()
        self.title = self.title.strip()
        self.description = (self.description or "").strip()
        if not isinstance(self.status, TodoStatus):
            self.status = TodoStatus(self.status)
        self.depends_on = tuple(
            str(d).strip()
            for d in self.depends_on
            if str(d).strip()
        )
        self.tool_args = copy.deepcopy(dict(self.tool_args or {}))
        self.evidence = [
            e if isinstance(e, TodoEvidence) else TodoEvidence.from_record(e)
            for e in self.evidence
        ]

    @property
    def is_terminal(self) -> bool:
        return self.status in _TERMINAL_TODO_STATUSES

    def to_record(self) -> dict[str, Any]:
        return {
            "todo_id": self.todo_id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "tool_name": self.tool_name,
            "tool_args": copy.deepcopy(self.tool_args),
            "depends_on": list(self.depends_on),
            "requires_evidence": self.requires_evidence,
            "evidence": [e.to_record() for e in self.evidence],
            "output_summary": self.output_summary,
            "error_message": self.error_message,
            "attempts": self.attempts,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> TodoItem:
        return cls(
            todo_id=str(raw["todo_id"]),
            title=str(raw["title"]),
            description=str(raw.get("description", "")),
            status=TodoStatus(raw.get("status", TodoStatus.PENDING.value)),
            tool_name=raw.get("tool_name"),
            tool_args=dict(raw.get("tool_args") or {}),
            depends_on=tuple(raw.get("depends_on") or ()),
            requires_evidence=bool(raw.get("requires_evidence", True)),
            evidence=[
                TodoEvidence.from_record(e) for e in (raw.get("evidence") or [])
            ],
            output_summary=str(raw.get("output_summary", "")),
            error_message=raw.get("error_message"),
            attempts=int(raw.get("attempts", 0)),
            created_at=float(raw.get("created_at", 0.0)),
            updated_at=float(raw.get("updated_at", 0.0)),
        )


@dataclass(frozen=True)
class PlanDiff:
    """计划版本修订差异记录（供审计与事件流展示重规划原因）。"""

    from_version: int
    to_version: int
    reason: str
    added_ids: tuple[str, ...] = ()
    removed_ids: tuple[str, ...] = ()
    updated_ids: tuple[str, ...] = ()
    created_at: float = field(default_factory=time.time)

    def to_record(self) -> dict[str, Any]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "reason": self.reason,
            "added_ids": list(self.added_ids),
            "removed_ids": list(self.removed_ids),
            "updated_ids": list(self.updated_ids),
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> PlanDiff:
        return cls(
            from_version=int(raw["from_version"]),
            to_version=int(raw["to_version"]),
            reason=str(raw.get("reason", "")),
            added_ids=tuple(raw.get("added_ids") or ()),
            removed_ids=tuple(raw.get("removed_ids") or ()),
            updated_ids=tuple(raw.get("updated_ids") or ()),
            created_at=float(raw.get("created_at", 0.0)),
        )


@dataclass
class Plan:
    """可持久化、带版本演进历史与证据强校验的显式执行计划。"""

    goal: str
    items: list[TodoItem] = field(default_factory=list)
    plan_id: str = field(default_factory=lambda: f"plan_{uuid.uuid4().hex[:12]}")
    version: int = 1
    require_evidence_for_done: bool = True
    revisions: list[PlanDiff] = field(default_factory=list)
    success_criteria: TaskSuccessCriteria | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    schema_version: int = PLAN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError("Plan.goal 不能为空")
        self.goal = self.goal.strip()
        seen: set[str] = set()
        normalized_items: list[TodoItem] = []
        for item in self.items:
            todo = item if isinstance(item, TodoItem) else TodoItem.from_record(item)
            if todo.todo_id in seen:
                raise ValueError(f"计划中存在重复 todo_id: {todo.todo_id!r}")
            seen.add(todo.todo_id)
            normalized_items.append(todo)
        self.items = normalized_items
        self.revisions = [
            r if isinstance(r, PlanDiff) else PlanDiff.from_record(r)
            for r in self.revisions
        ]

    def get(self, todo_id: str) -> TodoItem | None:
        for item in self.items:
            if item.todo_id == todo_id:
                return item
        return None

    def next_runnable(self) -> TodoItem | None:
        """返回首个所有依赖均已 done/skipped 且当前处于 pending 的待办项。"""
        status_map = {item.todo_id: item.status for item in self.items}
        for item in self.items:
            if item.status is not TodoStatus.PENDING:
                continue
            deps_ok = all(
                status_map.get(dep) in (TodoStatus.DONE, TodoStatus.SKIPPED)
                for dep in item.depends_on
            )
            if deps_ok:
                return item
        return None

    def mark_status(
        self,
        todo_id: str,
        status: TodoStatus | str,
        *,
        evidence: Iterable[TodoEvidence] | None = None,
        output_summary: str | None = None,
        error_message: str | None = None,
    ) -> TodoItem:
        """安全推进 Todo 状态；强校验模式下无有效证据严禁标为 done。"""
        item = self.get(todo_id)
        if item is None:
            raise PlanError(f"未找到待办项: {todo_id!r}", code="todo_not_found")
        target = status if isinstance(status, TodoStatus) else TodoStatus(status)

        new_evidence = list(item.evidence)
        if evidence:
            for ev in evidence:
                new_evidence.append(
                    ev if isinstance(ev, TodoEvidence) else TodoEvidence.from_record(ev)
                )

        if target is TodoStatus.DONE:
            if self.require_evidence_for_done and item.requires_evidence and not new_evidence:
                raise PlanEvidenceRequiredError(
                    f"待办项 '{todo_id}' ({item.title}) 缺少工具/证据引用，禁止口头标记为 done"
                )

        now = time.time()
        item.evidence = new_evidence
        item.status = target
        if target is TodoStatus.IN_PROGRESS:
            item.attempts += 1
        if output_summary is not None:
            item.output_summary = output_summary
        if error_message is not None:
            item.error_message = error_message
        elif target is TodoStatus.DONE:
            item.error_message = None
        item.updated_at = now
        self.updated_at = now
        return item

    def apply_revision(
        self,
        new_items: list[TodoItem],
        *,
        reason: str,
        preserve_completed: bool = True,
    ) -> PlanDiff:
        """应用重规划后的新待办列表并记录 PlanDiff（默认保留所有已 done 项避免重复写入）。"""
        if not reason or not reason.strip():
            raise ValueError("重规划 reason 不能为空")
        old_by_id = {item.todo_id: item for item in self.items}
        merged: list[TodoItem] = []
        seen_new: set[str] = set()

        if preserve_completed:
            for old_item in self.items:
                if old_item.status is TodoStatus.DONE:
                    merged.append(copy.deepcopy(old_item))
                    seen_new.add(old_item.todo_id)

        added: list[str] = []
        updated: list[str] = []
        for incoming in new_items:
            todo = copy.deepcopy(incoming)
            if todo.todo_id in seen_new:
                continue
            seen_new.add(todo.todo_id)
            if todo.todo_id not in old_by_id:
                added.append(todo.todo_id)
            else:
                old_item = old_by_id[todo.todo_id]
                if (
                    old_item.title != todo.title
                    or old_item.tool_name != todo.tool_name
                    or old_item.tool_args != todo.tool_args
                    or old_item.status != todo.status
                ):
                    updated.append(todo.todo_id)
            merged.append(todo)

        removed = [
            old_id
            for old_id in old_by_id
            if old_id not in seen_new
        ]
        prev_ver = self.version
        self.version += 1
        self.items = merged
        diff = PlanDiff(
            from_version=prev_ver,
            to_version=self.version,
            reason=reason.strip(),
            added_ids=tuple(added),
            removed_ids=tuple(removed),
            updated_ids=tuple(updated),
        )
        self.revisions.append(diff)
        self.updated_at = time.time()
        return diff

    @property
    def progress(self) -> dict[str, int]:
        counts = {s.value: 0 for s in TodoStatus}
        for item in self.items:
            counts[item.status.value] += 1
        counts["total"] = len(self.items)
        return counts

    @property
    def is_complete(self) -> bool:
        return bool(self.items) and all(
            item.status in (TodoStatus.DONE, TodoStatus.SKIPPED)
            for item in self.items
        )

    def to_event(
        self,
        *,
        run_id: str | None = None,
        reason: str = "",
    ) -> AgentEvent:
        """构造可推送给 CLI / SSE 前端的标准 PLAN_UPDATED 事件。"""
        data: dict[str, Any] = {
            "plan_id": self.plan_id,
            "version": self.version,
            "goal": self.goal,
            "progress": self.progress,
            "items": [
                {
                    "todo_id": item.todo_id,
                    "title": item.title,
                    "status": item.status.value,
                    "evidence_count": len(item.evidence),
                }
                for item in self.items
            ],
        }
        if run_id:
            data["run_id"] = run_id
        if reason:
            data["reason"] = reason
        return AgentEvent(type=PLAN_UPDATED, data=data)

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "goal": self.goal,
            "version": self.version,
            "require_evidence_for_done": self.require_evidence_for_done,
            "items": [item.to_record() for item in self.items],
            "revisions": [rev.to_record() for rev in self.revisions],
            "success_criteria": (
                self.success_criteria.to_record()
                if self.success_criteria is not None
                else None
            ),
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> Plan:
        if not isinstance(raw, dict):
            raise PlanError("Plan 记录必须是 JSON 对象", code="corrupted_plan")
        raw_sc = raw.get("success_criteria")
        sc = (
            TaskSuccessCriteria.from_record(raw_sc)
            if isinstance(raw_sc, dict)
            else None
        )
        return cls(
            schema_version=int(raw.get("schema_version", PLAN_SCHEMA_VERSION)),
            plan_id=str(raw["plan_id"]),
            goal=str(raw["goal"]),
            version=int(raw.get("version", 1)),
            require_evidence_for_done=bool(
                raw.get("require_evidence_for_done", True)
            ),
            items=[TodoItem.from_record(x) for x in (raw.get("items") or [])],
            revisions=[
                PlanDiff.from_record(r) for r in (raw.get("revisions") or [])
            ],
            success_criteria=sc,
            metadata=copy.deepcopy(raw.get("metadata") or {}),
            created_at=float(raw.get("created_at", 0.0)),
            updated_at=float(raw.get("updated_at", 0.0)),
        )


def save_plan_to_checkpoint(
    record: RunRecord,
    plan: Plan,
) -> RunRecord:
    """将 Plan 序列化写入 RunRecord.checkpoint，支持进程重启后无损恢复。"""
    if record.checkpoint is None:
        record.checkpoint = {}
    record.checkpoint[PLAN_CHECKPOINT_KEY] = plan.to_record()
    return record


def load_plan_from_checkpoint(record: RunRecord) -> Plan | None:
    """从 RunRecord.checkpoint 恢复 Plan；不存在时返回 None。"""
    if not isinstance(record.checkpoint, dict):
        return None
    raw = record.checkpoint.get(PLAN_CHECKPOINT_KEY)
    if not isinstance(raw, dict):
        return None
    return Plan.from_record(raw)


# ================================================================== 21.2 Plan-and-Execute 与动态重规划

import inspect
import re
from collections.abc import Awaitable, Callable
from typing import Protocol

from agent.execution_policy import (
    BudgetExceededError,
    BudgetTracker,
    RunBudget,
)
from agent.message import ToolCallItem
from agent.observability.tracer import span
from agent.result import TaskError, TaskOutcome, TaskResult
from agent.run_control import (
    CancellationToken,
    RunCancelledError,
    RunDeadlineExceededError,
)
from agent.run_lifecycle import RunLifecycle
from agent.run_state import RunPhase
from agent.run_store import InMemoryRunStore, RunStore
from agent.run_wait import (
    ResumeInput,
    RunWaitManager,
    WaitKind,
    WaitRecord,
    get_pending_wait,
)
from agent.tools.base import RiskLevel, ToolContext
from agent.tools.executor import ToolExecutor

_MULTI_STEP_CUES_RE = re.compile(
    r"(然后|接着|之后|并且|第一步|步骤|流程|依次|分步|计划|排查|汇总|审批|核对|生成|并|"
    r"\bthen\b|\bfirst\b|\bstep\b|\band then\b|\bworkflow\b|\bplan\b)",
    re.IGNORECASE,
)


def default_should_plan(
    goal: str,
    context: dict[str, Any] | None = None,
) -> bool:
    """默认轻重任务分流：短小单一问答直通不规划，多步复合任务自动进入 Plan-and-Execute。"""
    if context and context.get("force_plan") is True:
        return True
    if context and context.get("force_plan") is False:
        return False
    cleaned = (goal or "").strip()
    if len(cleaned) >= 48:
        return True
    if "\n" in cleaned:
        return True
    return bool(_MULTI_STEP_CUES_RE.search(cleaned))


@dataclass(frozen=True)
class TodoRunOutcome:
    """单个 TodoItem 执行后的标准结果（支持成功带证据、可重规划失败或高危审批挂起）。"""

    status: TodoStatus
    output_summary: str = ""
    data: Any = None
    evidence: tuple[TodoEvidence, ...] = ()
    error_message: str | None = None
    needs_replan: bool = False
    wait_kind: WaitKind | None = None
    wait_reason: str = ""
    wait_payload: dict[str, Any] = field(default_factory=dict)


class PlanGenerator(Protocol):
    """计划生成与动态重规划协议（可接 LLM 规划器或离线确定性脚本规划器）。"""

    def create_plan(
        self,
        goal: str,
        context: dict[str, Any],
    ) -> Plan | Awaitable[Plan]:
        """根据目标生成初始 Plan（v1）。"""

    def replan(
        self,
        plan: Plan,
        failed_item: TodoItem,
        error_message: str,
        observations: dict[str, Any],
    ) -> list[TodoItem] | None | Awaitable[list[TodoItem] | None]:
        """遇到步骤失败或新证据时生成后续修订 TodoItem 列表；返回 None 表示放弃重规划。"""


class TodoRunner(Protocol):
    """单个 TodoItem 的执行器协议。"""

    def run_todo(
        self,
        item: TodoItem,
        *,
        plan: Plan,
        observations: dict[str, Any],
        tool_ctx: ToolContext | None = None,
        token: CancellationToken | None = None,
        approved: bool = False,
    ) -> TodoRunOutcome | Awaitable[TodoRunOutcome]:
        """执行单个待办项并返回 TodoRunOutcome。"""


class ToolTodoRunner:
    """基于 V2.0 ToolExecutor 的默认 Todo 执行器：自动对接高危审批挂起、回执与证据记录。"""

    def __init__(
        self,
        executor: ToolExecutor,
        *,
        require_approval_for_high_risk: bool = True,
    ) -> None:
        self.executor = executor
        self.require_approval_for_high_risk = require_approval_for_high_risk

    async def run_todo(
        self,
        item: TodoItem,
        *,
        plan: Plan,
        observations: dict[str, Any],
        tool_ctx: ToolContext | None = None,
        token: CancellationToken | None = None,
        approved: bool = False,
    ) -> TodoRunOutcome:
        if not item.tool_name:
            return TodoRunOutcome(
                status=TodoStatus.DONE,
                output_summary=item.description or item.title,
                evidence=(
                    TodoEvidence(
                        kind="verification",
                        ref_id=f"note:{item.todo_id}",
                        summary=item.title,
                    ),
                ),
            )

        if (
            self.require_approval_for_high_risk
            and not approved
            and self.executor.is_high_risk(item.tool_name)
        ):
            return TodoRunOutcome(
                status=TodoStatus.BLOCKED,
                wait_kind=WaitKind.APPROVAL,
                wait_reason=f"高危待办 '{item.title}' ({item.tool_name}) 需要人工审批",
                wait_payload={
                    "todo_id": item.todo_id,
                    "tool_name": item.tool_name,
                    "tool_args": copy.deepcopy(item.tool_args),
                },
            )

        import json

        call = ToolCallItem(
            id=f"plan_{plan.plan_id}_{item.todo_id}_a{item.attempts}",
            name=item.tool_name,
            arguments=json.dumps(item.tool_args, ensure_ascii=False),
        )
        res = await self.executor.execute_one(
            call,
            ctx=tool_ctx,
            token=token,
        )
        if res.ok:
            ev_list = [
                TodoEvidence(
                    kind="tool_result",
                    ref_id=call.id,
                    summary=res.content[:200],
                )
            ]
            if res.action_key:
                ev_list.append(
                    TodoEvidence(
                        kind="action_receipt",
                        ref_id=res.action_key,
                        summary=f"replayed={res.replayed}",
                    )
                )
            return TodoRunOutcome(
                status=TodoStatus.DONE,
                output_summary=res.content,
                data=res.data,
                evidence=tuple(ev_list),
            )
        return TodoRunOutcome(
            status=TodoStatus.FAILED,
            output_summary=res.content,
            data=res.data,
            error_message=(res.error.message if res.error else res.content),
            needs_replan=True,
        )


@dataclass(frozen=True)
class PlanExecutionResult:
    """PlanExecutor 一次执行/恢复的完整结果快照。"""

    run_id: str
    task_result: TaskResult
    plan: Plan | None = None
    bypassed_planning: bool = False
    planning_calls: int = 0
    replan_count: int = 0
    wait_record: WaitRecord | None = None
    events: tuple[AgentEvent, ...] = ()
    observations: dict[str, Any] = field(default_factory=dict)


DirectHandler = Callable[
    [str, dict[str, Any]],
    str | Awaitable[str],
]


class PlanExecutor:
    """Plan-and-Execute 编排执行器：轻任务直通、动态重规划（限次）、检查点续跑与预算/取消控制。"""

    def __init__(
        self,
        generator: PlanGenerator,
        runner: TodoRunner,
        *,
        run_store: RunStore | None = None,
        should_plan: Callable[[str, dict[str, Any] | None], bool] = default_should_plan,
        direct_handler: DirectHandler | None = None,
        max_replans: int = 2,
        default_budget: RunBudget | None = None,
        on_event: Callable[[AgentEvent], None] | None = None,
    ) -> None:
        if isinstance(max_replans, bool) or not isinstance(max_replans, int) or max_replans < 0:
            raise ValueError("max_replans 必须是 >= 0 的整数")
        self.generator = generator
        self.runner = runner
        self.run_store: RunStore = run_store or InMemoryRunStore()
        self.lifecycle = RunLifecycle(self.run_store)
        self.wait_manager = RunWaitManager(self.lifecycle)
        self.should_plan = should_plan
        self.direct_handler = direct_handler
        self.max_replans = max_replans
        self.default_budget = default_budget or RunBudget()
        self.on_event = on_event

    def _emit(
        self,
        events: list[AgentEvent],
        ev: AgentEvent,
    ) -> None:
        events.append(ev)
        if self.on_event is not None:
            self.on_event(ev)

    async def _maybe_await(self, val: Any) -> Any:
        if inspect.isawaitable(val):
            return await val
        return val

    async def execute(
        self,
        goal: str,
        *,
        session_id: str = "default",
        user_id: str = "default",
        context: dict[str, Any] | None = None,
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
        token: CancellationToken | None = None,
    ) -> PlanExecutionResult:
        """执行目标：轻任务直接走直通分支（零额外规划调用），复杂任务生成显式计划并推进。"""
        ctx_dict = dict(context or {})
        events: list[AgentEvent] = []
        record = await self.lifecycle.create_run(session_id)
        record, _ = await self.lifecycle.start(record.run_id)
        run_id = record.run_id

        # 1. 轻量任务直通：零额外规划 LLM 调用
        if not self.should_plan(goal, ctx_dict):
            answer = (
                await self._maybe_await(self.direct_handler(goal, ctx_dict))
                if self.direct_handler is not None
                else f"已直接响应：{goal}"
            )
            task_result = TaskResult(
                run_id=run_id,
                run_phase=RunPhase.COMPLETED,
                outcome=TaskOutcome.SUCCEEDED,
                text=str(answer),
                data={"bypassed_planning": True},
            )
            await self.lifecycle.complete(run_id, task_result)
            return PlanExecutionResult(
                run_id=run_id,
                task_result=task_result,
                plan=None,
                bypassed_planning=True,
                planning_calls=0,
                replan_count=0,
                events=tuple(events),
            )

        # 2. 生成初始 Plan v1 并写入 checkpoint
        tracker = BudgetTracker(budget or self.default_budget)
        try:
            if token is not None:
                token.check()
            tracker.consume_llm_call()
            plan = await self._maybe_await(self.generator.create_plan(goal, ctx_dict))
        except (BudgetExceededError, RunCancelledError, RunDeadlineExceededError) as exc:
            err = TaskError(
                code=getattr(exc, "code", "planning_aborted"),
                message=str(exc),
                source="planner",
            )
            tr = TaskResult(
                run_id=run_id,
                run_phase=RunPhase.FAILED,
                outcome=TaskOutcome.FAILED,
                error=err,
            )
            await self.lifecycle.fail(run_id, err)
            return PlanExecutionResult(
                run_id=run_id,
                task_result=tr,
                planning_calls=tracker.llm_calls_used,
                events=tuple(events),
            )

        record = await self.run_store.load(run_id)
        assert record is not None
        save_plan_to_checkpoint(record, plan)
        record.checkpoint["plan_observations"] = {}
        record.checkpoint["plan_replan_count"] = 0
        await self.run_store.save(record)
        self._emit(events, plan.to_event(run_id=run_id, reason="plan_created"))

        return await self._drive_loop(
            run_id=run_id,
            plan=plan,
            observations={},
            replan_count=0,
            planning_calls=tracker.llm_calls_used,
            tracker=tracker,
            tool_ctx=tool_ctx,
            token=token,
            events=events,
        )

    async def resume(
        self,
        run_id: str,
        *,
        approved: bool,
        wait_id: str | None = None,
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
        token: CancellationToken | None = None,
    ) -> PlanExecutionResult:
        """从 RunRecord.checkpoint 跨重启恢复挂起计划，跳过已完成项，不重复写入。"""
        record = await self.run_store.load(run_id)
        if record is None:
            raise PlanError(f"未找到运行记录: {run_id}", code="run_not_found")
        plan = load_plan_from_checkpoint(record)
        if plan is None:
            raise PlanError(f"运行 {run_id} 缺少持久化的执行计划", code="plan_not_found")
        pending_wait = get_pending_wait(record)
        if pending_wait is None:
            raise PlanError(f"运行 {run_id} 当前无挂起等待项", code="not_waiting")

        target_todo_id = str(pending_wait.payload.get("todo_id", ""))
        call_ids = list(pending_wait.payload.get("tool_call_ids") or [target_todo_id or "approval"])
        await self.wait_manager.resume(
            run_id,
            ResumeInput(
                wait_id=wait_id or pending_wait.wait_id,
                kind=pending_wait.kind,
                payload={"decisions": {cid: bool(approved) for cid in call_ids}},
            ),
        )
        events: list[AgentEvent] = []
        observations = dict((record.checkpoint or {}).get("plan_observations") or {})
        replan_count = int((record.checkpoint or {}).get("plan_replan_count") or 0)
        tracker = BudgetTracker(budget or self.default_budget)

        if target_todo_id:
            target_item = plan.get(target_todo_id)
            if target_item is not None and target_item.status is TodoStatus.BLOCKED:
                if approved:
                    plan.mark_status(target_todo_id, TodoStatus.PENDING)
                else:
                    plan.mark_status(
                        target_todo_id,
                        TodoStatus.FAILED,
                        error_message="人工审批拒绝执行该待办项",
                    )
                    await self._persist_checkpoint(run_id, plan, observations, replan_count)
                    self._emit(events, plan.to_event(run_id=run_id, reason="approval_rejected"))
                    done_count = plan.progress["done"]
                    outcome = TaskOutcome.PARTIAL if done_count > 0 else TaskOutcome.FAILED
                    tr = TaskResult(
                        run_id=run_id,
                        run_phase=RunPhase.COMPLETED,
                        outcome=outcome,
                        text=f"待办项 '{target_item.title}' 未获批准，计划终止。",
                        data={"plan_version": plan.version, "progress": plan.progress},
                        error=TaskError(
                            code="approval_rejected",
                            message="用户拒绝高危待办审批",
                            source="planner",
                        ),
                    )
                    await self.lifecycle.complete(run_id, tr, reason="approval_rejected")
                    return PlanExecutionResult(
                        run_id=run_id,
                        task_result=tr,
                        plan=plan,
                        replan_count=replan_count,
                        events=tuple(events),
                        observations=observations,
                    )

        return await self._drive_loop(
            run_id=run_id,
            plan=plan,
            observations=observations,
            replan_count=replan_count,
            planning_calls=0,
            tracker=tracker,
            tool_ctx=tool_ctx,
            token=token,
            events=events,
            approved_todo_ids={target_todo_id} if approved and target_todo_id else set(),
        )

    async def _persist_checkpoint(
        self,
        run_id: str,
        plan: Plan,
        observations: dict[str, Any],
        replan_count: int,
    ) -> None:
        rec = await self.run_store.load(run_id)
        if rec is None:
            return
        save_plan_to_checkpoint(rec, plan)
        rec.checkpoint["plan_observations"] = copy.deepcopy(observations)
        rec.checkpoint["plan_replan_count"] = replan_count
        await self.run_store.save(rec)

    async def _drive_loop(
        self,
        *,
        run_id: str,
        plan: Plan,
        observations: dict[str, Any],
        replan_count: int,
        planning_calls: int,
        tracker: BudgetTracker,
        tool_ctx: ToolContext | None,
        token: CancellationToken | None,
        events: list[AgentEvent],
        approved_todo_ids: set[str] | None = None,
    ) -> PlanExecutionResult:
        approved_set = set(approved_todo_ids or ())
        with span("planner", f"execute:{plan.plan_id}", run_id=run_id) as sp:
            while True:
                try:
                    if token is not None:
                        token.check()
                except (RunCancelledError, RunDeadlineExceededError) as exc:
                    await self._persist_checkpoint(run_id, plan, observations, replan_count)
                    err = TaskError(
                        code="cancelled" if isinstance(exc, RunCancelledError) else "deadline_exceeded",
                        message=str(exc),
                        source="planner",
                    )
                    tr = TaskResult(
                        run_id=run_id,
                        run_phase=RunPhase.CANCELLED
                        if isinstance(exc, RunCancelledError)
                        else RunPhase.FAILED,
                        outcome=TaskOutcome.FAILED,
                        error=err,
                    )
                    if isinstance(exc, RunCancelledError):
                        await self.lifecycle.cancel(run_id, reason=str(exc))
                    else:
                        await self.lifecycle.fail(run_id, err, reason="deadline_exceeded")
                    return PlanExecutionResult(
                        run_id=run_id,
                        task_result=tr,
                        plan=plan,
                        planning_calls=planning_calls,
                        replan_count=replan_count,
                        events=tuple(events),
                        observations=observations,
                    )

                nxt = plan.next_runnable()
                if nxt is None:
                    break

                try:
                    tracker.consume_tool_call(1)
                except BudgetExceededError as exc:
                    await self._persist_checkpoint(run_id, plan, observations, replan_count)
                    err = TaskError(
                        code=exc.code,
                        message=str(exc),
                        source="planner",
                    )
                    tr = TaskResult(
                        run_id=run_id,
                        run_phase=RunPhase.COMPLETED,
                        outcome=TaskOutcome.PARTIAL if plan.progress["done"] > 0 else TaskOutcome.FAILED,
                        data={"plan_version": plan.version, "progress": plan.progress},
                        error=err,
                    )
                    await self.lifecycle.complete(run_id, tr, reason="budget_exceeded")
                    return PlanExecutionResult(
                        run_id=run_id,
                        task_result=tr,
                        plan=plan,
                        planning_calls=planning_calls,
                        replan_count=replan_count,
                        events=tuple(events),
                        observations=observations,
                    )

                plan.mark_status(nxt.todo_id, TodoStatus.IN_PROGRESS)
                await self._persist_checkpoint(run_id, plan, observations, replan_count)
                self._emit(events, plan.to_event(run_id=run_id, reason=f"start:{nxt.todo_id}"))

                eff_ctx = tool_ctx
                if eff_ctx is not None and not eff_ctx.run_id:
                    from dataclasses import replace

                    eff_ctx = replace(eff_ctx, run_id=run_id)
                elif eff_ctx is None:
                    eff_ctx = ToolContext(run_id=run_id)

                outcome: TodoRunOutcome = await self._maybe_await(
                    self.runner.run_todo(
                        nxt,
                        plan=plan,
                        observations=observations,
                        tool_ctx=eff_ctx,
                        token=token,
                        approved=nxt.todo_id in approved_set,
                    )
                )

                # 高危或外部等待：挂起运行并持久化计划检查点
                if outcome.wait_kind is not None or outcome.status is TodoStatus.BLOCKED:
                    plan.mark_status(
                        nxt.todo_id,
                        TodoStatus.BLOCKED,
                        error_message=outcome.wait_reason or None,
                    )
                    await self._persist_checkpoint(run_id, plan, observations, replan_count)
                    w_kind = outcome.wait_kind or WaitKind.APPROVAL
                    w_payload = dict(outcome.wait_payload or {})
                    w_payload.setdefault("todo_id", nxt.todo_id)
                    if w_kind is WaitKind.APPROVAL:
                        w_payload.setdefault("tool_call_ids", [nxt.todo_id])
                    elif w_kind is WaitKind.EXTERNAL_SIGNAL:
                        w_payload.setdefault("signal_key", f"plan:{plan.plan_id}:{nxt.todo_id}")
                    wait_rec = WaitRecord(
                        kind=w_kind,
                        prompt=outcome.wait_reason or f"待办项 {nxt.todo_id} 等待外部确认",
                        payload=w_payload,
                    )
                    await self.wait_manager.suspend(
                        run_id,
                        wait_rec,
                        reason=wait_rec.prompt,
                    )
                    self._emit(events, plan.to_event(run_id=run_id, reason=f"waiting:{nxt.todo_id}"))
                    tr = TaskResult(
                        run_id=run_id,
                        run_phase=RunPhase.WAITING,
                        outcome=TaskOutcome.PARTIAL,
                        text=wait_rec.prompt,
                        data={
                            "plan_id": plan.plan_id,
                            "plan_version": plan.version,
                            "wait_id": wait_rec.wait_id,
                            "progress": plan.progress,
                        },
                    )
                    return PlanExecutionResult(
                        run_id=run_id,
                        task_result=tr,
                        plan=plan,
                        planning_calls=planning_calls,
                        replan_count=replan_count,
                        wait_record=wait_rec,
                        events=tuple(events),
                        observations=observations,
                    )

                if outcome.status is TodoStatus.DONE:
                    plan.mark_status(
                        nxt.todo_id,
                        TodoStatus.DONE,
                        evidence=outcome.evidence,
                        output_summary=outcome.output_summary,
                    )
                    observations[nxt.todo_id] = (
                        outcome.data if outcome.data is not None else outcome.output_summary
                    )
                    await self._persist_checkpoint(run_id, plan, observations, replan_count)
                    self._emit(events, plan.to_event(run_id=run_id, reason=f"done:{nxt.todo_id}"))
                    continue

                # 失败处理：在 max_replans 上限内触发动态重规划
                plan.mark_status(
                    nxt.todo_id,
                    TodoStatus.FAILED,
                    output_summary=outcome.output_summary,
                    error_message=outcome.error_message or "步骤执行失败",
                )
                observations[f"{nxt.todo_id}_error"] = outcome.error_message or "failed"
                await self._persist_checkpoint(run_id, plan, observations, replan_count)

                if outcome.needs_replan:
                    if replan_count >= self.max_replans:
                        err = TaskError(
                            code="replan_limit_exceeded",
                            message=(
                                f"待办项 '{nxt.todo_id}' 失败且重规划次数已达上限 ({self.max_replans})"
                            ),
                            source="planner",
                            details={"replan_count": replan_count, "max_replans": self.max_replans},
                        )
                        tr = TaskResult(
                            run_id=run_id,
                            run_phase=RunPhase.COMPLETED,
                            outcome=TaskOutcome.PARTIAL
                            if plan.progress["done"] > 0
                            else TaskOutcome.FAILED,
                            text=err.message,
                            data={"plan_version": plan.version, "progress": plan.progress},
                            error=err,
                        )
                        await self.lifecycle.complete(run_id, tr, reason="replan_limit_exceeded")
                        return PlanExecutionResult(
                            run_id=run_id,
                            task_result=tr,
                            plan=plan,
                            planning_calls=planning_calls,
                            replan_count=replan_count,
                            events=tuple(events),
                            observations=observations,
                        )

                    try:
                        tracker.consume_llm_call()
                        planning_calls += 1
                    except BudgetExceededError as exc:
                        err = TaskError(code=exc.code, message=str(exc), source="planner")
                        tr = TaskResult(
                            run_id=run_id,
                            run_phase=RunPhase.COMPLETED,
                            outcome=TaskOutcome.PARTIAL
                            if plan.progress["done"] > 0
                            else TaskOutcome.FAILED,
                            error=err,
                        )
                        await self.lifecycle.complete(run_id, tr, reason="budget_exceeded")
                        return PlanExecutionResult(
                            run_id=run_id,
                            task_result=tr,
                            plan=plan,
                            planning_calls=planning_calls,
                            replan_count=replan_count,
                            events=tuple(events),
                            observations=observations,
                        )

                    revised = await self._maybe_await(
                        self.generator.replan(
                            plan,
                            nxt,
                            outcome.error_message or "步骤失败",
                            observations,
                        )
                    )
                    if revised:
                        replan_count += 1
                        plan.apply_revision(
                            revised,
                            reason=f"step_failed:{nxt.todo_id}:{outcome.error_message or 'failed'}",
                            preserve_completed=True,
                        )
                        await self._persist_checkpoint(run_id, plan, observations, replan_count)
                        self._emit(events, plan.to_event(run_id=run_id, reason=f"replan:v{plan.version}"))
                        continue

                # 无法重规划则终止
                err = TaskError(
                    code="plan_step_failed",
                    message=outcome.error_message or f"待办项 '{nxt.todo_id}' 执行失败",
                    source="planner",
                )
                tr = TaskResult(
                    run_id=run_id,
                    run_phase=RunPhase.COMPLETED,
                    outcome=TaskOutcome.PARTIAL if plan.progress["done"] > 0 else TaskOutcome.FAILED,
                    text=err.message,
                    data={"plan_version": plan.version, "progress": plan.progress},
                    error=err,
                )
                await self.lifecycle.complete(run_id, tr, reason="plan_step_failed")
                return PlanExecutionResult(
                    run_id=run_id,
                    task_result=tr,
                    plan=plan,
                    planning_calls=planning_calls,
                    replan_count=replan_count,
                    events=tuple(events),
                    observations=observations,
                )

            # 全部可执行项完成 → 汇总并完成运行
            summary_lines = [
                f"- {item.title}: {item.output_summary}"
                for item in plan.items
                if item.status is TodoStatus.DONE
            ]
            final_text = "\n".join(summary_lines) or f"已完成计划：{plan.goal}"
            outcome_val = (
                TaskOutcome.SUCCEEDED
                if plan.is_complete
                else (TaskOutcome.PARTIAL if plan.progress["done"] > 0 else TaskOutcome.FAILED)
            )
            tr = TaskResult(
                run_id=run_id,
                run_phase=RunPhase.COMPLETED,
                outcome=outcome_val,
                text=final_text,
                data={
                    "plan_id": plan.plan_id,
                    "plan_version": plan.version,
                    "replan_count": replan_count,
                    "progress": plan.progress,
                    "revisions": [r.to_record() for r in plan.revisions],
                },
                error=(
                    None
                    if outcome_val is TaskOutcome.SUCCEEDED
                    else TaskError(code="plan_incomplete", message="计划存在未完成待办项", source="planner")
                ),
            )
            await self.lifecycle.complete(run_id, tr)
            sp.update(plan_version=plan.version, replan_count=replan_count, outcome=outcome_val.value)
            return PlanExecutionResult(
                run_id=run_id,
                task_result=tr,
                plan=plan,
                planning_calls=planning_calls,
                replan_count=replan_count,
                events=tuple(events),
                observations=observations,
            )


class PlannerStep:
    """实现 16.5 WorkflowStep 协议的规划步骤积木：可直接嵌入任意 Workflow 流水线。"""

    kind: str = "planner"

    def __init__(
        self,
        name: str,
        executor: PlanExecutor,
        *,
        goal_key: str = "goal",
    ) -> None:
        self.name = name
        self.executor = executor
        self.goal_key = goal_key

    async def execute(self, ctx: Any) -> Any:
        from agent.workflow import StepError, StepResult

        goal = str(ctx.inputs.get(self.goal_key) or ctx.inputs.get("query") or "").strip()
        if not goal:
            return StepResult.failed(
                StepError(
                    code="missing_goal",
                    message=f"PlannerStep '{self.name}' 缺少输入字段 '{self.goal_key}'",
                    step_name=self.name,
                    step_kind=self.kind,
                )
            )
        res = await self.executor.execute(
            goal,
            session_id=ctx.session_id,
            user_id=ctx.user_id,
            context=dict(ctx.inputs),
            tool_ctx=ctx.tool_ctx,
            token=ctx.token,
        )
        if res.wait_record is not None:
            return StepResult.waiting(
                {
                    "plan_run_id": res.run_id,
                    "wait_id": res.wait_record.wait_id,
                    "reason": res.wait_record.prompt,
                },
                child_run_ids=(res.run_id,),
            )
        if res.task_result.outcome is TaskOutcome.SUCCEEDED:
            return StepResult.succeeded(
                {
                    "text": res.task_result.text,
                    "plan_version": res.plan.version if res.plan else 0,
                    "bypassed_planning": res.bypassed_planning,
                    "observations": res.observations,
                },
                child_run_ids=(res.run_id,),
            )
        return StepResult.failed(
            StepError(
                code=(res.task_result.error.code if res.task_result.error else "plan_failed"),
                message=(
                    res.task_result.error.message
                    if res.task_result.error
                    else (res.task_result.text or "规划执行失败")
                ),
                step_name=self.name,
                step_kind=self.kind,
            ),
            child_run_ids=(res.run_id,),
        )
