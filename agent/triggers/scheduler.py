"""TriggerSpec 与防漂移定时调度器：Cron/Interval/One-shot、并发策略与最小权限服务账号。"""
from __future__ import annotations

import asyncio
import copy
import datetime as dt
import math
import re
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from agent.execution_policy import RunBudget
from agent.task import TaskRequest
from agent.tools.base import ToolContext

if TYPE_CHECKING:
    from agent.client import AgentClient, RunHandle

_TRIGGER_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_SAFE_SESSION_RE = re.compile(r"[^A-Za-z0-9_\-]+")


class TriggerValidationError(ValueError):
    """TriggerSpec 配置非法或缺少无人值守强制护栏（预算/超时）时抛出。"""


class ScheduleKind(str, Enum):
    """定时触发器类型。"""

    CRON = "cron"
    INTERVAL = "interval"
    ONE_SHOT = "one_shot"


class ConcurrencyPolicy(str, Enum):
    """上一轮尚未结束时新一次触发到达的并发策略。"""

    SKIP = "skip"
    QUEUE = "queue"
    CANCEL_PREVIOUS = "cancel_previous"


class TriggerFireStatus(str, Enum):
    """单次触发调度回执状态。"""

    DISPATCHED = "DISPATCHED"
    SKIPPED = "SKIPPED"
    QUEUED = "QUEUED"
    FAILED = "FAILED"


def _parse_cron_field(
    raw: str,
    min_val: int,
    max_val: int,
    *,
    allow_sunday_7: bool = False,
) -> set[int]:
    values: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            raise TriggerValidationError(f"Cron 字段包含空项: {raw!r}")
        step = 1
        if "/" in part:
            base, step_str = part.split("/", 1)
            if not step_str.isdigit() or int(step_str) < 1:
                raise TriggerValidationError(f"Cron 步长非法: {part!r}")
            step = int(step_str)
        else:
            base = part

        if base == "*":
            start, end = min_val, max_val
        elif "-" in base:
            s_str, e_str = base.split("-", 1)
            if not (s_str.isdigit() and e_str.isdigit()):
                raise TriggerValidationError(f"Cron 区间非法: {part!r}")
            start, end = int(s_str), int(e_str)
        elif base.isdigit():
            val = int(base)
            start = end = val
        else:
            raise TriggerValidationError(f"Cron 项非法: {part!r}")

        hi = 7 if allow_sunday_7 else max_val
        if start < min_val or end > hi or start > end:
            raise TriggerValidationError(
                f"Cron 取值超出范围 [{min_val}, {hi}]: {part!r}"
            )
        for v in range(start, end + 1, step):
            values.add(0 if (allow_sunday_7 and v == 7) else v)
    if not values:
        raise TriggerValidationError(f"Cron 字段解析为空: {raw!r}")
    return values


def _parse_cron_5(expr: str) -> tuple[set[int], set[int], set[int], set[int], set[int]]:
    if not isinstance(expr, str) or not expr.strip():
        raise TriggerValidationError("cron_expr 不能为空")
    fields = expr.strip().split()
    if len(fields) != 5:
        raise TriggerValidationError(
            f"仅支持标准 5 段 Cron 表达式 (min hour dom month dow): {expr!r}"
        )
    minutes = _parse_cron_field(fields[0], 0, 59)
    hours = _parse_cron_field(fields[1], 0, 23)
    doms = _parse_cron_field(fields[2], 1, 31)
    months = _parse_cron_field(fields[3], 1, 12)
    dows = _parse_cron_field(fields[4], 0, 6, allow_sunday_7=True)
    return minutes, hours, doms, months, dows


def validate_cron_expression(expr: str) -> None:
    """校验 5 段 Cron 表达式语法与范围。"""
    _parse_cron_5(expr)


def next_cron_timestamp(
    expr: str,
    after_ts: float,
) -> float:
    """计算严格晚于 after_ts 的下一次 Cron 触发 UTC 时间戳（优先尝试 croniter，缺省纯 Python 计算）。"""
    minutes, hours, doms, months, dows = _parse_cron_5(expr)
    try:
        from croniter import croniter  # type: ignore[import-not-found]

        base = dt.datetime.fromtimestamp(after_ts, tz=dt.timezone.utc)
        return float(croniter(expr, base).get_next(float))
    except ImportError:
        pass

    # 纯 Python 零依赖防漂移匹配：遵循标准 Vixie Cron 语义（dom 与 dow 同时受限时取 OR）
    raw_fields = expr.strip().split()
    dom_restricted = raw_fields[2] != "*"
    dow_restricted = raw_fields[4] != "*"
    base_sec = int(math.floor(after_ts))
    candidate = dt.datetime.fromtimestamp(
        (base_sec // 60 + 1) * 60,
        tz=dt.timezone.utc,
    )
    limit = candidate + dt.timedelta(days=366 * 4)
    while candidate <= limit:
        if candidate.month not in months:
            next_month = candidate.month + 1
            next_year = candidate.year + (1 if next_month > 12 else 0)
            next_month = 1 if next_month > 12 else next_month
            candidate = dt.datetime(next_year, next_month, 1, 0, 0, tzinfo=dt.timezone.utc)
            continue
        # Python weekday(): Mon=0..Sun=6 → Cron dow: Sun=0, Mon=1..Sat=6
        cron_dow = (candidate.weekday() + 1) % 7
        if dom_restricted and dow_restricted:
            day_match = (candidate.day in doms) or (cron_dow in dows)
        else:
            day_match = (candidate.day in doms) and (cron_dow in dows)
        if not day_match:
            candidate = (candidate + dt.timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if candidate.hour not in hours:
            candidate = (candidate + dt.timedelta(hours=1)).replace(minute=0)
            continue
        if candidate.minute not in minutes:
            candidate = candidate + dt.timedelta(minutes=1)
            continue
        return candidate.timestamp()
    raise TriggerValidationError(f"无法在有效时间窗口内计算 Cron 下次触发时间: {expr!r}")


def _budget_has_limit(budget: RunBudget | None) -> bool:
    if budget is None:
        return False
    return any(
        val is not None
        for val in (
            budget.max_total_tokens,
            budget.max_tool_calls,
            budget.max_llm_calls,
        )
    )


@dataclass(frozen=True)
class ServiceAccountContext:
    """无人值守触发器绑定的显式最小权限服务账号上下文。"""

    service_account_id: str
    tenant_id: str = "default"
    roles: frozenset[str] = field(default_factory=frozenset)
    permissions: frozenset[str] = field(default_factory=frozenset)
    invocation_source: str = "schedule"

    def __post_init__(self) -> None:
        if not isinstance(self.service_account_id, str) or not self.service_account_id.strip():
            raise TriggerValidationError("service_account_id 不能为空")
        object.__setattr__(self, "service_account_id", self.service_account_id.strip())
        object.__setattr__(self, "tenant_id", (self.tenant_id or "default").strip() or "default")
        object.__setattr__(self, "roles", frozenset(self.roles))
        object.__setattr__(self, "permissions", frozenset(self.permissions))
        src = (self.invocation_source or "schedule").strip()
        object.__setattr__(self, "invocation_source", src)

    def to_tool_context(
        self,
        *,
        session_id: str,
        run_id: str | None = None,
    ) -> ToolContext:
        return ToolContext(
            session_id=session_id,
            user_id=f"svc:{self.service_account_id}",
            run_id=run_id,
            tenant_id=self.tenant_id,
            roles=self.roles,
            permissions=self.permissions,
            invocation_source=self.invocation_source,
        )


@dataclass(frozen=True)
class TriggerSpec:
    """定时触发器声明契约（Cron / Interval / One-shot + 并发策略 + 最小权限 + 强制预算/超时）。"""

    trigger_id: str
    schedule_kind: ScheduleKind
    service_account: ServiceAccountContext
    prompt: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    cron_expr: str | None = None
    interval_seconds: float | None = None
    run_at: float | None = None
    concurrency_policy: ConcurrencyPolicy = ConcurrencyPolicy.SKIP
    budget: RunBudget | None = None
    deadline_seconds: float | None = None
    session_prefix: str = "sched"
    enabled: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.trigger_id, str) or not _TRIGGER_ID_RE.match(self.trigger_id.strip()):
            raise TriggerValidationError("trigger_id 只能包含字母、数字、下划线和短横线，长度 1~64")
        tid = self.trigger_id.strip()
        object.__setattr__(self, "trigger_id", tid)
        object.__setattr__(self, "name", (self.name or tid).strip())

        kind = (
            self.schedule_kind
            if isinstance(self.schedule_kind, ScheduleKind)
            else ScheduleKind(self.schedule_kind)
        )
        object.__setattr__(self, "schedule_kind", kind)

        policy = (
            self.concurrency_policy
            if isinstance(self.concurrency_policy, ConcurrencyPolicy)
            else ConcurrencyPolicy(self.concurrency_policy)
        )
        object.__setattr__(self, "concurrency_policy", policy)

        if (self.prompt is None or not self.prompt.strip()) and not self.params:
            raise TriggerValidationError("TriggerSpec 必须至少提供 prompt 或 params 之一")

        if kind is ScheduleKind.CRON:
            if not self.cron_expr:
                raise TriggerValidationError("CRON 触发器必须提供 cron_expr")
            validate_cron_expression(self.cron_expr)
        elif kind is ScheduleKind.INTERVAL:
            if (
                self.interval_seconds is None
                or isinstance(self.interval_seconds, bool)
                or not isinstance(self.interval_seconds, (int, float))
                or not math.isfinite(self.interval_seconds)
                or self.interval_seconds <= 0
            ):
                raise TriggerValidationError("INTERVAL 触发器的 interval_seconds 必须是 > 0 的有限数字")
            object.__setattr__(self, "interval_seconds", float(self.interval_seconds))
        elif kind is ScheduleKind.ONE_SHOT:
            if (
                self.run_at is None
                or isinstance(self.run_at, bool)
                or not isinstance(self.run_at, (int, float))
                or not math.isfinite(self.run_at)
            ):
                raise TriggerValidationError("ONE_SHOT 触发器必须提供有效的 run_at 时间戳")
            object.__setattr__(self, "run_at", float(self.run_at))

        if self.deadline_seconds is not None:
            if (
                isinstance(self.deadline_seconds, bool)
                or not isinstance(self.deadline_seconds, (int, float))
                or not math.isfinite(self.deadline_seconds)
                or self.deadline_seconds <= 0
            ):
                raise TriggerValidationError("deadline_seconds 必须是 > 0 的有限数字")
            object.__setattr__(self, "deadline_seconds", float(self.deadline_seconds))

        object.__setattr__(self, "params", copy.deepcopy(self.params))
        object.__setattr__(self, "metadata", copy.deepcopy(self.metadata))

    def require_unattended_guards(self) -> None:
        """强制无人值守触发器必须配置明确 RunBudget 与 deadline_seconds。"""
        if not _budget_has_limit(self.budget):
            raise TriggerValidationError(
                f"无人值守触发器 '{self.trigger_id}' 必须配置至少包含一项限额的 RunBudget"
            )
        if self.deadline_seconds is None or self.deadline_seconds <= 0:
            raise TriggerValidationError(
                f"无人值守触发器 '{self.trigger_id}' 必须配置正数 deadline_seconds 超时上限"
            )

    def build_task_request(
        self,
        *,
        fire_at: float,
        fire_seq: int,
    ) -> TaskRequest:
        clean_prefix = _SAFE_SESSION_RE.sub("_", self.session_prefix).strip("_") or "sched"
        clean_tid = _SAFE_SESSION_RE.sub("_", self.trigger_id).strip("_") or "t"
        sid = f"{clean_prefix}_{clean_tid}_{fire_seq}"[:64]
        return TaskRequest(
            session_id=sid,
            text=self.prompt,
            params=dict(self.params),
            metadata={
                **self.metadata,
                "trigger_id": self.trigger_id,
                "trigger_name": self.name,
                "schedule_kind": self.schedule_kind.value,
                "fire_at": fire_at,
                "fire_seq": fire_seq,
                "service_account_id": self.service_account.service_account_id,
            },
        )


@dataclass(frozen=True)
class TriggerFireRecord:
    """一次定时触发的执行/跳过/入队记录。"""

    trigger_id: str
    fire_seq: int
    scheduled_at: float
    fired_at: float
    status: TriggerFireStatus
    run_id: str | None = None
    cancelled_previous_run_id: str | None = None
    reason: str = ""
    request_id: str | None = None


@runtime_checkable
class TriggerRunExecutor(Protocol):
    """触发器与底层运行时解耦的执行适配器协议。"""

    async def start_run(
        self,
        request: TaskRequest,
        *,
        tool_ctx: ToolContext,
        budget: RunBudget | None,
        deadline_at: float | None,
        spec: TriggerSpec,
    ) -> str:
        """提交 TaskRequest 启动一次运行，返回 run_id。"""

    async def is_run_active(self, run_id: str) -> bool:
        """判断指定 run_id 是否仍处于非终态（RUNNING/WAITING）。"""

    async def cancel_run(
        self,
        run_id: str,
        *,
        reason: str = "superseded_by_schedule",
    ) -> None:
        """请求取消指定运行。"""


class AgentClientTriggerExecutor:
    """基于 V2.0 AgentClient 的标准触发执行器（统一复用 TaskRequest / RunBudget / ToolContext）。"""

    def __init__(
        self,
        client: AgentClient,
        *,
        background: bool = False,
    ) -> None:
        self.client = client
        self.background = background
        self.handles: dict[str, RunHandle] = {}

    async def start_run(
        self,
        request: TaskRequest,
        *,
        tool_ctx: ToolContext,
        budget: RunBudget | None,
        deadline_at: float | None,
        spec: TriggerSpec,
    ) -> str:
        handle = await self.client.submit(
            request,
            user_id=tool_ctx.user_id,
            deadline_at=deadline_at,
            tool_ctx=tool_ctx,
            budget=budget,
            background=self.background,
        )
        self.handles[handle.run_id] = handle
        return handle.run_id

    async def is_run_active(self, run_id: str) -> bool:
        view = await self.client.get_run(run_id)
        return not view.is_terminal

    async def cancel_run(
        self,
        run_id: str,
        *,
        reason: str = "superseded_by_schedule",
    ) -> None:
        await self.client.cancel(run_id, reason=reason)


@dataclass
class _TriggerState:
    spec: TriggerSpec
    next_fire_at: float | None
    fire_seq: int = 0
    active_run_id: str | None = None
    pending_queue: deque[tuple[float, int]] = field(default_factory=deque)
    consumed_one_shot: bool = False


class TriggerScheduler:
    """防漂移定时调度器：支持可注入时钟、Cron/Interval/One-shot 与三种并发策略。"""

    def __init__(
        self,
        executor: TriggerRunExecutor,
        *,
        clock: Callable[[], float] = time.time,
        enforce_unattended_guard: bool = True,
        on_dispatch_error: Callable[[TriggerSpec, TaskRequest, Exception], Awaitable[None] | None] | None = None,
    ) -> None:
        self.executor = executor
        self.clock = clock
        self.enforce_unattended_guard = enforce_unattended_guard
        self.on_dispatch_error = on_dispatch_error
        self._triggers: dict[str, _TriggerState] = {}
        self.history: list[TriggerFireRecord] = []

    def _compute_initial_next_fire(
        self,
        spec: TriggerSpec,
        now: float,
    ) -> float | None:
        if not spec.enabled:
            return None
        if spec.schedule_kind is ScheduleKind.CRON:
            assert spec.cron_expr is not None
            return next_cron_timestamp(spec.cron_expr, now)
        if spec.schedule_kind is ScheduleKind.INTERVAL:
            assert spec.interval_seconds is not None
            return now + spec.interval_seconds
        assert spec.run_at is not None
        return spec.run_at

    def _advance_next_fire(
        self,
        state: _TriggerState,
        scheduled_at: float,
        now: float,
    ) -> float | None:
        spec = state.spec
        if spec.schedule_kind is ScheduleKind.ONE_SHOT:
            state.consumed_one_shot = True
            return None
        if spec.schedule_kind is ScheduleKind.INTERVAL:
            assert spec.interval_seconds is not None
            # 严格以理论 scheduled_at 为基准步进，消除任务耗时或 tick 抖动造成的时钟漂移
            nxt = scheduled_at + spec.interval_seconds
            while nxt <= now:
                nxt += spec.interval_seconds
            return nxt
        assert spec.cron_expr is not None
        return next_cron_timestamp(spec.cron_expr, max(scheduled_at, now))

    def register(
        self,
        spec: TriggerSpec,
        *,
        start_at: float | None = None,
    ) -> None:
        if self.enforce_unattended_guard:
            spec.require_unattended_guards()
        if spec.trigger_id in self._triggers:
            raise TriggerValidationError(f"触发器 '{spec.trigger_id}' 已注册")
        now = self.clock() if start_at is None else start_at
        nxt = self._compute_initial_next_fire(spec, now)
        self._triggers[spec.trigger_id] = _TriggerState(
            spec=spec,
            next_fire_at=nxt,
        )

    def unregister(self, trigger_id: str) -> bool:
        return self._triggers.pop(trigger_id, None) is not None

    def get_next_fire_at(self, trigger_id: str) -> float | None:
        st = self._triggers.get(trigger_id)
        return st.next_fire_at if st is not None else None

    def list_triggers(self) -> list[TriggerSpec]:
        return [st.spec for st in self._triggers.values()]

    async def _refresh_active(self, state: _TriggerState) -> bool:
        if state.active_run_id is None:
            return False
        active = await self.executor.is_run_active(state.active_run_id)
        if not active:
            state.active_run_id = None
        return active

    async def _dispatch(
        self,
        state: _TriggerState,
        *,
        scheduled_at: float,
        fire_seq: int,
        fired_at: float,
        cancelled_prev: str | None = None,
    ) -> TriggerFireRecord:
        spec = state.spec
        req = spec.build_task_request(
            fire_at=fired_at,
            fire_seq=fire_seq,
        )
        tctx = spec.service_account.to_tool_context(session_id=req.session_id)
        deadline_at = (
            fired_at + spec.deadline_seconds
            if spec.deadline_seconds is not None
            else None
        )
        try:
            run_id = await self.executor.start_run(
                req,
                tool_ctx=tctx,
                budget=spec.budget,
                deadline_at=deadline_at,
                spec=spec,
            )
            state.active_run_id = run_id
            rec = TriggerFireRecord(
                trigger_id=spec.trigger_id,
                fire_seq=fire_seq,
                scheduled_at=scheduled_at,
                fired_at=fired_at,
                status=TriggerFireStatus.DISPATCHED,
                run_id=run_id,
                cancelled_previous_run_id=cancelled_prev,
                request_id=req.request_id,
            )
        except Exception as exc:
            if self.on_dispatch_error is not None:
                cb = self.on_dispatch_error(spec, req, exc)
                if asyncio.iscoroutine(cb) or isinstance(cb, Awaitable):
                    await cb
            rec = TriggerFireRecord(
                trigger_id=spec.trigger_id,
                fire_seq=fire_seq,
                scheduled_at=scheduled_at,
                fired_at=fired_at,
                status=TriggerFireStatus.FAILED,
                cancelled_previous_run_id=cancelled_prev,
                reason=f"{type(exc).__name__}: {exc}",
                request_id=req.request_id,
            )
        self.history.append(rec)
        return rec

    async def tick(self, now: float | None = None) -> list[TriggerFireRecord]:
        """推进调度器至当前时钟时刻 now，执行到期触发与已排队任务。"""
        current = self.clock() if now is None else now
        emitted: list[TriggerFireRecord] = []

        for state in list(self._triggers.values()):
            spec = state.spec
            if not spec.enabled:
                continue

            # 1. 若有队列等待项且当前空闲，优先消化队列
            still_active = await self._refresh_active(state)
            if not still_active and state.pending_queue:
                q_sched, q_seq = state.pending_queue.popleft()
                emitted.append(
                    await self._dispatch(
                        state,
                        scheduled_at=q_sched,
                        fire_seq=q_seq,
                        fired_at=current,
                    )
                )
                still_active = await self._refresh_active(state)

            # 2. 检查新一次到期触发
            if state.next_fire_at is None or current < state.next_fire_at:
                continue

            scheduled_at = state.next_fire_at
            state.fire_seq += 1
            fire_seq = state.fire_seq
            state.next_fire_at = self._advance_next_fire(state, scheduled_at, current)

            if still_active:
                if spec.concurrency_policy is ConcurrencyPolicy.SKIP:
                    rec = TriggerFireRecord(
                        trigger_id=spec.trigger_id,
                        fire_seq=fire_seq,
                        scheduled_at=scheduled_at,
                        fired_at=current,
                        status=TriggerFireStatus.SKIPPED,
                        reason=f"previous_run_active:{state.active_run_id}",
                    )
                    self.history.append(rec)
                    emitted.append(rec)
                    continue

                if spec.concurrency_policy is ConcurrencyPolicy.QUEUE:
                    state.pending_queue.append((scheduled_at, fire_seq))
                    rec = TriggerFireRecord(
                        trigger_id=spec.trigger_id,
                        fire_seq=fire_seq,
                        scheduled_at=scheduled_at,
                        fired_at=current,
                        status=TriggerFireStatus.QUEUED,
                        reason=f"queued_behind:{state.active_run_id}",
                    )
                    self.history.append(rec)
                    emitted.append(rec)
                    continue

                # CANCEL_PREVIOUS
                prev_id = state.active_run_id
                assert prev_id is not None
                await self.executor.cancel_run(
                    prev_id,
                    reason=f"superseded_by_schedule:{spec.trigger_id}:{fire_seq}",
                )
                state.active_run_id = None
                emitted.append(
                    await self._dispatch(
                        state,
                        scheduled_at=scheduled_at,
                        fire_seq=fire_seq,
                        fired_at=current,
                        cancelled_prev=prev_id,
                    )
                )
                continue

            emitted.append(
                await self._dispatch(
                    state,
                    scheduled_at=scheduled_at,
                    fire_seq=fire_seq,
                    fired_at=current,
                )
            )

        return emitted
