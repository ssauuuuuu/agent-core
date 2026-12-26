"""Workflow 与 ReAct 组合编排：确定性步骤、工具、分支、并行、子流程与 Agent 审批恢复。"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from agent.engine.core import Agent
from agent.engine.events import (
    APPROVAL_REQUIRED,
    CONTENT_DELTA,
    DONE,
    RUN_START,
    TOOL_CALL_RESULT,
    TOOL_CALL_START,
)
from agent.execution_policy import RunBudget
from agent.hooks import (
    BaseExtension,
    ExtensionHook,
    HookBlockedError,
    HookEmitResult,
    HookError,
    HookExecutionError,
    HookManager,
    HookStage,
    coerce_hook_manager,
)
from agent.message import ToolCallItem
from agent.observability.tracer import (
    Trace,
    Tracer,
    activate_trace,
    current_trace,
    deactivate_trace,
    span,
)
from agent.result import TaskError, TaskOutcome, TaskResult
from agent.run_control import (
    CancellationToken,
    RunAlreadyActiveError,
    RunCancelledError,
    RunController,
    RunDeadlineExceededError,
)
from agent.run_lifecycle import RunLifecycle, get_run_result
from agent.run_state import RunPhase, RunRecord
from agent.run_store import InMemoryRunStore, RunStore
from agent.run_wait import (
    ResumeInput,
    RunWaitManager,
    WaitKind,
    WaitMismatchError,
    WaitRecord,
    get_pending_wait,
    validate_resume_input,
)
from agent.tools.base import ToolContext
from agent.tools.contracts import ToolResultStatus
from agent.tools.executor import ToolExecutor

logger = logging.getLogger(__name__)

_SAFE_SID_CHARS = re.compile(r"[^A-Za-z0-9_\-]+")
_SENTINEL = object()


class WorkflowError(RuntimeError):
    """Workflow 编排异常基类。"""


class WorkflowValidationError(ValueError):
    """Workflow 或步骤定义非法时抛出。"""


class WorkflowStepError(WorkflowError):
    """步骤执行失败需要显式中止流程时抛出。"""

    def __init__(self, error: StepError) -> None:
        self.step_error = error
        super().__init__(error.message)


class StepStatus(str, Enum):
    """单个编排步骤的执行状态。"""

    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    WAITING = "WAITING"
    CANCELLED = "CANCELLED"
    SKIPPED = "SKIPPED"


def _clean_non_empty(
    value: Any,
    field_name: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowValidationError(f"{field_name} 必须是非空字符串")
    return value.strip()


def _clean_timeout(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WorkflowValidationError("timeout 必须是大于 0 的数字或 None")
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise WorkflowValidationError("timeout 必须是有限且大于 0 的秒数")
    return num


def _to_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, Enum):
        return _to_json_safe(value.value)
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_to_json_safe(v) for v in sorted(value, key=str)]
    return str(value)


def _child_session_id(
    parent_session_id: str,
    suffix: str,
) -> str:
    """生成满足 SessionStore 正则 ^[A-Za-z0-9_\\-]{1,64}$ 的子会话 ID。"""
    clean_parent = _SAFE_SID_CHARS.sub("_", parent_session_id).strip("_") or "wf"
    clean_suffix = _SAFE_SID_CHARS.sub("_", suffix).strip("_")
    digest = hashlib.sha256(
        f"{parent_session_id}::{suffix}".encode("utf-8")
    ).hexdigest()[:10]
    if not clean_suffix:
        clean_suffix = f"step_{digest}"
    combined = f"{clean_parent}__{clean_suffix}"
    if len(combined) <= 64:
        return combined
    prefix = clean_parent[:36].rstrip("_") or "wf"
    return f"{prefix}__{clean_suffix[:12]}_{digest}"[:64]


def _join_path(
    prefix: str,
    name: str,
) -> str:
    return f"{prefix}/{name}" if prefix else name


def _merge_unique_ids(
    existing: list[str],
    incoming: Iterable[str],
) -> None:
    seen = set(existing)
    for item in incoming:
        if item and item not in seen:
            seen.add(item)
            existing.append(item)


def _merge_unique_sources(
    existing: list[dict[str, Any]],
    incoming: Iterable[dict[str, Any]],
) -> None:
    seen = {
        (
            r.get("layer", ""),
            r.get("source_id", ""),
            r.get("item_id", ""),
            r.get("status", ""),
        )
        for r in existing
    }
    for rec in incoming:
        key = (
            rec.get("layer", ""),
            rec.get("source_id", ""),
            rec.get("item_id", ""),
            rec.get("status", ""),
        )
        if key not in seen:
            seen.add(key)
            existing.append(copy.deepcopy(rec))


async def _await_with_token(
    awaitable: Awaitable[Any],
    token: CancellationToken,
    *,
    timeout: float | None = None,
) -> Any:
    """在单步 timeout、父 run deadline_at 与取消令牌三重约束下等待异步对象。"""
    token.check()
    remaining = token.remaining_seconds()
    effective_timeout: float | None = timeout
    if remaining is not None:
        effective_timeout = (
            remaining
            if effective_timeout is None
            else min(effective_timeout, remaining)
        )
    run_task = asyncio.ensure_future(awaitable)
    cancel_task = asyncio.create_task(token.wait_cancelled())
    try:
        done, _ = await asyncio.wait(
            {run_task, cancel_task},
            timeout=effective_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done:
            run_task.cancel()
            await asyncio.gather(
                run_task,
                return_exceptions=True,
            )
            token.check()
        if run_task not in done:
            run_task.cancel()
            await asyncio.gather(
                run_task,
                return_exceptions=True,
            )
            if token.is_expired():
                token.check()
            raise TimeoutError(f"步骤执行超时 ({timeout}s)")
        return run_task.result()
    finally:
        if not run_task.done():
            run_task.cancel()
            await asyncio.gather(
                run_task,
                return_exceptions=True,
            )
        if not cancel_task.done():
            cancel_task.cancel()
        await asyncio.gather(
            cancel_task,
            return_exceptions=True,
        )


async def _next_event_or_sentinel(iterator: Any) -> Any:
    """将 StopAsyncIteration 转为哨兵，避免在 Task 内触发 PEP 479 RuntimeError。"""
    try:
        return await iterator.__anext__()
    except StopAsyncIteration:
        return _SENTINEL


@dataclass(frozen=True)
class StepError:
    """结构化步骤错误信息。"""

    code: str
    message: str
    step_name: str
    step_kind: str
    retryable: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "step_name": self.step_name,
            "step_kind": self.step_kind,
            "retryable": self.retryable,
            "details": _to_json_safe(self.details),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> StepError:
        return cls(
            code=str(raw.get("code", "step_error")),
            message=str(raw.get("message", "")),
            step_name=str(raw.get("step_name", "")),
            step_kind=str(raw.get("step_kind", "")),
            retryable=bool(raw.get("retryable", False)),
            details=dict(raw.get("details") or {}),
        )


@dataclass(frozen=True)
class StepExecutionRecord:
    """单个步骤执行轨迹（含嵌套路径与关联子 run_id）。"""

    step_name: str
    step_kind: str
    path: str
    status: StepStatus
    run_id: str
    duration_ms: float
    child_run_id: str | None = None
    error: StepError | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "step_name": self.step_name,
            "step_kind": self.step_kind,
            "path": self.path,
            "status": self.status.value,
            "run_id": self.run_id,
            "child_run_id": self.child_run_id,
            "duration_ms": round(self.duration_ms, 2),
            "error": self.error.to_record() if self.error is not None else None,
            "metadata": _to_json_safe(self.metadata),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> StepExecutionRecord:
        err_raw = raw.get("error")
        return cls(
            step_name=str(raw.get("step_name", "")),
            step_kind=str(raw.get("step_kind", "")),
            path=str(raw.get("path", "")),
            status=StepStatus(raw["status"]),
            run_id=str(raw.get("run_id", "")),
            child_run_id=raw.get("child_run_id"),
            duration_ms=float(raw.get("duration_ms", 0.0)),
            error=StepError.from_record(err_raw) if isinstance(err_raw, dict) else None,
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True)
class StepResult:
    """单步统一返回结构。"""

    status: StepStatus
    output: Any = None
    error: StepError | None = None
    wait_payload: dict[str, Any] | None = None
    records: tuple[StepExecutionRecord, ...] = ()
    child_run_ids: tuple[str, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def succeeded(
        cls,
        output: Any = None,
        *,
        records: tuple[StepExecutionRecord, ...] = (),
        child_run_ids: tuple[str, ...] = (),
        sources: tuple[dict[str, Any], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> StepResult:
        return cls(
            status=StepStatus.SUCCEEDED,
            output=output,
            records=records,
            child_run_ids=child_run_ids,
            sources=sources,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def failed(
        cls,
        error: StepError,
        *,
        output: Any = None,
        records: tuple[StepExecutionRecord, ...] = (),
        child_run_ids: tuple[str, ...] = (),
        sources: tuple[dict[str, Any], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> StepResult:
        return cls(
            status=StepStatus.FAILED,
            output=output,
            error=error,
            records=records,
            child_run_ids=child_run_ids,
            sources=sources,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def waiting(
        cls,
        wait_payload: dict[str, Any],
        *,
        output: Any = None,
        records: tuple[StepExecutionRecord, ...] = (),
        child_run_ids: tuple[str, ...] = (),
        sources: tuple[dict[str, Any], ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> StepResult:
        return cls(
            status=StepStatus.WAITING,
            output=output,
            wait_payload=dict(wait_payload),
            records=records,
            child_run_ids=child_run_ids,
            sources=sources,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def skipped(
        cls,
        *,
        records: tuple[StepExecutionRecord, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> StepResult:
        return cls(
            status=StepStatus.SKIPPED,
            output=None,
            records=records,
            metadata=dict(metadata or {}),
        )


@dataclass
class WorkflowContext:
    """沿流程、分支、并行与子流程传递的共享运行上下文。"""

    workflow_id: str
    run_id: str
    session_id: str
    user_id: str
    inputs: dict[str, Any]
    outputs: dict[str, Any]
    token: CancellationToken
    tool_ctx: ToolContext | None = None
    trace_id: str | None = None
    path_prefix: str = ""
    resume_state: dict[str, Any] | None = None

    def check_cancelled(self) -> None:
        self.token.check()

    def step_path(self, step_name: str) -> str:
        return _join_path(
            self.path_prefix,
            step_name,
        )

    def child(
        self,
        *,
        workflow_id: str | None = None,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        token: CancellationToken | None = None,
        path_prefix: str | None = None,
        resume_state: dict[str, Any] | None = None,
    ) -> WorkflowContext:
        return WorkflowContext(
            workflow_id=workflow_id if workflow_id is not None else self.workflow_id,
            run_id=self.run_id,
            session_id=self.session_id,
            user_id=self.user_id,
            inputs=dict(self.inputs) if inputs is None else inputs,
            outputs=dict(self.outputs) if outputs is None else outputs,
            token=self.token if token is None else token,
            tool_ctx=self.tool_ctx,
            trace_id=self.trace_id,
            path_prefix=self.path_prefix if path_prefix is None else path_prefix,
            resume_state=resume_state,
        )


@runtime_checkable
class WorkflowStep(Protocol):
    """统一可组合步骤协议。"""

    name: str
    kind: str

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        """执行当前步骤并返回结构化 StepResult。"""


class FunctionStep:
    """确定性 Python 函数步骤（支持同步与异步回调）。"""

    kind: str = "function"

    def __init__(
        self,
        name: str,
        fn: Callable[[WorkflowContext], Any],
        *,
        timeout: float | None = None,
    ) -> None:
        self.name = _clean_non_empty(
            name,
            "FunctionStep.name",
        )
        if not callable(fn):
            raise WorkflowValidationError(f"FunctionStep '{self.name}' 的 fn 必须可调用")
        self.fn = fn
        self.timeout = _clean_timeout(timeout)

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        with span(
            "workflow_step",
            self.name,
            step_name=self.name,
            step_kind=self.kind,
            path=path,
        ) as sp:
            try:
                raw = self.fn(ctx)
                if inspect.isawaitable(raw):
                    value = await _await_with_token(
                        raw,
                        ctx.token,
                        timeout=self.timeout,
                    )
                else:
                    value = raw
                ctx.check_cancelled()
            except (RunCancelledError, RunDeadlineExceededError):
                sp.update(status=StepStatus.CANCELLED.value)
                raise
            except TimeoutError as exc:
                duration_ms = (time.perf_counter() - started) * 1000
                err = StepError(
                    code="step_timeout",
                    message=str(exc) or f"步骤 '{self.name}' 执行超时",
                    step_name=self.name,
                    step_kind=self.kind,
                    retryable=True,
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=err,
                )
                sp.update(
                    status=StepStatus.FAILED.value,
                    error=err.code,
                )
                return StepResult.failed(
                    err,
                    records=(rec,),
                )
            except Exception as exc:
                duration_ms = (time.perf_counter() - started) * 1000
                err = StepError(
                    code="step_exception",
                    message=f"{type(exc).__name__}: {exc}",
                    step_name=self.name,
                    step_kind=self.kind,
                    retryable=False,
                    details={"exception_type": type(exc).__name__},
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=err,
                )
                sp.update(
                    status=StepStatus.FAILED.value,
                    error=err.code,
                )
                return StepResult.failed(
                    err,
                    records=(rec,),
                )
            duration_ms = (time.perf_counter() - started) * 1000
            if isinstance(value, StepResult):
                records = value.records
                if not records:
                    records = (
                        StepExecutionRecord(
                            step_name=self.name,
                            step_kind=self.kind,
                            path=path,
                            status=value.status,
                            run_id=ctx.run_id,
                            duration_ms=duration_ms,
                            error=value.error,
                            metadata=dict(value.metadata),
                        ),
                    )
                sp.update(status=value.status.value)
                return StepResult(
                    status=value.status,
                    output=value.output,
                    error=value.error,
                    wait_payload=value.wait_payload,
                    records=records,
                    child_run_ids=value.child_run_ids,
                    sources=value.sources,
                    metadata=value.metadata,
                )
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                duration_ms=duration_ms,
            )
            sp.update(status=StepStatus.SUCCEEDED.value)
            return StepResult.succeeded(
                value,
                records=(rec,),
            )


class ToolStep:
    """确定性工具步骤：复用 ToolExecutor（参数/输出校验、授权、脱敏、重试与回执）。"""

    kind: str = "tool"

    def __init__(
        self,
        name: str,
        executor: ToolExecutor,
        tool_name: str,
        *,
        args_builder: Callable[[WorkflowContext], dict[str, Any] | str]
        | dict[str, Any]
        | None = None,
        fail_on_error: bool = True,
        call_id_prefix: str = "wf_call",
    ) -> None:
        self.name = _clean_non_empty(
            name,
            "ToolStep.name",
        )
        self.executor = executor
        self.tool_name = _clean_non_empty(
            tool_name,
            "ToolStep.tool_name",
        )
        self.args_builder = args_builder
        self.fail_on_error = fail_on_error
        self.call_id_prefix = _clean_non_empty(
            call_id_prefix,
            "call_id_prefix",
        )

    def _build_tool_context(self, ctx: WorkflowContext) -> ToolContext:
        base = ctx.tool_ctx
        if base is None:
            return ToolContext(
                session_id=ctx.session_id,
                user_id=ctx.user_id,
                run_id=ctx.run_id,
                invocation_source="direct",
            )
        return ToolContext(
            session_id=ctx.session_id,
            user_id=base.user_id if base.user_id != "default" else ctx.user_id,
            workspace_dir=base.workspace_dir,
            long_term=base.long_term,
            extras=dict(base.extras),
            run_id=ctx.run_id,
            tenant_id=base.tenant_id,
            roles=base.roles,
            permissions=base.permissions,
            invocation_source=base.invocation_source,
        )

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        with span(
            "workflow_step",
            self.name,
            step_name=self.name,
            step_kind=self.kind,
            path=path,
            tool_name=self.tool_name,
        ) as sp:
            try:
                if self.args_builder is None:
                    raw_args: dict[str, Any] | str = {}
                elif callable(self.args_builder):
                    raw_args = self.args_builder(ctx)
                else:
                    raw_args = dict(self.args_builder)
                args_json = (
                    raw_args
                    if isinstance(raw_args, str)
                    else json.dumps(
                        raw_args,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )
            except Exception as exc:
                duration_ms = (time.perf_counter() - started) * 1000
                err = StepError(
                    code="tool_args_build_error",
                    message=f"构造工具 '{self.tool_name}' 入参失败: {exc}",
                    step_name=self.name,
                    step_kind=self.kind,
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=err,
                )
                sp.update(
                    status=StepStatus.FAILED.value,
                    error=err.code,
                )
                return StepResult.failed(
                    err,
                    records=(rec,),
                )

            call = ToolCallItem(
                id=f"{self.call_id_prefix}_{self.name}_{uuid.uuid4().hex[:8]}",
                name=self.tool_name,
                arguments=args_json,
            )
            tctx = self._build_tool_context(ctx)
            try:
                result = await self.executor.execute_one(
                    call,
                    tctx,
                    token=ctx.token,
                )
            except (RunCancelledError, RunDeadlineExceededError):
                sp.update(status=StepStatus.CANCELLED.value)
                raise

            ctx.check_cancelled()
            duration_ms = (time.perf_counter() - started) * 1000
            status_val = (
                result.status.value
                if result.status is not None
                else (
                    ToolResultStatus.SUCCEEDED.value
                    if result.ok
                    else ToolResultStatus.FAILED.value
                )
            )
            output = {
                "tool_name": self.tool_name,
                "tool_call_id": call.id,
                "ok": result.ok,
                "status": status_val,
                "content": result.content,
                "data": result.data,
                "error_type": result.error_type,
                "needs_verification": result.needs_verification,
                "action_key": result.action_key,
                "replayed": result.replayed,
            }
            if not result.ok and self.fail_on_error:
                err_code = (
                    result.error.code
                    if result.error is not None
                    else result.error_type or "tool_failed"
                )
                err_msg = (
                    result.error.message
                    if result.error is not None
                    else result.content
                )
                err = StepError(
                    code=err_code,
                    message=err_msg,
                    step_name=self.name,
                    step_kind=self.kind,
                    retryable=bool(result.error and result.error.retryable),
                    details={
                        "tool_name": self.tool_name,
                        "status": status_val,
                        "needs_verification": result.needs_verification,
                        "action_key": result.action_key,
                    },
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=err,
                    metadata={"tool_name": self.tool_name},
                )
                sp.update(
                    status=StepStatus.FAILED.value,
                    error=err.code,
                )
                return StepResult.failed(
                    err,
                    output=output,
                    records=(rec,),
                )
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                duration_ms=duration_ms,
                metadata={
                    "tool_name": self.tool_name,
                    "tool_ok": result.ok,
                    "tool_status": status_val,
                },
            )
            sp.update(status=StepStatus.SUCCEEDED.value)
            return StepResult.succeeded(
                output,
                records=(rec,),
            )


class BranchStep:
    """条件分支步骤：按 selector(ctx) 路由至对应子步骤。"""

    kind: str = "branch"

    def __init__(
        self,
        name: str,
        selector: Callable[[WorkflowContext], str],
        branches: dict[str, WorkflowStep],
        *,
        default: WorkflowStep | None = None,
    ) -> None:
        self.name = _clean_non_empty(
            name,
            "BranchStep.name",
        )
        if not callable(selector):
            raise WorkflowValidationError(f"BranchStep '{self.name}' 的 selector 必须可调用")
        if not isinstance(branches, dict) or not branches:
            raise WorkflowValidationError(f"BranchStep '{self.name}' 的 branches 必须是非空字典")
        self.selector = selector
        self.branches = dict(branches)
        self.default = default

    @classmethod
    def if_else(
        cls,
        name: str,
        predicate: Callable[[WorkflowContext], bool],
        then_step: WorkflowStep,
        else_step: WorkflowStep | None = None,
    ) -> BranchStep:
        """二路条件分支便捷构造。"""
        branches: dict[str, WorkflowStep] = {"true": then_step}
        if else_step is not None:
            branches["false"] = else_step
        return cls(
            name=name,
            selector=lambda ctx: "true" if predicate(ctx) else "false",
            branches=branches,
            default=None,
        )

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        with span(
            "workflow_step",
            self.name,
            step_name=self.name,
            step_kind=self.kind,
            path=path,
        ) as sp:
            try:
                locked_branch = (
                    ctx.resume_state.get("branch_key")
                    if isinstance(ctx.resume_state, dict)
                    and ctx.resume_state.get("branch_path") == path
                    else None
                )
                chosen_key = (
                    str(locked_branch)
                    if locked_branch is not None
                    else str(self.selector(ctx))
                )
            except Exception as exc:
                duration_ms = (time.perf_counter() - started) * 1000
                err = StepError(
                    code="branch_selector_error",
                    message=f"分支选择器异常: {type(exc).__name__}: {exc}",
                    step_name=self.name,
                    step_kind=self.kind,
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=err,
                )
                sp.update(
                    status=StepStatus.FAILED.value,
                    error=err.code,
                )
                return StepResult.failed(
                    err,
                    records=(rec,),
                )

            target = self.branches.get(chosen_key, self.default)
            if target is None:
                duration_ms = (time.perf_counter() - started) * 1000
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.SKIPPED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    metadata={"branch": chosen_key},
                )
                sp.update(
                    status=StepStatus.SKIPPED.value,
                    branch=chosen_key,
                )
                return StepResult.skipped(
                    records=(rec,),
                    metadata={"branch": chosen_key},
                )

            child_ctx = ctx.child(
                outputs=ctx.outputs,
                path_prefix=path,
                resume_state=ctx.resume_state,
            )
            child_res = await target.execute(child_ctx)
            duration_ms = (time.perf_counter() - started) * 1000
            branch_rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=child_res.status,
                run_id=ctx.run_id,
                duration_ms=duration_ms,
                error=child_res.error,
                metadata={
                    "branch": chosen_key,
                    "target_step": target.name,
                },
            )
            all_records = (*child_res.records, branch_rec)
            sp.update(
                status=child_res.status.value,
                branch=chosen_key,
                target_step=target.name,
            )
            if child_res.status is StepStatus.WAITING:
                assert child_res.wait_payload is not None
                wrapped_wait = dict(child_res.wait_payload)
                wrapped_wait.setdefault("branch_key", chosen_key)
                wrapped_wait.setdefault("branch_path", path)
                return StepResult.waiting(
                    wrapped_wait,
                    output={
                        "branch": chosen_key,
                        "output": child_res.output,
                    },
                    records=all_records,
                    child_run_ids=child_res.child_run_ids,
                    sources=child_res.sources,
                    metadata={"branch": chosen_key},
                )
            if child_res.status is StepStatus.FAILED:
                assert child_res.error is not None
                return StepResult.failed(
                    child_res.error,
                    output={
                        "branch": chosen_key,
                        "output": child_res.output,
                    },
                    records=all_records,
                    child_run_ids=child_res.child_run_ids,
                    sources=child_res.sources,
                    metadata={"branch": chosen_key},
                )
            return StepResult.succeeded(
                {
                    "branch": chosen_key,
                    "output": child_res.output,
                },
                records=all_records,
                child_run_ids=child_res.child_run_ids,
                sources=child_res.sources,
                metadata={"branch": chosen_key},
            )


class ParallelStep:
    """并行扇出与汇合步骤：联动取消令牌，fail_fast 时立即取消兄弟任务。"""

    kind: str = "parallel"

    def __init__(
        self,
        name: str,
        steps: Iterable[WorkflowStep],
        *,
        fail_fast: bool = True,
        max_concurrency: int | None = None,
        reducer: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.name = _clean_non_empty(
            name,
            "ParallelStep.name",
        )
        step_tuple = tuple(steps)
        if not step_tuple:
            raise WorkflowValidationError(f"ParallelStep '{self.name}' 至少需要 1 个子步骤")
        names = [s.name for s in step_tuple]
        if len(set(names)) != len(names):
            raise WorkflowValidationError(f"ParallelStep '{self.name}' 存在重复子步骤名: {names}")
        if max_concurrency is not None and (
            isinstance(max_concurrency, bool)
            or not isinstance(max_concurrency, int)
            or max_concurrency < 1
        ):
            raise WorkflowValidationError("max_concurrency 必须是 >= 1 的整数或 None")
        self.steps = step_tuple
        self.fail_fast = fail_fast
        self.max_concurrency = max_concurrency
        self.reducer = reducer

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        branch_token = CancellationToken(
            ctx.run_id,
            deadline_at=ctx.token.deadline_at,
        )

        async def _forward_parent_cancel() -> None:
            reason = await ctx.token.wait_cancelled()
            branch_token.request_cancel(reason)

        parent_watcher = asyncio.create_task(_forward_parent_cancel())
        sem = (
            asyncio.Semaphore(self.max_concurrency)
            if self.max_concurrency is not None
            else None
        )
        outputs_snapshot = dict(ctx.outputs)

        async def _run_branch(step: WorkflowStep) -> StepResult:
            bctx = ctx.child(
                outputs=dict(outputs_snapshot),
                token=branch_token,
                path_prefix=path,
                resume_state=None,
            )
            if sem is None:
                return await step.execute(bctx)
            async with sem:
                return await step.execute(bctx)

        with span(
            "workflow_step",
            self.name,
            step_name=self.name,
            step_kind=self.kind,
            path=path,
            branches=len(self.steps),
            fail_fast=self.fail_fast,
        ) as sp:
            tasks: dict[asyncio.Task[StepResult], WorkflowStep] = {
                asyncio.create_task(_run_branch(step)): step
                for step in self.steps
            }
            results_by_name: dict[str, StepResult] = {}
            first_error: StepError | None = None
            pending = set(tasks.keys())

            try:
                while pending:
                    done, pending = await asyncio.wait(
                        pending,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    should_abort = False
                    for task in done:
                        step = tasks[task]
                        if task.cancelled():
                            continue
                        exc = task.exception()
                        if exc is not None:
                            if isinstance(exc, (RunCancelledError, RunDeadlineExceededError)):
                                if ctx.token.is_cancelled or ctx.token.is_expired():
                                    should_abort = True
                                    continue
                                err = StepError(
                                    code="branch_cancelled",
                                    message=str(exc),
                                    step_name=step.name,
                                    step_kind=step.kind,
                                )
                            else:
                                err = StepError(
                                    code="branch_exception",
                                    message=f"{type(exc).__name__}: {exc}",
                                    step_name=step.name,
                                    step_kind=step.kind,
                                )
                            results_by_name[step.name] = StepResult.failed(
                                err,
                                records=(
                                    StepExecutionRecord(
                                        step_name=step.name,
                                        step_kind=step.kind,
                                        path=_join_path(path, step.name),
                                        status=StepStatus.FAILED,
                                        run_id=ctx.run_id,
                                        duration_ms=0.0,
                                        error=err,
                                    ),
                                ),
                            )
                            if first_error is None:
                                first_error = err
                            if self.fail_fast:
                                branch_token.request_cancel(
                                    f"parallel_sibling_failed:{step.name}"
                                )
                                should_abort = True
                            continue

                        res = task.result()
                        if res.status is StepStatus.WAITING:
                            err = StepError(
                                code="parallel_wait_unsupported",
                                message=f"并行分支 '{step.name}' 不支持审批挂起，请将需审批的 ReActStep 置于顺序主路径",
                                step_name=step.name,
                                step_kind=step.kind,
                            )
                            res = StepResult.failed(
                                err,
                                output=res.output,
                                records=res.records,
                                child_run_ids=res.child_run_ids,
                                sources=res.sources,
                            )
                        results_by_name[step.name] = res
                        if res.status is StepStatus.FAILED:
                            if first_error is None:
                                first_error = res.error or StepError(
                                    code="branch_failed",
                                    message=f"并行分支 '{step.name}' 执行失败",
                                    step_name=step.name,
                                    step_kind=step.kind,
                                )
                            if self.fail_fast:
                                branch_token.request_cancel(
                                    f"parallel_sibling_failed:{step.name}"
                                )
                                should_abort = True

                    if should_abort and pending:
                        for rem in pending:
                            rem.cancel()
                        await asyncio.gather(
                            *pending,
                            return_exceptions=True,
                        )
                        pending.clear()
            finally:
                for rem in pending:
                    rem.cancel()
                if pending:
                    await asyncio.gather(
                        *pending,
                        return_exceptions=True,
                    )
                if not parent_watcher.done():
                    parent_watcher.cancel()
                await asyncio.gather(
                    parent_watcher,
                    return_exceptions=True,
                )

            if ctx.token.is_cancelled or ctx.token.is_expired():
                sp.update(status=StepStatus.CANCELLED.value)
                ctx.token.check()

            ordered_records: list[StepExecutionRecord] = []
            merged_child_ids: list[str] = []
            merged_sources: list[dict[str, Any]] = []
            branch_outputs: dict[str, Any] = {}
            for step in self.steps:
                res = results_by_name.get(step.name)
                if res is None:
                    ordered_records.append(
                        StepExecutionRecord(
                            step_name=step.name,
                            step_kind=step.kind,
                            path=_join_path(path, step.name),
                            status=StepStatus.CANCELLED,
                            run_id=ctx.run_id,
                            duration_ms=0.0,
                            metadata={"reason": branch_token.reason or "cancelled"},
                        )
                    )
                    continue
                ordered_records.extend(res.records)
                _merge_unique_ids(
                    merged_child_ids,
                    res.child_run_ids,
                )
                _merge_unique_sources(
                    merged_sources,
                    res.sources,
                )
                if res.status is StepStatus.SUCCEEDED:
                    branch_outputs[step.name] = res.output

            duration_ms = (time.perf_counter() - started) * 1000
            if first_error is not None:
                par_rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=first_error,
                )
                ordered_records.append(par_rec)
                sp.update(
                    status=StepStatus.FAILED.value,
                    error=first_error.code,
                )
                return StepResult.failed(
                    first_error,
                    output=branch_outputs,
                    records=tuple(ordered_records),
                    child_run_ids=tuple(merged_child_ids),
                    sources=tuple(merged_sources),
                    metadata={"branch_outputs": branch_outputs},
                )

            final_output: Any = branch_outputs
            if self.reducer is not None:
                try:
                    final_output = self.reducer(branch_outputs)
                except Exception as exc:
                    err = StepError(
                        code="parallel_reducer_error",
                        message=f"并行归约函数异常: {type(exc).__name__}: {exc}",
                        step_name=self.name,
                        step_kind=self.kind,
                    )
                    ordered_records.append(
                        StepExecutionRecord(
                            step_name=self.name,
                            step_kind=self.kind,
                            path=path,
                            status=StepStatus.FAILED,
                            run_id=ctx.run_id,
                            duration_ms=duration_ms,
                            error=err,
                        )
                    )
                    sp.update(
                        status=StepStatus.FAILED.value,
                        error=err.code,
                    )
                    return StepResult.failed(
                        err,
                        records=tuple(ordered_records),
                        child_run_ids=tuple(merged_child_ids),
                        sources=tuple(merged_sources),
                    )

            ordered_records.append(
                StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.SUCCEEDED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                )
            )
            sp.update(status=StepStatus.SUCCEEDED.value)
            return StepResult.succeeded(
                final_output,
                records=tuple(ordered_records),
                child_run_ids=tuple(merged_child_ids),
                sources=tuple(merged_sources),
            )


class ReActStep:
    """将既有 Agent 包装为可组合步骤：共享取消/截止语义、关联 child_run_id、支持审批挂起与恢复。"""

    kind: str = "react"

    def __init__(
        self,
        name: str,
        agent: Agent,
        prompt_builder: str | Callable[[WorkflowContext], str],
        *,
        session_id_suffix: str | None = None,
        share_session: bool = False,
        budget: RunBudget | None = None,
    ) -> None:
        self.name = _clean_non_empty(
            name,
            "ReActStep.name",
        )
        self.agent = agent
        if not isinstance(prompt_builder, str) and not callable(prompt_builder):
            raise WorkflowValidationError(
                f"ReActStep '{self.name}' 的 prompt_builder 必须是字符串或可调用对象"
            )
        self.prompt_builder = prompt_builder
        self.session_id_suffix = session_id_suffix
        self.share_session = share_session
        self.budget = budget

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()

        resuming = (
            isinstance(ctx.resume_state, dict)
            and ctx.resume_state.get("step_path") == path
            and bool(ctx.resume_state.get("child_run_id"))
        )
        child_session_id = (
            ctx.session_id
            if self.share_session
            else _child_session_id(
                ctx.session_id,
                self.session_id_suffix or path,
            )
        )
        child_run_id_box: list[str] = []

        if resuming:
            assert ctx.resume_state is not None
            preset_cid = str(ctx.resume_state["child_run_id"])
            child_run_id_box.append(preset_cid)
            stream = self.agent.resume_run(
                preset_cid,
                decisions=dict(ctx.resume_state["decisions"]),
                user_id=ctx.user_id,
                tool_ctx=ctx.tool_ctx,
                budget=self.budget,
            )
        else:
            prompt = (
                self.prompt_builder(ctx)
                if callable(self.prompt_builder)
                else self.prompt_builder
            )
            stream = self.agent.chat_stream(
                child_session_id,
                prompt,
                user_id=ctx.user_id,
                deadline_at=ctx.token.deadline_at,
                tool_ctx=ctx.tool_ctx,
                budget=self.budget,
            )

        status = "error"
        content_parts: list[str] = []
        final_content = ""
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        pending_tools: list[dict[str, Any]] = []
        child_wait_id: str | None = None
        steps_count = 0
        truncated = False
        usage: dict[str, Any] = {}
        error_info: dict[str, Any] | None = None

        async def _propagate_cancel() -> None:
            if not child_run_id_box:
                return
            cid = child_run_id_box[0]
            try:
                await self.agent.cancel_run(
                    cid,
                    reason=ctx.token.reason or "parent_cancelled",
                )
            except Exception:
                logger.debug(
                    "联动取消子运行 %s 时忽略异常",
                    cid,
                    exc_info=True,
                )

            async def _drain() -> None:
                while True:
                    ev = await _next_event_or_sentinel(stream)
                    if ev is _SENTINEL:
                        break

            try:
                await asyncio.wait_for(
                    _drain(),
                    timeout=0.5,
                )
            except (TimeoutError, Exception):
                pass

        with span(
            "workflow_step",
            self.name,
            step_name=self.name,
            step_kind=self.kind,
            path=path,
            resuming=resuming,
        ) as sp:
            try:
                while True:
                    ev = await _await_with_token(
                        _next_event_or_sentinel(stream),
                        ctx.token,
                    )
                    if ev is _SENTINEL:
                        break
                    data = ev.data
                    if ev.type == RUN_START:
                        cid = data.get("run_id")
                        if cid and not child_run_id_box:
                            child_run_id_box.append(str(cid))
                    elif ev.type == CONTENT_DELTA:
                        content_parts.append(str(data.get("delta", "")))
                    elif ev.type == TOOL_CALL_START:
                        tool_calls.append(
                            {
                                "tool_call_id": data.get("tool_call_id"),
                                "name": data.get("name"),
                                "arguments": data.get("arguments"),
                                "status": data.get("status"),
                            }
                        )
                    elif ev.type == TOOL_CALL_RESULT:
                        tool_results.append(dict(data))
                    elif ev.type == APPROVAL_REQUIRED:
                        status = "waiting_approval"
                        pending_tools = [dict(t) for t in data.get("pending_tools", [])]
                        child_wait_id = data.get("wait_id")
                        if data.get("run_id") and not child_run_id_box:
                            child_run_id_box.append(str(data["run_id"]))
                    elif ev.type == DONE:
                        status = "done"
                        final_content = str(data.get("content", ""))
                        steps_count = int(data.get("steps", 0))
                        truncated = bool(data.get("truncated", False))
                        usage = dict(data.get("usage") or {})
                        if data.get("run_id") and not child_run_id_box:
                            child_run_id_box.append(str(data["run_id"]))
                    elif ev.type == "error":
                        status = "error"
                        error_info = {
                            "code": str(data.get("code") or "react_error"),
                            "message": str(data.get("message") or "Agent 执行失败"),
                        }
                        if data.get("run_id") and not child_run_id_box:
                            child_run_id_box.append(str(data["run_id"]))
            except (RunCancelledError, RunDeadlineExceededError):
                await _propagate_cancel()
                sp.update(
                    status=StepStatus.CANCELLED.value,
                    child_run_id=child_run_id_box[0] if child_run_id_box else None,
                )
                raise
            finally:
                try:
                    await stream.aclose()
                except Exception:
                    pass

            if ctx.token.is_cancelled or ctx.token.is_expired():
                sp.update(status=StepStatus.CANCELLED.value)
                ctx.token.check()

            child_run_id = child_run_id_box[0] if child_run_id_box else None
            child_ids = (child_run_id,) if child_run_id else ()
            sources = (
                tuple(self.agent.get_run_sources(child_run_id))
                if child_run_id is not None
                else ()
            )
            duration_ms = (time.perf_counter() - started) * 1000
            if status != "done":
                final_content = "".join(content_parts)

            payload = {
                "run_id": child_run_id,
                "session_id": child_session_id,
                "agent_id": self.agent.agent_id,
                "agent_version": self.agent.agent_version,
                "content": final_content,
                "steps": steps_count,
                "truncated": truncated,
                "tool_calls": tool_calls,
                "tool_results": tool_results,
                "sources": list(sources),
                "usage": usage,
            }

            if status == "waiting_approval":
                tool_call_ids = [
                    str(item["tool_call_id"])
                    for item in pending_tools
                    if item.get("tool_call_id")
                ]
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.WAITING,
                    run_id=ctx.run_id,
                    child_run_id=child_run_id,
                    duration_ms=duration_ms,
                    metadata={
                        "child_wait_id": child_wait_id,
                        "tool_call_ids": tool_call_ids,
                    },
                )
                sp.update(
                    status=StepStatus.WAITING.value,
                    child_run_id=child_run_id,
                )
                return StepResult.waiting(
                    {
                        "step_name": self.name,
                        "step_path": path,
                        "child_run_id": child_run_id,
                        "child_wait_id": child_wait_id,
                        "child_session_id": child_session_id,
                        "tool_call_ids": tool_call_ids,
                        "pending_tools": pending_tools,
                    },
                    output=payload,
                    records=(rec,),
                    child_run_ids=child_ids,
                    sources=sources,
                )

            if status != "done":
                info = error_info or {
                    "code": "react_error",
                    "message": "Agent 未返回完成事件",
                }
                err = StepError(
                    code=info["code"],
                    message=info["message"],
                    step_name=self.name,
                    step_kind=self.kind,
                    details={"child_run_id": child_run_id},
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    child_run_id=child_run_id,
                    duration_ms=duration_ms,
                    error=err,
                )
                sp.update(
                    status=StepStatus.FAILED.value,
                    child_run_id=child_run_id,
                    error=err.code,
                )
                return StepResult.failed(
                    err,
                    output=payload,
                    records=(rec,),
                    child_run_ids=child_ids,
                    sources=sources,
                )

            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                child_run_id=child_run_id,
                duration_ms=duration_ms,
                metadata={
                    "steps": steps_count,
                    "source_count": len(sources),
                },
            )
            sp.update(
                status=StepStatus.SUCCEEDED.value,
                child_run_id=child_run_id,
            )
            return StepResult.succeeded(
                payload,
                records=(rec,),
                child_run_ids=child_ids,
                sources=sources,
            )


@dataclass(frozen=True)
class Workflow:
    """不可变顺序编排定义（内部可自由嵌套 Branch / Parallel / SubWorkflow / ReAct）。"""

    workflow_id: str
    steps: tuple[WorkflowStep, ...]
    version: str = "1.0.0"
    description: str = ""
    output_step: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "workflow_id",
            _clean_non_empty(
                self.workflow_id,
                "workflow_id",
            ),
        )
        object.__setattr__(
            self,
            "version",
            _clean_non_empty(
                self.version,
                "version",
            ),
        )
        step_tuple = tuple(self.steps)
        if not step_tuple:
            raise WorkflowValidationError(f"Workflow '{self.workflow_id}' 至少需要 1 个步骤")
        names = [s.name for s in step_tuple]
        if len(set(names)) != len(names):
            raise WorkflowValidationError(
                f"Workflow '{self.workflow_id}' 存在重复顶层步骤名: {names}"
            )
        object.__setattr__(
            self,
            "steps",
            step_tuple,
        )
        if self.output_step is not None:
            cleaned_out = _clean_non_empty(
                self.output_step,
                "output_step",
            )
            if cleaned_out not in set(names):
                raise WorkflowValidationError(
                    f"output_step '{cleaned_out}' 不在顶层步骤 {names} 中"
                )
            object.__setattr__(
                self,
                "output_step",
                cleaned_out,
            )

    def resolve_output(self, outputs: dict[str, Any]) -> Any:
        if self.output_step is not None:
            return outputs.get(self.output_step)
        for step in reversed(self.steps):
            if step.name in outputs:
                return outputs[step.name]
        return None


class SubWorkflowStep:
    """子流程步骤：共享父 run_id 与取消令牌，独立子命名空间隔离 outputs。"""

    kind: str = "sub_workflow"

    def __init__(
        self,
        name: str,
        workflow: Workflow,
        *,
        input_mapper: Callable[[WorkflowContext], dict[str, Any]] | None = None,
        output_mapper: Callable[[dict[str, Any]], Any] | None = None,
    ) -> None:
        self.name = _clean_non_empty(
            name,
            "SubWorkflowStep.name",
        )
        if not isinstance(workflow, Workflow):
            raise WorkflowValidationError("SubWorkflowStep.workflow 必须是 Workflow 实例")
        self.workflow = workflow
        self.input_mapper = input_mapper
        self.output_mapper = output_mapper

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        sub_inputs = (
            dict(self.input_mapper(ctx))
            if self.input_mapper is not None
            else dict(ctx.inputs)
        )
        prior_completed: list[str] = []
        sub_outputs: dict[str, Any] = {}
        waiting_sub_step: str | None = None
        if (
            isinstance(ctx.resume_state, dict)
            and ctx.resume_state.get("sub_workflow_path") == path
        ):
            prior_completed = list(ctx.resume_state.get("sub_completed_steps") or [])
            sub_outputs = dict(ctx.resume_state.get("sub_outputs") or {})
            raw_ws = ctx.resume_state.get("waiting_sub_step")
            waiting_sub_step = str(raw_ws) if isinstance(raw_ws, str) else None
        completed_sub_set = set(prior_completed)
        sub_ctx = ctx.child(
            workflow_id=self.workflow.workflow_id,
            inputs=sub_inputs,
            outputs=sub_outputs,
            path_prefix=path,
            resume_state=ctx.resume_state,
        )
        all_records: list[StepExecutionRecord] = []
        child_ids: list[str] = []
        sources: list[dict[str, Any]] = []

        with span(
            "workflow_step",
            self.name,
            step_name=self.name,
            step_kind=self.kind,
            path=path,
            sub_workflow_id=self.workflow.workflow_id,
        ) as sp:
            for step in self.workflow.steps:
                sub_ctx.check_cancelled()
                if step.name in completed_sub_set:
                    continue
                sub_ctx.resume_state = (
                    ctx.resume_state
                    if (waiting_sub_step is None or step.name == waiting_sub_step)
                    else None
                )
                res = await step.execute(sub_ctx)
                all_records.extend(res.records)
                _merge_unique_ids(
                    child_ids,
                    res.child_run_ids,
                )
                _merge_unique_sources(
                    sources,
                    res.sources,
                )
                if res.status is StepStatus.WAITING:
                    assert res.wait_payload is not None
                    duration_ms = (time.perf_counter() - started) * 1000
                    all_records.append(
                        StepExecutionRecord(
                            step_name=self.name,
                            step_kind=self.kind,
                            path=path,
                            status=StepStatus.WAITING,
                            run_id=ctx.run_id,
                            duration_ms=duration_ms,
                            metadata={"sub_workflow_id": self.workflow.workflow_id},
                        )
                    )
                    sp.update(status=StepStatus.WAITING.value)
                    wrapped_wait = dict(res.wait_payload)
                    wrapped_wait["sub_workflow_path"] = path
                    wrapped_wait["sub_completed_steps"] = list(prior_completed)
                    wrapped_wait["sub_outputs"] = _to_json_safe(sub_outputs)
                    wrapped_wait["waiting_sub_step"] = step.name
                    return StepResult.waiting(
                        wrapped_wait,
                        output=dict(sub_outputs),
                        records=tuple(all_records),
                        child_run_ids=tuple(child_ids),
                        sources=tuple(sources),
                    )
                if res.status is StepStatus.FAILED:
                    assert res.error is not None
                    duration_ms = (time.perf_counter() - started) * 1000
                    all_records.append(
                        StepExecutionRecord(
                            step_name=self.name,
                            step_kind=self.kind,
                            path=path,
                            status=StepStatus.FAILED,
                            run_id=ctx.run_id,
                            duration_ms=duration_ms,
                            error=res.error,
                            metadata={"sub_workflow_id": self.workflow.workflow_id},
                        )
                    )
                    sp.update(
                        status=StepStatus.FAILED.value,
                        error=res.error.code,
                    )
                    return StepResult.failed(
                        res.error,
                        output=dict(sub_outputs),
                        records=tuple(all_records),
                        child_run_ids=tuple(child_ids),
                        sources=tuple(sources),
                    )
                if res.status is StepStatus.SUCCEEDED:
                    sub_outputs[step.name] = res.output
                prior_completed.append(step.name)
                completed_sub_set.add(step.name)
                waiting_sub_step = None

            mapped = (
                self.output_mapper(sub_outputs)
                if self.output_mapper is not None
                else dict(sub_outputs)
            )
            duration_ms = (time.perf_counter() - started) * 1000
            all_records.append(
                StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.SUCCEEDED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    metadata={"sub_workflow_id": self.workflow.workflow_id},
                )
            )
            sp.update(status=StepStatus.SUCCEEDED.value)
            return StepResult.succeeded(
                mapped,
                records=tuple(all_records),
                child_run_ids=tuple(child_ids),
                sources=tuple(sources),
            )


@dataclass(frozen=True)
class WorkflowResult:
    """一次 Workflow 运行或恢复的完整汇总结果。"""

    workflow_id: str
    workflow_version: str
    run_id: str
    session_id: str
    phase: RunPhase
    outcome: TaskOutcome | None
    output: Any
    outputs: dict[str, Any]
    step_records: tuple[StepExecutionRecord, ...]
    child_run_ids: tuple[str, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    wait_id: str | None = None
    pending_tools: tuple[dict[str, Any], ...] = ()
    error: TaskError | None = None
    trace_id: str | None = None
    duration_ms: float = 0.0
    task_result: TaskResult | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "phase": self.phase.value,
            "outcome": self.outcome.value if self.outcome is not None else None,
            "output": _to_json_safe(self.output),
            "outputs": _to_json_safe(self.outputs),
            "step_records": [r.to_record() for r in self.step_records],
            "child_run_ids": list(self.child_run_ids),
            "sources": _to_json_safe(list(self.sources)),
            "wait_id": self.wait_id,
            "pending_tools": _to_json_safe(list(self.pending_tools)),
            "error": self.error.model_dump() if self.error is not None else None,
            "trace_id": self.trace_id,
            "duration_ms": round(self.duration_ms, 2),
        }


class WorkflowRunner:
    """Workflow 执行与恢复引擎：复用 RunLifecycle / RunWaitManager / RunController / Tracer / HookManager。"""

    def __init__(
        self,
        *,
        run_store: RunStore | None = None,
        tracer: Tracer | None = None,
        hooks: HookManager | Iterable[ExtensionHook | BaseExtension] | None = None,
    ) -> None:
        self.run_store: RunStore = run_store or InMemoryRunStore()
        self.run_lifecycle = RunLifecycle(self.run_store)
        self.run_wait = RunWaitManager(self.run_lifecycle)
        self.run_controller = RunController(
            self.run_lifecycle,
            wait_manager=self.run_wait,
        )
        self.tracer = tracer or Tracer()
        self.hooks: HookManager = coerce_hook_manager(hooks)

    async def get_run(self, run_id: str) -> RunRecord | None:
        return await self.run_store.load(run_id)

    async def cancel(
        self,
        run_id: str,
        *,
        reason: str = "cancelled",
    ) -> RunRecord:
        record, _ = await self.run_controller.request_cancel(
            run_id,
            reason=reason,
        )
        return record

    async def _emit_hook(
        self,
        stage: HookStage,
        *,
        workflow: Workflow,
        run_id: str,
        session_id: str,
        user_id: str,
        payload: dict[str, Any],
        suppress_errors: bool = False,
    ) -> HookEmitResult:
        if not self.hooks.has_hooks(stage):
            return HookEmitResult(
                stage=stage,
                payload=dict(payload),
                metadata={},
            )
        tr = current_trace()
        try:
            res = await self.hooks.emit(
                stage,
                payload=payload,
                run_id=run_id,
                session_id=session_id,
                user_id=user_id,
                trace_id=tr.trace_id if tr is not None else None,
                agent_id=f"workflow:{workflow.workflow_id}",
                agent_version=workflow.version,
                suppress_errors=suppress_errors,
            )
        except HookError as exc:
            if tr is not None:
                if exc.errors:
                    tr.attributes.setdefault("hook_errors", []).extend(
                        e.to_record() for e in exc.errors
                    )
                if exc.invocations:
                    tr.attributes.setdefault("hook_invocations", []).extend(
                        i.to_record() for i in exc.invocations
                    )
            raise
        if tr is not None:
            if res.errors:
                tr.attributes.setdefault("hook_errors", []).extend(
                    e.to_record() for e in res.errors
                )
            if res.invocations:
                tr.attributes.setdefault("hook_invocations", []).extend(
                    i.to_record() for i in res.invocations
                )
        return res

    async def _execute_sequence(
        self,
        workflow: Workflow,
        *,
        run_id: str,
        session_id: str,
        user_id: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        completed_steps: list[str],
        step_records: list[StepExecutionRecord],
        child_run_ids: list[str],
        sources: list[dict[str, Any]],
        token: CancellationToken,
        tool_ctx: ToolContext | None,
        trace: Trace,
        is_resume: bool,
        waiting_top_step: str | None = None,
        resume_state: dict[str, Any] | None = None,
    ) -> WorkflowResult:
        await self._emit_hook(
            HookStage.BEFORE_TASK,
            workflow=workflow,
            run_id=run_id,
            session_id=session_id,
            user_id=user_id,
            payload={
                "name": f"workflow.{workflow.workflow_id}",
                "input": _to_json_safe(inputs),
                "is_resume": is_resume,
            },
        )
        completed_set = set(completed_steps)
        ctx = WorkflowContext(
            workflow_id=workflow.workflow_id,
            run_id=run_id,
            session_id=session_id,
            user_id=user_id,
            inputs=dict(inputs),
            outputs=outputs,
            token=token,
            tool_ctx=tool_ctx,
            trace_id=trace.trace_id,
        )

        for step in workflow.steps:
            token.check()
            if step.name in completed_set:
                continue
            ctx.resume_state = (
                resume_state
                if (waiting_top_step is not None and step.name == waiting_top_step)
                else None
            )
            res = await step.execute(ctx)
            step_records.extend(res.records)
            _merge_unique_ids(
                child_run_ids,
                res.child_run_ids,
            )
            _merge_unique_sources(
                sources,
                res.sources,
            )

            if res.status is StepStatus.WAITING:
                assert res.wait_payload is not None
                raw_wait_kind = str(
                    res.wait_payload.get("wait_kind") or WaitKind.APPROVAL.value
                ).upper()
                is_external_signal = raw_wait_kind == WaitKind.EXTERNAL_SIGNAL.value
                is_user_input = raw_wait_kind == WaitKind.USER_INPUT.value
                pending_tools = [dict(t) for t in res.wait_payload.get("pending_tools") or []]
                checkpoint = {
                    "workflow_id": workflow.workflow_id,
                    "workflow_version": workflow.version,
                    "user_id": user_id,
                    "inputs": _to_json_safe(inputs),
                    "outputs": _to_json_safe(outputs),
                    "completed_steps": list(completed_steps),
                    "step_records": [r.to_record() for r in step_records],
                    "child_run_ids": list(child_run_ids),
                    "sources": _to_json_safe(sources),
                    "waiting_top_step": step.name,
                    "waiting_payload": _to_json_safe(res.wait_payload),
                }
                await self.run_controller.update_checkpoint(
                    run_id,
                    checkpoint,
                    token=token,
                )
                if is_external_signal:
                    signal_key = str(
                        res.wait_payload.get("signal_key") or f"signal:{step.name}"
                    )
                    wait_rec = WaitRecord.for_external_signal(
                        signal_key,
                        prompt=str(
                            res.wait_payload.get("prompt")
                            or f"步骤 '{step.name}' 等待外部异步信号"
                        ),
                        metadata={
                            "waiting_top_step": step.name,
                            "remote_agent_id": res.wait_payload.get("remote_agent_id"),
                            "remote_endpoint": res.wait_payload.get("remote_endpoint"),
                            "remote_task_id": res.wait_payload.get("remote_task_id"),
                            "child_run_id": res.wait_payload.get("child_run_id"),
                        },
                    )
                    wait_reason = f"step_waiting_signal:{step.name}"
                    trace_status = "waiting_external_signal"
                    hook_outcome = "waiting_external_signal"
                elif is_user_input:
                    req_fields = [
                        str(f).strip()
                        for f in (res.wait_payload.get("required_fields") or [])
                        if str(f).strip()
                    ]
                    wait_rec = WaitRecord.for_user_input(
                        prompt=str(
                            res.wait_payload.get("prompt")
                            or f"步骤 '{step.name}' 需要补充输入信息"
                        ),
                        required_fields=req_fields,
                    )
                    wait_rec.payload["waiting_top_step"] = step.name
                    if res.wait_payload.get("metadata"):
                        wait_rec.payload["metadata"] = _to_json_safe(
                            res.wait_payload["metadata"]
                        )
                    wait_reason = f"step_waiting_user_input:{step.name}"
                    trace_status = "waiting_user_input"
                    hook_outcome = "waiting_user_input"
                else:
                    tool_call_ids = list(res.wait_payload.get("tool_call_ids") or [])
                    if not tool_call_ids:
                        tool_call_ids = [f"approval_{step.name}"]
                    wait_rec = WaitRecord(
                        kind=WaitKind.APPROVAL,
                        prompt=str(
                            res.wait_payload.get("prompt")
                            or f"步骤 '{step.name}' 等待高危操作人工审批"
                        ),
                        payload={
                            "tool_call_ids": tool_call_ids,
                            "pending_tools": _to_json_safe(pending_tools),
                            "waiting_top_step": step.name,
                            "child_run_id": res.wait_payload.get("child_run_id"),
                            "child_wait_id": res.wait_payload.get("child_wait_id"),
                            "review_card": _to_json_safe(res.wait_payload.get("review_card")),
                        },
                    )
                    wait_reason = f"step_waiting_approval:{step.name}"
                    trace_status = "waiting_approval"
                    hook_outcome = "waiting_approval"
                await self.run_wait.suspend(
                    run_id,
                    wait_rec,
                    reason=wait_reason,
                    trace=trace,
                )
                trace.attributes["status"] = trace_status
                trace.attributes["child_run_ids"] = list(child_run_ids)
                if sources:
                    trace.attributes["context_sources"] = copy.deepcopy(sources)
                await self._emit_hook(
                    HookStage.AFTER_TASK,
                    workflow=workflow,
                    run_id=run_id,
                    session_id=session_id,
                    user_id=user_id,
                    payload={
                        "outcome": hook_outcome,
                        "wait_id": wait_rec.wait_id,
                        "pending_tools": pending_tools,
                        "waiting_step": step.name,
                    },
                )
                return WorkflowResult(
                    workflow_id=workflow.workflow_id,
                    workflow_version=workflow.version,
                    run_id=run_id,
                    session_id=session_id,
                    phase=RunPhase.WAITING,
                    outcome=None,
                    output=res.output,
                    outputs=dict(outputs),
                    step_records=tuple(step_records),
                    child_run_ids=tuple(child_run_ids),
                    sources=tuple(sources),
                    wait_id=wait_rec.wait_id,
                    pending_tools=tuple(pending_tools),
                    trace_id=trace.trace_id,
                    duration_ms=(time.time() - trace.start) * 1000,
                )

            if res.status is StepStatus.FAILED:
                assert res.error is not None
                raise WorkflowStepError(res.error)

            if res.status is StepStatus.SUCCEEDED:
                outputs[step.name] = res.output
            completed_steps.append(step.name)
            completed_set.add(step.name)
            ctx.resume_state = None
            waiting_top_step = None

        final_output = workflow.resolve_output(outputs)
        final_text = (
            final_output
            if isinstance(final_output, str)
            else (
                str(final_output["content"])
                if isinstance(final_output, dict) and isinstance(final_output.get("content"), str)
                else json.dumps(
                    _to_json_safe(final_output),
                    ensure_ascii=False,
                )
            )
        )
        after_res = await self._emit_hook(
            HookStage.AFTER_TASK,
            workflow=workflow,
            run_id=run_id,
            session_id=session_id,
            user_id=user_id,
            payload={
                "outcome": "completed",
                "content": final_text,
                "output": final_output,
                "steps": len(step_records),
                "child_run_ids": list(child_run_ids),
            },
        )
        final_text = str(after_res.payload["content"])
        if "output" in after_res.payload:
            final_output = after_res.payload["output"]

        task_result = TaskResult(
            run_id=run_id,
            outcome=TaskOutcome.SUCCEEDED,
            run_phase=RunPhase.COMPLETED,
            text=final_text,
            data=_to_json_safe(
                {
                    "workflow_id": workflow.workflow_id,
                    "workflow_version": workflow.version,
                    "output": final_output,
                    "completed_steps": completed_steps,
                    "child_run_ids": child_run_ids,
                    "step_count": len(step_records),
                }
            ),
        )
        await self.run_lifecycle.complete(
            run_id,
            task_result,
            trace=trace,
        )
        trace.output = final_text
        trace.attributes["child_run_ids"] = list(child_run_ids)
        trace.attributes["step_count"] = len(step_records)
        if sources:
            trace.attributes["context_sources"] = copy.deepcopy(sources)
        return WorkflowResult(
            workflow_id=workflow.workflow_id,
            workflow_version=workflow.version,
            run_id=run_id,
            session_id=session_id,
            phase=RunPhase.COMPLETED,
            outcome=TaskOutcome.SUCCEEDED,
            output=final_output,
            outputs=dict(outputs),
            step_records=tuple(step_records),
            child_run_ids=tuple(child_run_ids),
            sources=tuple(sources),
            trace_id=trace.trace_id,
            duration_ms=(time.time() - trace.start) * 1000,
            task_result=task_result,
        )

    async def _run_guarded(
        self,
        workflow: Workflow,
        *,
        run_id: str,
        session_id: str,
        user_id: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        completed_steps: list[str],
        step_records: list[StepExecutionRecord],
        child_run_ids: list[str],
        sources: list[dict[str, Any]],
        tool_ctx: ToolContext | None,
        trace: Trace,
        is_resume: bool,
        resume_input: ResumeInput | None = None,
        waiting_top_step: str | None = None,
        resume_state: dict[str, Any] | None = None,
    ) -> WorkflowResult:
        trace.attributes["workflow_id"] = workflow.workflow_id
        trace.attributes["workflow_version"] = workflow.version
        trace.attributes["run_id"] = run_id
        trace_tokens = activate_trace(trace)
        error_code: str | None = None
        error_msg: str | None = None
        try:
            if is_resume:
                assert resume_input is not None
                async with self.run_controller.resume_and_acquire(
                    run_id,
                    resume_input,
                    trace=trace,
                ) as (_, tok):
                    return await self._execute_sequence(
                        workflow,
                        run_id=run_id,
                        session_id=session_id,
                        user_id=user_id,
                        inputs=inputs,
                        outputs=outputs,
                        completed_steps=completed_steps,
                        step_records=step_records,
                        child_run_ids=child_run_ids,
                        sources=sources,
                        token=tok,
                        tool_ctx=tool_ctx,
                        trace=trace,
                        is_resume=True,
                        waiting_top_step=waiting_top_step,
                        resume_state=resume_state,
                    )
            async with self.run_controller.acquire(
                run_id,
                trace=trace,
            ) as tok:
                return await self._execute_sequence(
                    workflow,
                    run_id=run_id,
                    session_id=session_id,
                    user_id=user_id,
                    inputs=inputs,
                    outputs=outputs,
                    completed_steps=completed_steps,
                    step_records=step_records,
                    child_run_ids=child_run_ids,
                    sources=sources,
                    token=tok,
                    tool_ctx=tool_ctx,
                    trace=trace,
                    is_resume=False,
                )
        except RunCancelledError as exc:
            error_code = "run_cancelled"
            error_msg = str(exc)
            rec = await self.run_store.load(run_id)
            t_res = get_run_result(rec) if rec is not None else None
            t_err = (
                t_res.error
                if t_res is not None and t_res.error is not None
                else TaskError(
                    code="run_cancelled",
                    message=error_msg,
                    source="workflow",
                )
            )
            return WorkflowResult(
                workflow_id=workflow.workflow_id,
                workflow_version=workflow.version,
                run_id=run_id,
                session_id=session_id,
                phase=RunPhase.CANCELLED,
                outcome=TaskOutcome.FAILED,
                output=None,
                outputs=dict(outputs),
                step_records=tuple(step_records),
                child_run_ids=tuple(child_run_ids),
                sources=tuple(sources),
                error=t_err,
                trace_id=trace.trace_id,
                duration_ms=(time.time() - trace.start) * 1000,
                task_result=t_res,
            )
        except RunDeadlineExceededError as exc:
            error_code = "run_deadline_exceeded"
            error_msg = str(exc)
            rec = await self.run_store.load(run_id)
            t_res = get_run_result(rec) if rec is not None else None
            t_err = (
                t_res.error
                if t_res is not None and t_res.error is not None
                else TaskError(
                    code="run_deadline_exceeded",
                    message=error_msg,
                    source="workflow",
                )
            )
            return WorkflowResult(
                workflow_id=workflow.workflow_id,
                workflow_version=workflow.version,
                run_id=run_id,
                session_id=session_id,
                phase=RunPhase.FAILED,
                outcome=TaskOutcome.FAILED,
                output=None,
                outputs=dict(outputs),
                step_records=tuple(step_records),
                child_run_ids=tuple(child_run_ids),
                sources=tuple(sources),
                error=t_err,
                trace_id=trace.trace_id,
                duration_ms=(time.time() - trace.start) * 1000,
                task_result=t_res,
            )
        except WorkflowStepError as exc:
            se = exc.step_error
            error_code = se.code
            error_msg = se.message
            t_err = TaskError(
                code=se.code,
                message=se.message,
                source=f"workflow:{se.step_name}",
                retryable=se.retryable,
                details=_to_json_safe(
                    {
                        "step_name": se.step_name,
                        "step_kind": se.step_kind,
                        **se.details,
                    }
                ),
            )
            rec, _ = await self.run_lifecycle.fail(
                run_id,
                t_err,
                trace=trace,
                reason=se.code,
            )
            return WorkflowResult(
                workflow_id=workflow.workflow_id,
                workflow_version=workflow.version,
                run_id=run_id,
                session_id=session_id,
                phase=RunPhase.FAILED,
                outcome=TaskOutcome.FAILED,
                output=None,
                outputs=dict(outputs),
                step_records=tuple(step_records),
                child_run_ids=tuple(child_run_ids),
                sources=tuple(sources),
                error=t_err,
                trace_id=trace.trace_id,
                duration_ms=(time.time() - trace.start) * 1000,
                task_result=get_run_result(rec),
            )
        except (HookBlockedError, HookExecutionError) as exc:
            error_code = exc.code
            error_msg = str(exc)
            t_err = TaskError(
                code=exc.code,
                message=error_msg,
                source="hook",
                details=_to_json_safe(
                    {
                        "hook_name": exc.hook_name,
                        "stage": exc.stage,
                    }
                ),
            )
            rec, _ = await self.run_lifecycle.fail(
                run_id,
                t_err,
                trace=trace,
                reason=exc.code,
            )
            return WorkflowResult(
                workflow_id=workflow.workflow_id,
                workflow_version=workflow.version,
                run_id=run_id,
                session_id=session_id,
                phase=RunPhase.FAILED,
                outcome=TaskOutcome.FAILED,
                output=None,
                outputs=dict(outputs),
                step_records=tuple(step_records),
                child_run_ids=tuple(child_run_ids),
                sources=tuple(sources),
                error=t_err,
                trace_id=trace.trace_id,
                duration_ms=(time.time() - trace.start) * 1000,
                task_result=get_run_result(rec),
            )
        except (WaitMismatchError, RunAlreadyActiveError):
            raise
        except Exception as exc:
            error_code = "workflow_internal_error"
            error_msg = f"{type(exc).__name__}: {exc}"
            t_err = TaskError(
                code=error_code,
                message=error_msg,
                source="workflow",
            )
            cur = await self.run_store.load(run_id)
            if cur is not None and not cur.is_terminal:
                cur, _ = await self.run_lifecycle.fail(
                    run_id,
                    t_err,
                    trace=trace,
                    reason=error_code,
                )
            return WorkflowResult(
                workflow_id=workflow.workflow_id,
                workflow_version=workflow.version,
                run_id=run_id,
                session_id=session_id,
                phase=RunPhase.FAILED,
                outcome=TaskOutcome.FAILED,
                output=None,
                outputs=dict(outputs),
                step_records=tuple(step_records),
                child_run_ids=tuple(child_run_ids),
                sources=tuple(sources),
                error=t_err,
                trace_id=trace.trace_id,
                duration_ms=(time.time() - trace.start) * 1000,
                task_result=get_run_result(cur) if cur is not None else None,
            )
        finally:
            trace.attributes["child_run_ids"] = list(child_run_ids)
            if sources and "context_sources" not in trace.attributes:
                trace.attributes["context_sources"] = copy.deepcopy(sources)
            if error_msg is not None:
                await self._emit_hook(
                    HookStage.ON_ERROR,
                    workflow=workflow,
                    run_id=run_id,
                    session_id=session_id,
                    user_id=user_id,
                    payload={
                        "code": error_code or "error",
                        "message": error_msg,
                    },
                    suppress_errors=True,
                )
            self.tracer.finish_trace(
                trace,
                error=error_msg,
            )
            deactivate_trace(trace_tokens)

    async def run(
        self,
        workflow: Workflow,
        *,
        session_id: str,
        user_id: str = "default",
        inputs: dict[str, Any] | None = None,
        tool_ctx: ToolContext | None = None,
        deadline_at: float | None = None,
        run_id: str | None = None,
    ) -> WorkflowResult:
        """启动一次新的 Workflow 运行。"""
        init_inputs = dict(inputs or {})
        trace = self.tracer.start_trace(
            f"workflow.{workflow.workflow_id}",
            session_id=session_id,
            user_id=user_id,
            input=_to_json_safe(init_inputs),
        )
        rec = await self.run_lifecycle.create_run(
            session_id,
            run_id=run_id,
            deadline_at=deadline_at,
            trace=trace,
            agent_id=f"workflow:{workflow.workflow_id}",
            agent_version=workflow.version,
        )
        return await self._run_guarded(
            workflow,
            run_id=rec.run_id,
            session_id=session_id,
            user_id=user_id,
            inputs=init_inputs,
            outputs={},
            completed_steps=[],
            step_records=[],
            child_run_ids=[],
            sources=[],
            tool_ctx=tool_ctx,
            trace=trace,
            is_resume=False,
        )

    async def resume_approval(
        self,
        workflow: Workflow,
        run_id: str,
        *,
        approve: bool | None = None,
        decisions: dict[str, bool] | None = None,
        approval_metadata: dict[str, Any] | None = None,
        tool_ctx: ToolContext | None = None,
    ) -> WorkflowResult:
        """从持久化的 checkpoint 与 pending_wait 恢复审批挂起的 Workflow 运行。"""
        if approve is None and decisions is None:
            raise WaitMismatchError("resume_approval 必须提供 approve 或 decisions")
        rec = await self.run_store.get(run_id)
        if rec.phase is not RunPhase.WAITING:
            raise WaitMismatchError(
                f"运行 {run_id} 当前阶段为 {rec.phase.value}，无法恢复审批"
            )
        wait_rec = get_pending_wait(rec)
        if wait_rec is None or wait_rec.kind is not WaitKind.APPROVAL:
            raise WaitMismatchError(f"运行 {run_id} 缺少有效的 APPROVAL 等待记录")
        checkpoint = rec.checkpoint
        if not isinstance(checkpoint, dict):
            raise WorkflowError(f"运行 {run_id} 缺少 Workflow 检查点数据")
        if checkpoint.get("workflow_id") != workflow.workflow_id:
            raise WorkflowError(
                f"检查点属于 workflow '{checkpoint.get('workflow_id')}'，"
                f"与当前 '{workflow.workflow_id}' 不匹配"
            )

        expected_ids: list[str] = list(wait_rec.payload["tool_call_ids"])
        effective_decisions = (
            {cid: bool(approve) for cid in expected_ids}
            if decisions is None
            else dict(decisions)
        )
        safe_meta = _to_json_safe(approval_metadata or {})
        resume_input = ResumeInput(
            wait_id=wait_rec.wait_id,
            kind=WaitKind.APPROVAL,
            payload={
                "decisions": effective_decisions,
                "metadata": safe_meta,
            },
        )
        waiting_payload = dict(checkpoint.get("waiting_payload") or {})
        user_id = str(checkpoint.get("user_id") or "default")
        trace = self.tracer.start_trace(
            f"workflow.{workflow.workflow_id}.resume",
            session_id=rec.session_id,
            user_id=user_id,
            input={"decisions": effective_decisions, "metadata": safe_meta},
        )
        return await self._run_guarded(
            workflow,
            run_id=run_id,
            session_id=rec.session_id,
            user_id=user_id,
            inputs=dict(checkpoint.get("inputs") or {}),
            outputs=dict(checkpoint.get("outputs") or {}),
            completed_steps=list(checkpoint.get("completed_steps") or []),
            step_records=[
                StepExecutionRecord.from_record(item)
                for item in checkpoint.get("step_records") or []
            ],
            child_run_ids=list(checkpoint.get("child_run_ids") or []),
            sources=list(checkpoint.get("sources") or []),
            tool_ctx=tool_ctx,
            trace=trace,
            is_resume=True,
            resume_input=resume_input,
            waiting_top_step=checkpoint.get("waiting_top_step"),
            resume_state={
                "wait_kind": WaitKind.APPROVAL.value,
                "step_name": waiting_payload.get("step_name"),
                "step_path": waiting_payload.get("step_path"),
                "child_run_id": waiting_payload.get("child_run_id"),
                "decisions": effective_decisions,
                "approval_metadata": safe_meta,
                "branch_key": waiting_payload.get("branch_key"),
                "branch_path": waiting_payload.get("branch_path"),
                "sub_workflow_path": waiting_payload.get("sub_workflow_path"),
                "sub_completed_steps": list(waiting_payload.get("sub_completed_steps") or []),
                "sub_outputs": dict(waiting_payload.get("sub_outputs") or {}),
                "waiting_sub_step": waiting_payload.get("waiting_sub_step"),
            },
        )

    async def resume_user_input(
        self,
        workflow: Workflow,
        run_id: str,
        *,
        payload: dict[str, Any],
        wait_id: str | None = None,
        tool_ctx: ToolContext | None = None,
    ) -> WorkflowResult:
        """从持久化的 checkpoint 与 USER_INPUT 等待单恢复等待补输入的 Workflow 运行。"""
        rec = await self.run_store.get(run_id)
        if rec.phase is not RunPhase.WAITING:
            raise WaitMismatchError(
                f"运行 {run_id} 当前阶段为 {rec.phase.value}，无法恢复补输入"
            )
        wait_rec = get_pending_wait(rec)
        if wait_rec is None or wait_rec.kind is not WaitKind.USER_INPUT:
            raise WaitMismatchError(f"运行 {run_id} 缺少有效的 USER_INPUT 等待记录")
        checkpoint = rec.checkpoint
        if not isinstance(checkpoint, dict):
            raise WorkflowError(f"运行 {run_id} 缺少 Workflow 检查点数据")
        if checkpoint.get("workflow_id") != workflow.workflow_id:
            raise WorkflowError(
                f"检查点属于 workflow '{checkpoint.get('workflow_id')}'，"
                f"与当前 '{workflow.workflow_id}' 不匹配"
            )
        target_wait_id = wait_id if wait_id is not None else wait_rec.wait_id
        safe_payload = _to_json_safe(payload)
        resume_input = ResumeInput(
            wait_id=target_wait_id,
            kind=WaitKind.USER_INPUT,
            payload=safe_payload,
        )
        validate_resume_input(wait_rec, resume_input)
        waiting_payload = dict(checkpoint.get("waiting_payload") or {})
        user_id = str(checkpoint.get("user_id") or "default")
        trace = self.tracer.start_trace(
            f"workflow.{workflow.workflow_id}.resume_user_input",
            session_id=rec.session_id,
            user_id=user_id,
            input={"payload_keys": sorted(safe_payload.keys())},
        )
        return await self._run_guarded(
            workflow,
            run_id=run_id,
            session_id=rec.session_id,
            user_id=user_id,
            inputs=dict(checkpoint.get("inputs") or {}),
            outputs=dict(checkpoint.get("outputs") or {}),
            completed_steps=list(checkpoint.get("completed_steps") or []),
            step_records=[
                StepExecutionRecord.from_record(item)
                for item in checkpoint.get("step_records") or []
            ],
            child_run_ids=list(checkpoint.get("child_run_ids") or []),
            sources=list(checkpoint.get("sources") or []),
            tool_ctx=tool_ctx,
            trace=trace,
            is_resume=True,
            resume_input=resume_input,
            waiting_top_step=checkpoint.get("waiting_top_step"),
            resume_state={
                "wait_kind": WaitKind.USER_INPUT.value,
                "step_name": waiting_payload.get("step_name"),
                "step_path": waiting_payload.get("step_path"),
                "user_input": copy.deepcopy(safe_payload),
                "branch_key": waiting_payload.get("branch_key"),
                "branch_path": waiting_payload.get("branch_path"),
                "sub_workflow_path": waiting_payload.get("sub_workflow_path"),
                "sub_completed_steps": list(waiting_payload.get("sub_completed_steps") or []),
                "sub_outputs": dict(waiting_payload.get("sub_outputs") or {}),
                "waiting_sub_step": waiting_payload.get("waiting_sub_step"),
            },
        )

    async def resume_signal(
        self,
        workflow: Workflow,
        run_id: str,
        *,
        signal_key: str,
        data: dict[str, Any],
        wait_id: str | None = None,
        tool_ctx: ToolContext | None = None,
    ) -> WorkflowResult:
        """从持久化的 checkpoint 与 EXTERNAL_SIGNAL 等待单恢复异步挂起的 Workflow 运行。"""
        rec = await self.run_store.get(run_id)
        if rec.phase is not RunPhase.WAITING:
            raise WaitMismatchError(
                f"运行 {run_id} 当前阶段为 {rec.phase.value}，无法通过外部信号恢复"
            )
        wait_rec = get_pending_wait(rec)
        if wait_rec is None or wait_rec.kind is not WaitKind.EXTERNAL_SIGNAL:
            raise WaitMismatchError(f"运行 {run_id} 缺少有效的 EXTERNAL_SIGNAL 等待记录")
        checkpoint = rec.checkpoint
        if not isinstance(checkpoint, dict):
            raise WorkflowError(f"运行 {run_id} 缺少 Workflow 检查点数据")
        if checkpoint.get("workflow_id") != workflow.workflow_id:
            raise WorkflowError(
                f"检查点属于 workflow '{checkpoint.get('workflow_id')}'，"
                f"与当前 '{workflow.workflow_id}' 不匹配"
            )
        target_wait_id = wait_id if wait_id is not None else wait_rec.wait_id
        resume_input = ResumeInput(
            wait_id=target_wait_id,
            kind=WaitKind.EXTERNAL_SIGNAL,
            payload={
                "signal_key": signal_key,
                "data": _to_json_safe(data),
            },
        )
        validate_resume_input(
            wait_rec,
            resume_input,
        )
        waiting_payload = dict(checkpoint.get("waiting_payload") or {})
        user_id = str(checkpoint.get("user_id") or "default")
        trace = self.tracer.start_trace(
            f"workflow.{workflow.workflow_id}.resume_signal",
            session_id=rec.session_id,
            user_id=user_id,
            input={"signal_key": signal_key},
        )
        return await self._run_guarded(
            workflow,
            run_id=run_id,
            session_id=rec.session_id,
            user_id=user_id,
            inputs=dict(checkpoint.get("inputs") or {}),
            outputs=dict(checkpoint.get("outputs") or {}),
            completed_steps=list(checkpoint.get("completed_steps") or []),
            step_records=[
                StepExecutionRecord.from_record(item)
                for item in checkpoint.get("step_records") or []
            ],
            child_run_ids=list(checkpoint.get("child_run_ids") or []),
            sources=list(checkpoint.get("sources") or []),
            tool_ctx=tool_ctx,
            trace=trace,
            is_resume=True,
            resume_input=resume_input,
            waiting_top_step=checkpoint.get("waiting_top_step"),
            resume_state={
                "step_name": waiting_payload.get("step_name"),
                "step_path": waiting_payload.get("step_path"),
                "child_run_id": waiting_payload.get("child_run_id"),
                "signal_key": signal_key,
                "signal_data": copy.deepcopy(data),
            },
        )


__all__ = [
    "BranchStep",
    "FunctionStep",
    "ParallelStep",
    "ReActStep",
    "StepError",
    "StepExecutionRecord",
    "StepResult",
    "StepStatus",
    "SubWorkflowStep",
    "ToolStep",
    "Workflow",
    "WorkflowContext",
    "WorkflowError",
    "WorkflowResult",
    "WorkflowRunner",
    "WorkflowStep",
    "WorkflowStepError",
    "WorkflowValidationError",
]