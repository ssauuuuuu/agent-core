"""通用多 Agent 协作模板：基于 16.5 Workflow 封装 Router、Supervisor/Worker 与 Maker-Checker。"""
from __future__ import annotations

import asyncio
import copy
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from agent.agent_spec import AgentCatalog, AgentSpec
from agent.result import TaskError, TaskOutcome, TaskResult
from agent.run_control import RunCancelledError, RunDeadlineExceededError
from agent.run_state import RunPhase
from agent.success_criteria import (
    TaskSuccessCriteria,
    VerdictContext,
    evaluate_task_success,
)
from agent.workflow import (
    StepError,
    StepExecutionRecord,
    StepResult,
    StepStatus,
    Workflow,
    WorkflowContext,
    WorkflowRunner,
    WorkflowStep,
)


def _ensure_non_empty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


@dataclass(frozen=True)
class AgentParticipant:
    """协作模板中的可复用 Agent 参与方（绑定 AgentSpec 与具体执行器/步骤）。"""

    spec: AgentSpec
    handler: Callable[[dict[str, Any], WorkflowContext], Any | Awaitable[Any]] | WorkflowStep

    @classmethod
    def from_catalog(
        cls,
        catalog: AgentCatalog,
        agent_id: str,
        handler: Callable[[dict[str, Any], WorkflowContext], Any | Awaitable[Any]] | WorkflowStep,
        *,
        version: str | None = None,
    ) -> AgentParticipant:
        spec = catalog.get(agent_id, version=version)
        return cls(spec=spec, handler=handler)

    async def invoke(
        self,
        payload: dict[str, Any],
        ctx: WorkflowContext,
    ) -> Any:
        ctx.check_cancelled()
        if isinstance(self.handler, WorkflowStep):
            child_ctx = ctx.child(
                inputs=dict(payload),
                path_prefix=ctx.step_path(self.spec.agent_id),
            )
            step_res = await self.handler.execute(child_ctx)
            if step_res.status is StepStatus.FAILED:
                msg = step_res.error.message if step_res.error else "participant step failed"
                raise RuntimeError(msg)
            return step_res.output
        raw = self.handler(dict(payload), ctx)
        if inspect.isawaitable(raw):
            return await raw
        return raw


class RouterStep:
    """Router 协作模式步骤：依据路由策略将任务分发给匹配的专家 Agent。"""

    kind: str = "router"

    def __init__(
        self,
        name: str,
        *,
        selector: Callable[[WorkflowContext], str | Awaitable[str]],
        routes: dict[str, AgentParticipant],
        default_route: str | None = None,
        input_mapper: Callable[[WorkflowContext, str], dict[str, Any]] | None = None,
    ) -> None:
        self.name = _ensure_non_empty(name, "RouterStep.name")
        if not routes:
            raise ValueError("RouterStep 至少需要一个路由目标")
        self.selector = selector
        self.routes = dict(routes)
        self.default_route = default_route
        self.input_mapper = input_mapper

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        try:
            raw_route = self.selector(ctx)
            route = await raw_route if inspect.isawaitable(raw_route) else raw_route
            route = str(route).strip()
            if route not in self.routes:
                if self.default_route is not None and self.default_route in self.routes:
                    route = self.default_route
                else:
                    raise KeyError(f"未匹配到路由目标: {route!r}")
            participant = self.routes[route]
            payload = (
                self.input_mapper(ctx, route)
                if self.input_mapper is not None
                else dict(ctx.inputs)
            )
            result = await participant.invoke(payload, ctx)
            duration_ms = (time.perf_counter() - started) * 1000
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                duration_ms=duration_ms,
                metadata={
                    "route": route,
                    "agent_id": participant.spec.agent_id,
                    "agent_version": participant.spec.version,
                    "config_hash": participant.spec.config_hash,
                },
            )
            return StepResult.succeeded(
                {
                    "route": route,
                    "agent_id": participant.spec.agent_id,
                    "agent_version": participant.spec.version,
                    "config_hash": participant.spec.config_hash,
                    "result": result,
                },
                records=(rec,),
            )
        except (RunCancelledError, RunDeadlineExceededError):
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            code = "route_not_found" if isinstance(exc, KeyError) else "router_error"
            err = StepError(
                code=code,
                message=str(exc),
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
            return StepResult.failed(err, records=(rec,))


@dataclass(frozen=True)
class SubTask:
    """Supervisor 拆解出的单个子任务。"""

    subtask_id: str
    worker_id: str
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SubTaskResult:
    """Worker 执行单个子任务的结果。"""

    subtask_id: str
    worker_id: str
    agent_version: str
    ok: bool
    output: Any = None
    error: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "subtask_id": self.subtask_id,
            "worker_id": self.worker_id,
            "agent_version": self.agent_version,
            "ok": self.ok,
            "output": copy.deepcopy(self.output),
            "error": self.error,
        }


class SupervisorWorkerStep:
    """Supervisor/Worker 协作模式步骤：主管拆解 → 受控并发扇出 → 汇总聚合。"""

    kind: str = "supervisor_worker"

    def __init__(
        self,
        name: str,
        *,
        decomposer: Callable[[WorkflowContext], list[SubTask] | Awaitable[list[SubTask]]],
        workers: dict[str, AgentParticipant],
        aggregator: Callable[[list[SubTaskResult], WorkflowContext], Any | Awaitable[Any]] | None = None,
        max_concurrency: int = 4,
        fail_fast: bool = False,
    ) -> None:
        self.name = _ensure_non_empty(name, "SupervisorWorkerStep.name")
        if not workers:
            raise ValueError("SupervisorWorkerStep 至少需要一个 worker")
        if max_concurrency < 1:
            raise ValueError("max_concurrency 必须 >= 1")
        self.decomposer = decomposer
        self.workers = dict(workers)
        self.aggregator = aggregator
        self.max_concurrency = max_concurrency
        self.fail_fast = fail_fast

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        try:
            raw_tasks = self.decomposer(ctx)
            subtasks = await raw_tasks if inspect.isawaitable(raw_tasks) else raw_tasks
            sem = asyncio.Semaphore(self.max_concurrency)

            async def _run_one(sub: SubTask) -> SubTaskResult:
                async with sem:
                    ctx.check_cancelled()
                    worker = self.workers.get(sub.worker_id)
                    if worker is None:
                        return SubTaskResult(
                            subtask_id=sub.subtask_id,
                            worker_id=sub.worker_id,
                            agent_version="",
                            ok=False,
                            error=f"未注册的 worker: {sub.worker_id}",
                        )
                    try:
                        out = await worker.invoke(sub.payload, ctx)
                        return SubTaskResult(
                            subtask_id=sub.subtask_id,
                            worker_id=worker.spec.agent_id,
                            agent_version=worker.spec.version,
                            ok=True,
                            output=out,
                        )
                    except (RunCancelledError, RunDeadlineExceededError):
                        raise
                    except Exception as exc:
                        return SubTaskResult(
                            subtask_id=sub.subtask_id,
                            worker_id=worker.spec.agent_id,
                            agent_version=worker.spec.version,
                            ok=False,
                            error=f"{type(exc).__name__}: {exc}",
                        )

            results: list[SubTaskResult] = list(
                await asyncio.gather(*(_run_one(sub) for sub in subtasks))
            )
            failed = [r for r in results if not r.ok]
            if self.fail_fast and failed:
                duration_ms = (time.perf_counter() - started) * 1000
                err = StepError(
                    code="worker_subtask_failed",
                    message=f"子任务 {failed[0].subtask_id} 失败: {failed[0].error}",
                    step_name=self.name,
                    step_kind=self.kind,
                    details={"failed_subtasks": [r.to_record() for r in failed]},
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
                return StepResult.failed(err, records=(rec,))

            if self.aggregator is not None:
                raw_agg = self.aggregator(results, ctx)
                aggregated = await raw_agg if inspect.isawaitable(raw_agg) else raw_agg
            else:
                aggregated = {
                    "subtasks": [r.to_record() for r in results],
                    "succeeded_count": sum(1 for r in results if r.ok),
                    "failed_count": len(failed),
                }

            duration_ms = (time.perf_counter() - started) * 1000
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                duration_ms=duration_ms,
                metadata={
                    "subtask_count": len(results),
                    "failed_count": len(failed),
                },
            )
            return StepResult.succeeded(aggregated, records=(rec,))
        except (RunCancelledError, RunDeadlineExceededError):
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            err = StepError(
                code="supervisor_error",
                message=str(exc),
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
            return StepResult.failed(err, records=(rec,))


@dataclass(frozen=True)
class ReviewDecision:
    """Maker-Checker 中复核者（Checker）的单轮评审意见。"""

    approved: bool
    feedback: str = ""
    issues: tuple[str, ...] = ()
    score: float | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "feedback": self.feedback,
            "issues": list(self.issues),
            "score": self.score,
        }


class MakerCheckerStep:
    """Maker-Checker 协作模式步骤：任意两个 AgentSpec 组成生成-独立复核修订闭环。"""

    kind: str = "maker_checker"

    def __init__(
        self,
        name: str,
        *,
        maker: AgentParticipant,
        checker: AgentParticipant,
        max_revisions: int = 2,
        exceed_outcome: TaskOutcome = TaskOutcome.PARTIAL,
        success_criteria: TaskSuccessCriteria | None = None,
    ) -> None:
        self.name = _ensure_non_empty(name, "MakerCheckerStep.name")
        if max_revisions < 0:
            raise ValueError("max_revisions 必须 >= 0")
        if exceed_outcome not in (TaskOutcome.PARTIAL, TaskOutcome.FAILED):
            raise ValueError("exceed_outcome 只允许 TaskOutcome.PARTIAL 或 TaskOutcome.FAILED")
        self.maker = maker
        self.checker = checker
        self.max_revisions = max_revisions
        self.exceed_outcome = exceed_outcome
        self.success_criteria = success_criteria

    def _coerce_review(self, raw: Any) -> ReviewDecision:
        if isinstance(raw, ReviewDecision):
            return raw
        if isinstance(raw, dict):
            return ReviewDecision(
                approved=bool(raw.get("approved", False)),
                feedback=str(raw.get("feedback") or ""),
                issues=tuple(str(i) for i in raw.get("issues") or ()),
                score=float(raw["score"]) if raw.get("score") is not None else None,
            )
        return ReviewDecision(approved=bool(raw))

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()
        history: list[dict[str, Any]] = []
        last_draft: Any = None
        last_review = ReviewDecision(approved=False, feedback="未评审")
        feedback_list: list[str] = []

        try:
            for revision in range(self.max_revisions + 1):
                ctx.check_cancelled()
                maker_payload = {
                    **dict(ctx.inputs),
                    "revision": revision,
                    "previous_draft": last_draft,
                    "feedback": list(feedback_list),
                }
                draft = await self.maker.invoke(maker_payload, ctx)
                last_draft = draft

                checker_payload = {
                    "inputs": dict(ctx.inputs),
                    "draft": draft,
                    "revision": revision,
                    "maker_agent_id": self.maker.spec.agent_id,
                    "maker_version": self.maker.spec.version,
                }
                raw_review = await self.checker.invoke(checker_payload, ctx)
                review = self._coerce_review(raw_review)

                # 若额外声明了 TaskSuccessCriteria，与 Checker 联合裁决
                if review.approved and self.success_criteria is not None:
                    draft_text = (
                        draft
                        if isinstance(draft, str)
                        else str(draft.get("text", draft))
                        if isinstance(draft, dict)
                        else str(draft)
                    )
                    draft_data = draft if isinstance(draft, dict) else {"value": draft}
                    verdict = evaluate_task_success(
                        self.success_criteria,
                        VerdictContext(
                            run_id=ctx.run_id,
                            run_phase=RunPhase.COMPLETED,
                            text=draft_text,
                            data=draft_data,
                        ),
                    )
                    if not verdict.passed:
                        review = ReviewDecision(
                            approved=False,
                            feedback=f"未通过成功条件校验: {verdict.summary}",
                            issues=tuple(c.check_id for c in verdict.failed_checks),
                            score=review.score,
                        )

                last_review = review
                history.append(
                    {
                        "revision": revision,
                        "draft": copy.deepcopy(draft),
                        "review": review.to_record(),
                    }
                )

                if review.approved:
                    duration_ms = (time.perf_counter() - started) * 1000
                    rec = StepExecutionRecord(
                        step_name=self.name,
                        step_kind=self.kind,
                        path=path,
                        status=StepStatus.SUCCEEDED,
                        run_id=ctx.run_id,
                        duration_ms=duration_ms,
                        metadata={
                            "maker": self.maker.spec.version_ref.to_record(),
                            "checker": self.checker.spec.version_ref.to_record(),
                            "revisions": revision,
                            "outcome": TaskOutcome.SUCCEEDED.value,
                        },
                    )
                    return StepResult.succeeded(
                        {
                            "approved": True,
                            "outcome": TaskOutcome.SUCCEEDED.value,
                            "revisions": revision,
                            "draft": draft,
                            "review": review.to_record(),
                            "history": history,
                            "maker": self.maker.spec.version_ref.to_record(),
                            "checker": self.checker.spec.version_ref.to_record(),
                        },
                        records=(rec,),
                    )

                feedback_list.append(review.feedback or "; ".join(review.issues) or "需要修订")

            # 超出 max_revisions：按配置返回 PARTIAL 或 FAILED
            duration_ms = (time.perf_counter() - started) * 1000
            payload_out = {
                "approved": False,
                "outcome": self.exceed_outcome.value,
                "revisions": self.max_revisions,
                "draft": last_draft,
                "review": last_review.to_record(),
                "history": history,
                "maker": self.maker.spec.version_ref.to_record(),
                "checker": self.checker.spec.version_ref.to_record(),
            }
            if self.exceed_outcome is TaskOutcome.FAILED:
                err = StepError(
                    code="maker_checker_max_revisions_exceeded",
                    message=(
                        f"经过 {self.max_revisions} 轮修订仍未通过复核: "
                        f"{last_review.feedback}"
                    ),
                    step_name=self.name,
                    step_kind=self.kind,
                    details={"revisions": self.max_revisions, "last_review": last_review.to_record()},
                )
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.FAILED,
                    run_id=ctx.run_id,
                    duration_ms=duration_ms,
                    error=err,
                    metadata={"outcome": TaskOutcome.FAILED.value},
                )
                return StepResult.failed(err, output=payload_out, records=(rec,))

            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                duration_ms=duration_ms,
                metadata={
                    "revisions": self.max_revisions,
                    "outcome": TaskOutcome.PARTIAL.value,
                },
            )
            return StepResult.succeeded(
                payload_out,
                records=(rec,),
                metadata={"outcome": TaskOutcome.PARTIAL.value},
            )
        except (RunCancelledError, RunDeadlineExceededError):
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            err = StepError(
                code="maker_checker_error",
                message=str(exc),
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
            return StepResult.failed(err, records=(rec,))


def build_router_workflow(
    workflow_id: str,
    *,
    selector: Callable[[WorkflowContext], str | Awaitable[str]],
    routes: dict[str, AgentParticipant],
    default_route: str | None = None,
    version: str = "1.0",
) -> Workflow:
    return Workflow(
        workflow_id=workflow_id,
        version=version,
        steps=[
            RouterStep(
                "route",
                selector=selector,
                routes=routes,
                default_route=default_route,
            )
        ],
    )


def build_supervisor_worker_workflow(
    workflow_id: str,
    *,
    decomposer: Callable[[WorkflowContext], list[SubTask] | Awaitable[list[SubTask]]],
    workers: dict[str, AgentParticipant],
    aggregator: Callable[[list[SubTaskResult], WorkflowContext], Any | Awaitable[Any]] | None = None,
    max_concurrency: int = 4,
    fail_fast: bool = False,
    version: str = "1.0",
) -> Workflow:
    return Workflow(
        workflow_id=workflow_id,
        version=version,
        steps=[
            SupervisorWorkerStep(
                "supervisor",
                decomposer=decomposer,
                workers=workers,
                aggregator=aggregator,
                max_concurrency=max_concurrency,
                fail_fast=fail_fast,
            )
        ],
    )


def build_maker_checker_workflow(
    workflow_id: str,
    *,
    maker: AgentParticipant,
    checker: AgentParticipant,
    max_revisions: int = 2,
    exceed_outcome: TaskOutcome = TaskOutcome.PARTIAL,
    success_criteria: TaskSuccessCriteria | None = None,
    version: str = "1.0",
) -> Workflow:
    return Workflow(
        workflow_id=workflow_id,
        version=version,
        steps=[
            MakerCheckerStep(
                "maker_checker",
                maker=maker,
                checker=checker,
                max_revisions=max_revisions,
                exceed_outcome=exceed_outcome,
                success_criteria=success_criteria,
            )
        ],
    )


async def run_maker_checker(
    *,
    maker: AgentParticipant,
    checker: AgentParticipant,
    session_id: str,
    inputs: dict[str, Any],
    max_revisions: int = 2,
    exceed_outcome: TaskOutcome = TaskOutcome.PARTIAL,
    success_criteria: TaskSuccessCriteria | None = None,
    runner: WorkflowRunner | None = None,
) -> TaskResult:
    """运行 Maker-Checker 模板并映射为精确表达 SUCCEEDED / PARTIAL / FAILED 的 TaskResult。"""
    wf = build_maker_checker_workflow(
        f"mc_{maker.spec.agent_id}_{checker.spec.agent_id}",
        maker=maker,
        checker=checker,
        max_revisions=max_revisions,
        exceed_outcome=exceed_outcome,
        success_criteria=success_criteria,
    )
    active_runner = runner or WorkflowRunner()
    wf_res = await active_runner.run(
        wf,
        session_id=session_id,
        inputs=inputs,
    )
    if wf_res.phase is RunPhase.FAILED:
        return TaskResult(
            run_id=wf_res.run_id,
            outcome=TaskOutcome.FAILED,
            run_phase=RunPhase.FAILED,
            text=wf_res.error.message if wf_res.error else "Maker-Checker failed",
            data=wf_res.outputs,
            error=wf_res.error
            or TaskError(
                code="maker_checker_failed",
                message="Maker-Checker 未通过",
                source="maker_checker",
            ),
        )
    out = wf_res.output if isinstance(wf_res.output, dict) else {}
    outcome_str = str(out.get("outcome", TaskOutcome.SUCCEEDED.value))
    outcome = TaskOutcome(outcome_str)
    return TaskResult(
        run_id=wf_res.run_id,
        outcome=outcome,
        run_phase=RunPhase.COMPLETED,
        text=str(out.get("draft", "")),
        data=out,
    )
