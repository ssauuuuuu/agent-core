"""V2.0 统一 Python 调用接口：任务提交、运行句柄、状态查询、三类唤醒恢复、取消与结果读取。"""
from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator

from agent.agent_spec import AgentSpec
from agent.config import Config
from agent.engine.core import Agent, collect
from agent.engine.events import (
    APPROVAL_REQUIRED,
    CONTENT_DELTA,
    DONE,
    RUN_START,
    TOOL_CALL_RESULT,
    AgentEvent,
)
from agent.engine.guardrails import LoopGuard
from agent.evaluation_record import (
    EvaluationRecordStore,
    ReplyEvaluationRecord,
    new_reply_id,
)
from agent.evaluators import (
    EvaluationInput,
    HybridEvaluationPipeline,
    ReplyEvaluator,
)
from agent.execution_policy import BudgetTracker, RunBudget
from agent.factory import build_agent, build_agent_from_spec
from agent.message import USER, Message
from agent.result import TaskError, TaskOutcome, TaskResult
from agent.run_control import (
    CancellationToken,
    RunAlreadyActiveError,
)
from agent.run_state import RunPhase, RunRecord
from agent.run_wait import (
    ResumeInput,
    WaitKind,
    WaitMismatchError,
    WaitRecord,
    get_pending_wait,
    validate_resume_input,
)
from agent.success_criteria import (
    TaskSuccessCriteria,
    VerdictContext,
    evaluate_task_success,
)
from agent.task import TaskRequest
from agent.tools.base import ToolContext
from agent.tools.contracts import ToolResult, ToolResultStatus


SDK_VERSION = "2.0.0"
SDK_CONTRACT_VERSION = 1


class AgentClientError(RuntimeError):
    """Python SDK 统一异常基类。"""


class RunNotFoundClientError(KeyError):
    """按 run_id 查询不到运行记录时抛出。"""


class RunNotReadyError(AgentClientError):
    """运行尚未进入终态（例如处于 RUNNING 或 WAITING）却要求读取最终结果时抛出。"""

    def __init__(
        self,
        run_id: str,
        phase: RunPhase,
        wait: WaitRecord | None = None,
    ) -> None:
        self.run_id = run_id
        self.phase = phase
        self.wait = wait
        detail = f"，等待类型={wait.kind.value}({wait.prompt})" if wait is not None else ""
        super().__init__(f"运行 {run_id} 尚未结束，当前阶段={phase.value}{detail}")


def _coerce_request(
    request: TaskRequest | str,
    *,
    session_id: str = "default",
) -> TaskRequest:
    if isinstance(request, TaskRequest):
        return request
    if isinstance(request, str):
        return TaskRequest(
            session_id=session_id,
            text=request,
        )
    raise TypeError(f"request 必须是 TaskRequest 或 str，实际为 {type(request).__name__}")


def _render_request_prompt(request: TaskRequest) -> str:
    """将 TaskRequest（自然语言文本与结构化参数）渲染为发给引擎的统一输入串。"""
    text = (request.text or "").strip()
    if not request.params:
        return text
    params_json = json.dumps(
        request.params,
        ensure_ascii=False,
        sort_keys=True,
    )
    if not text:
        return f"[任务参数]\n{params_json}"
    return f"{text}\n\n[任务参数]\n{params_json}"


def _parse_task_result(record: RunRecord) -> TaskResult | None:
    if record.result is not None:
        return TaskResult.model_validate(record.result)
    if record.phase is RunPhase.CANCELLED:
        return TaskResult(
            run_id=record.run_id,
            outcome=TaskOutcome.FAILED,
            run_phase=RunPhase.CANCELLED,
            error=TaskError(
                code="run_cancelled",
                message="运行已取消",
                source="run_control",
                retryable=False,
            ),
        )
    return None


@dataclass(frozen=True)
class RunStatusView:
    """统一运行状态视图（供 Python SDK、HTTP API、CLI 与 Web 共享序列化契约）。"""

    run_id: str
    session_id: str
    phase: RunPhase
    is_terminal: bool
    is_waiting: bool
    wait: WaitRecord | None = None
    result: TaskResult | None = None
    reply_id: str | None = None
    trace_ids: tuple[str, ...] = ()
    agent_id: str | None = None
    agent_version: str | None = None
    config_hash: str | None = None
    deadline_at: float | None = None
    checkpoint: dict[str, Any] | None = None
    evaluations: tuple[dict[str, Any], ...] = ()
    created_at: float = 0.0
    updated_at: float = 0.0
    finished_at: float | None = None
    contract_version: int = SDK_CONTRACT_VERSION

    def to_record(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "phase": self.phase.value,
            "is_terminal": self.is_terminal,
            "is_waiting": self.is_waiting,
            "wait": self.wait.to_record() if self.wait is not None else None,
            "result": (
                self.result.model_dump(mode="json")
                if self.result is not None
                else None
            ),
            "reply_id": self.reply_id,
            "trace_ids": list(self.trace_ids),
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "config_hash": self.config_hash,
            "deadline_at": self.deadline_at,
            "checkpoint": copy.deepcopy(self.checkpoint),
            "evaluations": [copy.deepcopy(e) for e in self.evaluations],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }


class RunHandle:
    """单次任务运行的统一操作句柄：支持状态查询、等待结果、三类恢复与取消。"""

    def __init__(
        self,
        client: AgentClient,
        *,
        run_id: str,
        session_id: str,
        request_id: str | None = None,
        reply_id: str | None = None,
        trace_id: str | None = None,
        events: list[AgentEvent] | None = None,
        last_summary: dict[str, Any] | None = None,
        last_evaluation: ReplyEvaluationRecord | None = None,
        background_task: asyncio.Task[Any] | None = None,
    ) -> None:
        self._client = client
        self.run_id = run_id
        self.session_id = session_id
        self.request_id = request_id
        self.reply_id = reply_id
        self.trace_id = trace_id
        self.events: list[AgentEvent] = list(events or [])
        self.last_summary: dict[str, Any] | None = (
            copy.deepcopy(last_summary) if last_summary is not None else None
        )
        self.last_evaluation = last_evaluation
        self._task = background_task

    async def status(self) -> RunStatusView:
        """查询该运行最新的持久化状态、等待记录、任务结果与关联评测。"""
        return await self._client.get_run(self.run_id)

    async def result(
        self,
        *,
        raise_if_not_terminal: bool = False,
    ) -> TaskResult | None:
        """读取结构化 TaskResult；未结束时默认返回 None（或按需抛 RunNotReadyError）。"""
        return await self._client.read_result(
            self.run_id,
            raise_if_not_terminal=raise_if_not_terminal,
        )

    async def wait_result(
        self,
        *,
        timeout: float | None = None,
    ) -> TaskResult:
        """等待后台执行完成并返回最终 TaskResult；若运行挂起待唤醒则抛 RunNotReadyError。"""
        task = self._task or self._client._tasks.get(self.run_id)
        if task is not None and not task.done():
            await asyncio.wait_for(
                asyncio.shield(task),
                timeout=timeout,
            )
        res = await self.result(raise_if_not_terminal=True)
        assert res is not None
        return res

    async def cancel(
        self,
        *,
        reason: str = "cancelled",
    ) -> RunStatusView:
        """取消等待中或执行中的运行，并返回落盘后的最新状态视图。"""
        return await self._client.cancel(
            self.run_id,
            reason=reason,
        )

    async def resume(
        self,
        *,
        approve: bool | None = None,
        decisions: dict[str, bool] | None = None,
        user_input: str | None = None,
        input_data: dict[str, Any] | None = None,
        signal_key: str | None = None,
        signal_data: dict[str, Any] | None = None,
        user_id: str = "default",
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
    ) -> RunHandle:
        """按等待类型自动唤醒同一 run_id（支持 APPROVAL / USER_INPUT / EXTERNAL_SIGNAL）。"""
        return await self._client.resume(
            self.run_id,
            approve=approve,
            decisions=decisions,
            user_input=user_input,
            input_data=input_data,
            signal_key=signal_key,
            signal_data=signal_data,
            user_id=user_id,
            tool_ctx=tool_ctx,
            budget=budget,
        )

    async def evaluations(self) -> list[ReplyEvaluationRecord]:
        """读取与该 run_id 关联的全部逐回复评测记录。"""
        return await self._client.list_evaluations(self.run_id)


class AgentClient:
    """V2.0 统一 Python SDK 客户端：纯推理与工具任务共用同一 TaskRequest → RunHandle → TaskResult 契约。"""

    def __init__(
        self,
        agent: Agent,
        *,
        evaluator: ReplyEvaluator | HybridEvaluationPipeline | None = None,
        evaluation_store: EvaluationRecordStore | None = None,
    ) -> None:
        self.agent = agent
        self.evaluator = evaluator
        self.evaluation_store = evaluation_store
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._request_meta: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        evaluator: ReplyEvaluator | HybridEvaluationPipeline | None = None,
        evaluation_store: EvaluationRecordStore | None = None,
        **build_kwargs: Any,
    ) -> AgentClient:
        """按 Config 一站式构建统一 Python SDK 客户端。"""
        agent = build_agent(
            config,
            **build_kwargs,
        )
        return cls(
            agent,
            evaluator=evaluator,
            evaluation_store=evaluation_store,
        )

    @classmethod
    def from_spec(
        cls,
        config: Config,
        spec: AgentSpec,
        *,
        evaluator: ReplyEvaluator | HybridEvaluationPipeline | None = None,
        evaluation_store: EvaluationRecordStore | None = None,
        **build_kwargs: Any,
    ) -> AgentClient:
        """按 16.1 AgentSpec 声明式定义构建统一 Python SDK 客户端。"""
        agent = build_agent_from_spec(
            config,
            spec,
            **build_kwargs,
        )
        return cls(
            agent,
            evaluator=evaluator,
            evaluation_store=evaluation_store,
        )

    async def stream(
        self,
        request: TaskRequest | str,
        *,
        session_id: str = "default",
        user_id: str = "default",
        deadline_at: float | None = None,
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """以统一 TaskRequest 契约发起流式运行，透传事件并在 DONE 时触发后处理与自动评测。"""
        req = _coerce_request(
            request,
            session_id=session_id,
        )
        prompt = _render_request_prompt(req)
        run_id: str | None = None
        trace_id: str | None = None
        tool_results: list[dict[str, Any]] = []
        parts: list[str] = []

        async for ev in self.agent.chat_stream(
            req.session_id,
            prompt,
            user_id=user_id,
            deadline_at=deadline_at,
            tool_ctx=tool_ctx,
            budget=budget,
        ):
            if ev.type == RUN_START:
                raw_rid = ev.data.get("run_id")
                if isinstance(raw_rid, str) and raw_rid:
                    run_id = raw_rid
                    self._request_meta[run_id] = {
                        "request_id": req.request_id,
                        "user_query": prompt,
                        "success_criteria": copy.deepcopy(req.success_criteria),
                    }
                raw_tid = ev.data.get("trace_id")
                if isinstance(raw_tid, str) and raw_tid:
                    trace_id = raw_tid
            elif ev.type == CONTENT_DELTA:
                parts.append(str(ev.data.get("delta") or ""))
            elif ev.type == TOOL_CALL_RESULT:
                tool_results.append(dict(ev.data))
            elif ev.type == DONE and run_id:
                summary = {
                    "status": "done",
                    "content": str(ev.data.get("content") or "".join(parts)),
                    "tool_results": tool_results,
                    "trace_id": ev.data.get("trace_id") or trace_id,
                    "run_id": run_id,
                }
                await self._post_process_run(
                    run_id=run_id,
                    session_id=req.session_id,
                    user_query=prompt,
                    summary=summary,
                    criteria_raw=req.success_criteria,
                )
            yield ev

    async def _post_process_run(
        self,
        *,
        run_id: str,
        session_id: str,
        user_query: str,
        summary: dict[str, Any],
        criteria_raw: dict[str, Any] | None,
    ) -> tuple[str | None, ReplyEvaluationRecord | None]:
        """运行结束后统一执行：17.1 成功条件真值校核 + 17.2/17.3 自动逐回复评测。"""
        record = await self.agent.get_run(run_id)
        if record is None or not record.is_terminal:
            return None, None

        reply_text = str(summary.get("content") or "")
        if not reply_text and record.result:
            reply_text = str(record.result.get("text") or "")

        receipts: tuple[Any, ...] = ()
        if self.agent.executor.receipt_store is not None:
            receipts = tuple(await self.agent.executor.receipt_store.list_by_run(run_id))

        raw_tool_results = summary.get("tool_results") or []
        tool_results = tuple(
            ToolResult(
                tool_call_id=str(item.get("tool_call_id") or f"tc_{idx}"),
                name=str(item.get("name") or "unknown"),
                content=str(item.get("output_preview") or ""),
                ok=bool(item.get("ok", False)),
                error_type=item.get("error_type"),
                duration_ms=float(item.get("duration_ms") or 0.0),
                status=(
                    ToolResultStatus.SUCCEEDED
                    if item.get("ok")
                    else ToolResultStatus.FAILED
                ),
            )
            for idx, item in enumerate(raw_tool_results)
        )
        sources = tuple(self.agent.get_run_sources(run_id))

        # 1. 若 TaskRequest 声明了 success_criteria，以 17.1 真值判定回写 RunRecord.result
        if criteria_raw is not None and record.phase is RunPhase.COMPLETED:
            criteria = TaskSuccessCriteria.from_record(criteria_raw)
            existing_data = dict((record.result or {}).get("data") or {})
            verdict = evaluate_task_success(
                criteria,
                VerdictContext(
                    run_id=run_id,
                    run_phase=record.phase,
                    text=reply_text,
                    data=existing_data,
                    tool_results=tool_results,
                    receipts=receipts,
                    sources=sources,
                ),
            )
            checked = verdict.to_task_result(
                text=reply_text,
                data=existing_data,
            )
            record.result = checked.model_dump(mode="json")
            await self.agent.run_store.save(record)

        # 2. 若挂载了评测器，自动执行逐回复评测并持久化
        reply_id: str | None = None
        eval_record: ReplyEvaluationRecord | None = None
        if self.evaluator is not None and record.phase is RunPhase.COMPLETED:
            reply_id = new_reply_id()
            eval_input = EvaluationInput(
                reply_id=reply_id,
                run_id=run_id,
                session_id=session_id,
                user_query=user_query,
                reply_text=reply_text,
                run_phase=record.phase,
                data=dict((record.result or {}).get("data") or {}),
                tool_results=tool_results,
                receipts=receipts,
                sources=sources,
                trace_id=summary.get("trace_id"),
                agent_id=record.agent_id,
                agent_version=record.agent_version,
                config_hash=record.config_hash,
            )
            out = await self.evaluator.evaluate(eval_input)
            eval_record = (
                out.record
                if hasattr(out, "record")
                else out
            )
            if self.evaluation_store is not None:
                await self.evaluation_store.save(eval_record)
            if record.result is not None:
                res_data = dict(record.result.get("data") or {})
                res_data["reply_id"] = reply_id
                res_data["evaluation_id"] = eval_record.evaluation_id
                record.result["data"] = res_data
                await self.agent.run_store.save(record)

        return reply_id, eval_record

    async def submit(
        self,
        request: TaskRequest | str,
        *,
        session_id: str = "default",
        user_id: str = "default",
        deadline_at: float | None = None,
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
        background: bool = False,
    ) -> RunHandle:
        """提交任务并返回统一 RunHandle；background=True 时拿到 run_id 即异步返回。"""
        req = _coerce_request(
            request,
            session_id=session_id,
        )
        prompt = _render_request_prompt(req)

        if not background:
            events: list[AgentEvent] = []

            async def _capture() -> AsyncIterator[AgentEvent]:
                async for ev in self.agent.chat_stream(
                    req.session_id,
                    prompt,
                    user_id=user_id,
                    deadline_at=deadline_at,
                    tool_ctx=tool_ctx,
                    budget=budget,
                ):
                    events.append(ev)
                    yield ev

            summary = await collect(_capture())
            run_id = summary.get("run_id")
            if not run_id:
                err = summary.get("error") or {}
                raise AgentClientError(
                    f"任务提交失败({err.get('code', 'unknown')}): {err.get('message', '未生成 run_id')}"
                )
            self._request_meta[run_id] = {
                "request_id": req.request_id,
                "user_query": prompt,
                "success_criteria": copy.deepcopy(req.success_criteria),
            }
            reply_id, eval_rec = await self._post_process_run(
                run_id=run_id,
                session_id=req.session_id,
                user_query=prompt,
                summary=summary,
                criteria_raw=req.success_criteria,
            )
            return RunHandle(
                self,
                run_id=run_id,
                session_id=req.session_id,
                request_id=req.request_id,
                reply_id=reply_id,
                trace_id=summary.get("trace_id"),
                events=events,
                last_summary=summary,
                last_evaluation=eval_rec,
            )

        started = asyncio.Event()
        holder: dict[str, Any] = {
            "run_id": None,
            "trace_id": None,
            "error": None,
            "events": [],
            "summary": None,
            "reply_id": None,
            "evaluation": None,
        }

        async def _bg_runner() -> None:
            events_buf: list[AgentEvent] = holder["events"]

            async def _capture_bg() -> AsyncIterator[AgentEvent]:
                async for ev in self.agent.chat_stream(
                    req.session_id,
                    prompt,
                    user_id=user_id,
                    deadline_at=deadline_at,
                    tool_ctx=tool_ctx,
                    budget=budget,
                ):
                    events_buf.append(ev)
                    if ev.type == RUN_START:
                        rid_val = ev.data.get("run_id")
                        holder["trace_id"] = ev.data.get("trace_id")
                        if isinstance(rid_val, str) and rid_val.strip():
                            holder["run_id"] = rid_val
                            started.set()
                    yield ev

            try:
                summary = await collect(_capture_bg())
                holder["summary"] = summary
                if not started.is_set():
                    holder["run_id"] = summary.get("run_id")
                    holder["trace_id"] = summary.get("trace_id")
                    if not holder["run_id"]:
                        err = summary.get("error") or {}
                        holder["error"] = AgentClientError(
                            f"后台任务提交失败({err.get('code', 'unknown')}): {err.get('message', '未生成 run_id')}"
                        )
                    started.set()
                rid = holder["run_id"]
                if rid:
                    reply_id, eval_rec = await self._post_process_run(
                        run_id=rid,
                        session_id=req.session_id,
                        user_query=prompt,
                        summary=summary,
                        criteria_raw=req.success_criteria,
                    )
                    holder["reply_id"] = reply_id
                    holder["evaluation"] = eval_rec
            except Exception as exc:
                holder["error"] = exc
                started.set()
                raise
            finally:
                rid = holder["run_id"]
                if rid and self._tasks.get(rid) is asyncio.current_task():
                    self._tasks.pop(rid, None)

        task = asyncio.create_task(_bg_runner())
        await started.wait()
        if holder["error"] is not None and not holder["run_id"]:
            raise holder["error"]
        run_id = holder["run_id"]
        if not isinstance(run_id, str) or not run_id.strip():
            raise AgentClientError("后台任务提交失败: 未生成有效 run_id")
        if not task.done():
            self._tasks[run_id] = task
            task.add_done_callback(
                lambda done_t, _rid=run_id: (
                    self._tasks.pop(_rid, None)
                    if self._tasks.get(_rid) is done_t
                    else None
                )
            )
        self._request_meta[run_id] = {
            "request_id": req.request_id,
            "user_query": prompt,
            "success_criteria": copy.deepcopy(req.success_criteria),
        }
        return RunHandle(
            self,
            run_id=run_id,
            session_id=req.session_id,
            request_id=req.request_id,
            trace_id=holder["trace_id"],
            events=holder["events"],
            background_task=task,
        )

    async def run(
        self,
        request: TaskRequest | str,
        *,
        session_id: str = "default",
        user_id: str = "default",
        deadline_at: float | None = None,
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
    ) -> TaskResult:
        """一步提交并直接返回最终 TaskResult（若挂起等待则抛 RunNotReadyError）。"""
        handle = await self.submit(
            request,
            session_id=session_id,
            user_id=user_id,
            deadline_at=deadline_at,
            tool_ctx=tool_ctx,
            budget=budget,
            background=False,
        )
        res = await handle.result(raise_if_not_terminal=True)
        assert res is not None
        return res

    async def get_run(self, run_id: str) -> RunStatusView:
        """按 run_id 读取统一状态视图（不存在抛 RunNotFoundClientError）。"""
        record = await self.agent.get_run(run_id)
        if record is None:
            raise RunNotFoundClientError(f"未找到运行记录: {run_id}")
        wait = get_pending_wait(record)
        task_res = _parse_task_result(record)
        evals: tuple[dict[str, Any], ...] = ()
        if self.evaluation_store is not None:
            stored = await self.evaluation_store.list_by_run(run_id)
            evals = tuple(e.to_record() for e in stored)
        reply_id: str | None = None
        if task_res is not None and isinstance(task_res.data, dict):
            raw_rid = task_res.data.get("reply_id")
            if isinstance(raw_rid, str) and raw_rid:
                reply_id = raw_rid
        if reply_id is None and evals:
            reply_id = evals[-1].get("reply_id")
        return RunStatusView(
            run_id=record.run_id,
            session_id=record.session_id,
            phase=record.phase,
            is_terminal=record.is_terminal,
            is_waiting=record.phase is RunPhase.WAITING,
            wait=wait,
            result=task_res,
            reply_id=reply_id,
            trace_ids=tuple(record.trace_ids),
            agent_id=record.agent_id,
            agent_version=record.agent_version,
            config_hash=record.config_hash,
            deadline_at=record.deadline_at,
            checkpoint=copy.deepcopy(record.checkpoint),
            evaluations=evals,
            created_at=record.created_at,
            updated_at=record.updated_at,
            finished_at=record.finished_at,
        )

    async def get_handle(self, run_id: str) -> RunHandle:
        """按 run_id 重建操作句柄（支持跨进程重启后继续查询、恢复或取消）。"""
        view = await self.get_run(run_id)
        meta = self._request_meta.get(run_id) or {}
        return RunHandle(
            self,
            run_id=view.run_id,
            session_id=view.session_id,
            request_id=meta.get("request_id"),
            reply_id=view.reply_id,
            trace_id=view.trace_ids[-1] if view.trace_ids else None,
            background_task=self._tasks.get(run_id),
        )

    async def list_runs(self, session_id: str) -> list[RunStatusView]:
        """列出指定会话下的全部运行状态视图。"""
        records = await self.agent.list_runs(session_id)
        views: list[RunStatusView] = []
        for rec in records:
            views.append(await self.get_run(rec.run_id))
        return views

    async def list_evaluations(self, run_id: str) -> list[ReplyEvaluationRecord]:
        if self.evaluation_store is None:
            return []
        return await self.evaluation_store.list_by_run(run_id)

    async def read_result(
        self,
        run_id: str,
        *,
        raise_if_not_terminal: bool = False,
    ) -> TaskResult | None:
        """读取指定运行的结构化 TaskResult。"""
        view = await self.get_run(run_id)
        if not view.is_terminal:
            if raise_if_not_terminal:
                raise RunNotReadyError(
                    view.run_id,
                    view.phase,
                    view.wait,
                )
            return None
        return view.result

    async def cancel(
        self,
        run_id: str,
        *,
        reason: str = "cancelled",
    ) -> RunStatusView:
        """取消等待中或后台执行中的运行，等待任务收尾后返回最新状态视图。"""
        record = await self.agent.get_run(run_id)
        if record is None:
            raise RunNotFoundClientError(f"未找到运行记录: {run_id}")
        await self.agent.cancel_run(
            run_id,
            reason=reason,
        )
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            await asyncio.gather(
                task,
                return_exceptions=True,
            )
        return await self.get_run(run_id)

    async def _resume_non_approval(
        self,
        *,
        record: RunRecord,
        wait: WaitRecord,
        resume_input: ResumeInput,
        continuation_text: str,
        user_id: str,
        tool_ctx: ToolContext | None,
        budget: RunBudget | None,
    ) -> tuple[list[AgentEvent], dict[str, Any]]:
        events: list[AgentEvent] = []

        async def _body(
            rid: str | None,
            tok: CancellationToken | None,
        ) -> AsyncIterator[AgentEvent]:
            state = await self.agent.memory.load(
                record.session_id,
                user_id,
            )
            working = list(state.messages)
            working.append(
                Message(
                    role=USER,
                    content=continuation_text,
                )
            )
            prev_step = int((record.checkpoint or {}).get("step") or 0)
            tracker = BudgetTracker(budget or self.agent.default_budget)
            async for ev in self.agent._run_loop(
                state,
                working,
                start_step=prev_step + 1,
                guard=LoopGuard(),
                query=continuation_text,
                run_id=rid,
                token=tok,
                tool_ctx=tool_ctx,
                tracker=tracker,
            ):
                yield ev

        async def _stream() -> AsyncIterator[AgentEvent]:
            async for ev in self.agent._guarded_run(
                name=f"agent.resume.{wait.kind.value.lower()}",
                session_id=record.session_id,
                user_id=user_id,
                trace_input={
                    "run_id": record.run_id,
                    "wait_kind": wait.kind.value,
                    "payload": resume_input.payload,
                },
                run_id=record.run_id,
                resume_input=resume_input,
                body_fn=_body,
            ):
                events.append(ev)
                yield ev

        summary = await collect(_stream())
        return events, summary

    async def resume(
        self,
        run_id: str,
        *,
        approve: bool | None = None,
        decisions: dict[str, bool] | None = None,
        user_input: str | None = None,
        input_data: dict[str, Any] | None = None,
        signal_key: str | None = None,
        signal_data: dict[str, Any] | None = None,
        user_id: str = "default",
        tool_ctx: ToolContext | None = None,
        budget: RunBudget | None = None,
    ) -> RunHandle:
        """统一恢复入口：按 WaitRecord.kind 自动执行审批、补输入或外部信号唤醒。"""
        record = await self.agent.get_run(run_id)
        if record is None:
            raise RunNotFoundClientError(f"未找到运行记录: {run_id}")
        wait = get_pending_wait(record)
        if record.phase is not RunPhase.WAITING or wait is None:
            raise WaitMismatchError(
                f"运行 {run_id} 当前处于 {record.phase.value}，没有可恢复的等待记录"
            )

        events: list[AgentEvent] = []
        if wait.kind is WaitKind.APPROVAL:
            async def _capture_appr() -> AsyncIterator[AgentEvent]:
                async for ev in self.agent.resume_run(
                    run_id,
                    approve=approve,
                    decisions=decisions,
                    user_id=user_id,
                    tool_ctx=tool_ctx,
                    budget=budget,
                ):
                    events.append(ev)
                    yield ev

            summary = await collect(_capture_appr())
        elif wait.kind is WaitKind.USER_INPUT:
            payload: dict[str, Any] = dict(input_data or {})
            if user_input is not None and user_input.strip():
                payload.setdefault("text", user_input.strip())
            resume_input = ResumeInput(
                wait_id=wait.wait_id,
                kind=WaitKind.USER_INPUT,
                payload=payload,
            )
            validate_resume_input(
                wait,
                resume_input,
            )
            continuation = (
                user_input.strip()
                if user_input is not None and user_input.strip()
                else f"[补充输入]\n{json.dumps(payload, ensure_ascii=False, sort_keys=True)}"
            )
            events, summary = await self._resume_non_approval(
                record=record,
                wait=wait,
                resume_input=resume_input,
                continuation_text=continuation,
                user_id=user_id,
                tool_ctx=tool_ctx,
                budget=budget,
            )
        else:
            effective_key = (
                signal_key
                if signal_key is not None
                else wait.payload.get("signal_key", "")
            )
            resume_input = ResumeInput(
                wait_id=wait.wait_id,
                kind=WaitKind.EXTERNAL_SIGNAL,
                payload={
                    "signal_key": effective_key,
                    "data": copy.deepcopy(
                        signal_data if signal_data is not None else {}
                    ),
                },
            )
            validate_resume_input(
                wait,
                resume_input,
            )
            continuation = (
                f"[外部信号回执 signal_key={effective_key}]\n"
                f"{json.dumps(signal_data or {}, ensure_ascii=False, sort_keys=True)}"
            )
            events, summary = await self._resume_non_approval(
                record=record,
                wait=wait,
                resume_input=resume_input,
                continuation_text=continuation,
                user_id=user_id,
                tool_ctx=tool_ctx,
                budget=budget,
            )

        if summary.get("status") == "error":
            err = summary.get("error") or {}
            code = err.get("code")
            msg = str(err.get("message") or f"恢复运行 {run_id} 失败")
            if code in ("wait_mismatch", "decision_required"):
                raise WaitMismatchError(msg)
            if code == "run_busy":
                raise RunAlreadyActiveError(run_id)

        meta = self._request_meta.get(run_id) or {}
        reply_id, eval_rec = await self._post_process_run(
            run_id=run_id,
            session_id=record.session_id,
            user_query=str(meta.get("user_query") or ""),
            summary=summary,
            criteria_raw=meta.get("success_criteria"),
        )
        return RunHandle(
            self,
            run_id=run_id,
            session_id=record.session_id,
            request_id=meta.get("request_id"),
            reply_id=reply_id,
            trace_id=summary.get("trace_id"),
            events=events,
            last_summary=summary,
            last_evaluation=eval_rec,
        )
