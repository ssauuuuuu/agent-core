"""FastAPI 异步流式网关：兼容 V1.0 对话与 HITL，并接入 V2.0 统一运行/状态/补输入/信号/取消接口。

启动方式::

    py -m uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
import hmac
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse

from agent import __version__
from agent.client import (
    SDK_CONTRACT_VERSION,
    SDK_VERSION,
    AgentClient,
    AgentClientError,
    RunNotFoundClientError,
    RunNotReadyError,
)
from agent.config import Config, load_config
from agent.data_policy import DataPolicyViolationError
from agent.governance.quota import (
    ConcurrencyLimitExceededError,
    QuotaExceededError,
    RateLimitExceededError,
    TenantGovernor,
)
from agent.engine import Agent, AgentEvent, collect
from agent.engine.events import (
    EVENT_PROTOCOL_VERSION,
    error_event,
)
from agent.evaluation_record import EvaluationRecordStore
from agent.evaluators import HybridEvaluationPipeline, ReplyEvaluator
from agent.execution_policy import RunBudget
from agent.factory import build_agent
from agent.memory import InvalidSessionId
from agent.observability import JsonlTraceExporter, MetricsRegistry, OtelTraceExporter, setup_logging
from agent.run_control import RunAlreadyActiveError
from agent.run_lifecycle import InvalidPhaseTransitionError
from agent.run_store import InvalidRunIdError
from agent.run_wait import WaitKind, WaitMismatchError
from agent.task import TaskRequest
from agent.tools.base import ToolContext
from agent.triggers.webhook import (
    WebhookAuthError,
    WebhookNotFoundError,
    WebhookTriggerRouter,
)
from app.schemas import (
    ApproveRequest,
    ChatRequest,
    ChatResponse,
    RunBudgetPayload,
    RunCancelRequest,
    RunResumeRequest,
    RunSignalRequest,
    RunSubmitRequest,
    RunUserInputRequest,
)

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",          # 关闭 Nginx 代理缓冲，确保 SSE 逐字实时送达
    "X-SDK-Version": SDK_VERSION,
    "X-Contract-Version": str(SDK_CONTRACT_VERSION),
    "X-Event-Protocol-Version": str(EVENT_PROTOCOL_VERSION),
}

IdentityResolver = Callable[[Request, str], ToolContext]


def _http_error(
    status_code: int,
    code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "code": code,
                "message": message,
                "details": details or {},
            }
        },
    )


def _split_header_set(raw: str | None) -> frozenset[str]:
    if not raw:
        return frozenset()
    return frozenset(item.strip() for item in raw.split(",") if item.strip())


def _default_identity_resolver(
    request: Request,
    fallback_user_id: str,
) -> ToolContext:
    """从统一请求头构造调用方上下文，保证提交与恢复遵循一致的身份与权限规则。"""
    header_user = (request.headers.get("x-user-id") or "").strip()
    header_tenant = (request.headers.get("x-tenant-id") or "").strip()
    roles = _split_header_set(request.headers.get("x-roles"))
    permissions = _split_header_set(request.headers.get("x-permissions"))
    return ToolContext(
        user_id=header_user or fallback_user_id or "default",
        tenant_id=header_tenant or "default",
        roles=roles,
        permissions=permissions,
    )


def _to_run_budget(payload: RunBudgetPayload | None) -> RunBudget | None:
    if payload is None:
        return None
    return RunBudget(
        max_total_tokens=payload.max_total_tokens,
        max_tool_calls=payload.max_tool_calls,
        max_llm_calls=payload.max_llm_calls,
        fail_on_loop_trip=payload.fail_on_loop_trip,
    )


def _sse_stream(events: AsyncIterator[AgentEvent]) -> StreamingResponse:
    async def generator() -> AsyncIterator[str]:
        try:
            async for ev in events:
                yield ev.to_sse()
        except WaitMismatchError as exc:
            yield error_event("wait_mismatch", str(exc)).to_sse()
        except RunNotFoundClientError as exc:
            yield error_event("run_not_found", str(exc)).to_sse()
        except RunAlreadyActiveError as exc:
            yield error_event("run_busy", str(exc)).to_sse()
        except DataPolicyViolationError as exc:
            yield error_event("data_policy_blocked", str(exc)).to_sse()
        except Exception as exc:
            yield error_event("stream_error", f"{type(exc).__name__}: {exc}").to_sse()

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


def create_app(
    agent: Agent | None = None,
    config: Config | None = None,
    *,
    client: AgentClient | None = None,
    evaluator: ReplyEvaluator | HybridEvaluationPipeline | None = None,
    evaluation_store: EvaluationRecordStore | None = None,
    identity_resolver: IdentityResolver | None = None,
    webhook_router: WebhookTriggerRouter | None = None,
    tenant_governor: TenantGovernor | None = None,
    metrics_registry: MetricsRegistry | None = None,
) -> FastAPI:
    setup_logging()
    resolve_identity = identity_resolver or _default_identity_resolver

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "agent", None) is None:
            cfg = config or load_config()
            built_agent = build_agent(
                cfg,
                exporters=[
                    JsonlTraceExporter(cfg.traces_dir),
                    OtelTraceExporter(metrics=app.state.metrics_registry),
                ],
            )
            app.state.config = cfg
            app.state.agent = built_agent
            app.state.client = AgentClient(
                built_agent,
                evaluator=evaluator,
                evaluation_store=evaluation_store,
            )
        yield
        ag: Agent | None = getattr(app.state, "agent", None)
        if ag is not None:
            await ag.memory.wait_background()

    app = FastAPI(
        title="agent-core API",
        version=__version__,
        description="轻量级 Python AI Agent 运行时服务：SSE 流式推理、分层记忆、受控工具与 MCP 沙箱、工作流与多 Agent 编排、Webhook/指标观测与生产治理",
        lifespan=lifespan,
    )
    if client is not None:
        app.state.client = client
        app.state.agent = client.agent
        app.state.config = config or Config(api_key="injected")
    elif agent is not None:
        app.state.agent = agent
        app.state.client = AgentClient(
            agent,
            evaluator=evaluator,
            evaluation_store=evaluation_store,
        )
        app.state.config = config or Config(api_key="injected")
    app.state.webhook_router = webhook_router
    app.state.tenant_governor = tenant_governor
    app.state.metrics_registry = metrics_registry or MetricsRegistry()

    def get_agent(request: Request) -> Agent:
        return request.app.state.agent

    def get_client(request: Request) -> AgentClient:
        return request.app.state.client

    def verify_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        cfg: Config | None = getattr(request.app.state, "config", None)
        allowed = cfg.api_keys if cfg else []
        if not allowed:
            return
        token = x_api_key
        if not token and authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        if not token or not any(hmac.compare_digest(token, key) for key in allowed):
            raise _http_error(
                status.HTTP_401_UNAUTHORIZED,
                "invalid_api_key",
                "Invalid or missing API key",
            )

    # ================================================================== 基础与 V1.0 兼容路由
    @app.get(
        "/",
        include_in_schema=False,
    )
    async def index() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @app.get("/healthz")
    async def healthz(ag: Agent = Depends(get_agent)) -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "sdk_version": SDK_VERSION,
            "contract_version": SDK_CONTRACT_VERSION,
            "event_protocol_version": EVENT_PROTOCOL_VERSION,
            "tools": ag.executor.registry.names(),
        }

    @app.get("/metrics")
    async def prometheus_metrics(request: Request) -> PlainTextResponse:
        reg: MetricsRegistry = request.app.state.metrics_registry
        return PlainTextResponse(
            content=reg.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get(
        "/v1/sessions",
        dependencies=[Depends(verify_api_key)],
    )
    async def list_sessions(ag: Agent = Depends(get_agent)) -> dict:
        return {
            "sessions": await ag.memory.store.list_ids(),
        }

    @app.post(
        "/v1/chat/stream",
        dependencies=[Depends(verify_api_key)],
    )
    async def chat_stream(
        req: ChatRequest,
        ag: Agent = Depends(get_agent),
    ) -> StreamingResponse:
        return _sse_stream(
            ag.chat_stream(
                req.session_id,
                req.message,
                user_id=req.user_id,
            )
        )

    @app.post(
        "/v1/chat",
        response_model=ChatResponse,
        dependencies=[Depends(verify_api_key)],
    )
    async def chat(
        req: ChatRequest,
        ag: Agent = Depends(get_agent),
    ) -> dict:
        return await ag.chat(
            req.session_id,
            req.message,
            user_id=req.user_id,
        )

    @app.post(
        "/v1/chat/approve",
        dependencies=[Depends(verify_api_key)],
    )
    async def approve(
        req: ApproveRequest,
        ag: Agent = Depends(get_agent),
    ):
        events = ag.resume(
            req.session_id,
            approve=req.approve,
            decisions=req.decisions,
            user_id=req.user_id,
        )
        if req.stream:
            return _sse_stream(events)
        return await collect(events)

    @app.get(
        "/v1/sessions/{session_id}",
        dependencies=[Depends(verify_api_key)],
    )
    async def get_session(
        session_id: str,
        ag: Agent = Depends(get_agent),
    ) -> dict:
        try:
            state = await ag.get_state(session_id)
        except InvalidSessionId as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_session_id",
                str(exc),
            ) from exc
        return state.to_record()

    @app.delete(
        "/v1/sessions/{session_id}",
        dependencies=[Depends(verify_api_key)],
    )
    async def delete_session(
        session_id: str,
        ag: Agent = Depends(get_agent),
    ) -> dict:
        try:
            deleted = await ag.reset(session_id)
        except InvalidSessionId as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_session_id",
                str(exc),
            ) from exc
        return {
            "session_id": session_id,
            "deleted": deleted,
        }

    # ================================================================== V2.0 统一运行与恢复路由
    @app.post(
        "/v2/runs",
        dependencies=[Depends(verify_api_key)],
    )
    async def submit_run(
        req: RunSubmitRequest,
        request: Request,
        sdk: AgentClient = Depends(get_client),
    ):
        try:
            task_req = TaskRequest(
                session_id=req.session_id,
                text=req.text,
                params=req.params,
                metadata=req.metadata,
                success_criteria=req.success_criteria,
            )
        except ValueError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_request",
                str(exc),
            ) from exc

        tool_ctx = resolve_identity(
            request,
            req.user_id,
        )
        budget = _to_run_budget(req.budget)
        governor: TenantGovernor | None = getattr(
            request.app.state,
            "tenant_governor",
            None,
        )
        if governor is not None:
            try:
                governor.check_quota(tool_ctx.tenant_id)
                governor.check_rate_limit(tool_ctx.tenant_id)
                governor.acquire_concurrency(tool_ctx.tenant_id)
            except (
                RateLimitExceededError,
                ConcurrencyLimitExceededError,
                QuotaExceededError,
            ) as exc:
                raise _http_error(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    exc.code,
                    str(exc),
                ) from exc

        if req.stream:
            if governor is not None:
                async def _guarded_stream() -> AsyncIterator[AgentEvent]:
                    try:
                        async for ev in sdk.stream(
                            task_req,
                            user_id=tool_ctx.user_id,
                            deadline_at=req.deadline_at,
                            tool_ctx=tool_ctx,
                            budget=budget,
                        ):
                            yield ev
                    finally:
                        governor.release_concurrency(tool_ctx.tenant_id)

                return _sse_stream(_guarded_stream())
            return _sse_stream(
                sdk.stream(
                    task_req,
                    user_id=tool_ctx.user_id,
                    deadline_at=req.deadline_at,
                    tool_ctx=tool_ctx,
                    budget=budget,
                )
            )

        try:
            handle = await sdk.submit(
                task_req,
                user_id=tool_ctx.user_id,
                deadline_at=req.deadline_at,
                tool_ctx=tool_ctx,
                budget=budget,
                background=req.background,
            )
            view = await handle.status()
        except DataPolicyViolationError as exc:
            raise _http_error(
                status.HTTP_403_FORBIDDEN,
                "data_policy_blocked",
                str(exc),
            ) from exc
        except (InvalidSessionId, ValueError) as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_request",
                str(exc),
            ) from exc
        except AgentClientError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "submit_rejected",
                str(exc),
            ) from exc
        finally:
            if governor is not None:
                governor.release_concurrency(tool_ctx.tenant_id)

        payload = view.to_record()
        if req.background:
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content=payload,
            )
        return payload

    @app.get(
        "/v2/runs/{run_id}",
        dependencies=[Depends(verify_api_key)],
    )
    async def get_run_status(
        run_id: str,
        sdk: AgentClient = Depends(get_client),
    ) -> dict:
        try:
            view = await sdk.get_run(run_id)
        except InvalidRunIdError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_run_id",
                str(exc),
            ) from exc
        except InvalidPhaseTransitionError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "invalid_phase_transition",
                str(exc),
            ) from exc
        except RunNotFoundClientError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "run_not_found",
                str(exc),
            ) from exc
        return view.to_record()

    @app.get(
        "/v2/runs/{run_id}/result",
        dependencies=[Depends(verify_api_key)],
    )
    async def get_run_result(
        run_id: str,
        sdk: AgentClient = Depends(get_client),
    ) -> dict:
        try:
            res = await sdk.read_result(
                run_id,
                raise_if_not_terminal=True,
            )
        except InvalidRunIdError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_run_id",
                str(exc),
            ) from exc
        except InvalidPhaseTransitionError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "invalid_phase_transition",
                str(exc),
            ) from exc
        except RunNotFoundClientError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "run_not_found",
                str(exc),
            ) from exc
        except RunNotReadyError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "run_not_ready",
                str(exc),
                details={
                    "run_id": exc.run_id,
                    "phase": exc.phase.value,
                    "wait": exc.wait.to_record() if exc.wait is not None else None,
                },
            ) from exc
        assert res is not None
        return res.model_dump(mode="json")

    @app.get(
        "/v2/sessions/{session_id}/runs",
        dependencies=[Depends(verify_api_key)],
    )
    async def list_session_runs(
        session_id: str,
        sdk: AgentClient = Depends(get_client),
    ) -> dict:
        try:
            views = await sdk.list_runs(session_id)
        except InvalidSessionId as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_session_id",
                str(exc),
            ) from exc
        return {
            "session_id": session_id,
            "runs": [v.to_record() for v in views],
        }

    @app.post(
        "/v2/runs/{run_id}/resume",
        dependencies=[Depends(verify_api_key)],
    )
    async def resume_run_v2(
        run_id: str,
        req: RunResumeRequest,
        request: Request,
        sdk: AgentClient = Depends(get_client),
    ):
        tool_ctx = resolve_identity(
            request,
            req.user_id,
        )
        budget = _to_run_budget(req.budget)

        if req.stream:
            try:
                view = await sdk.get_run(run_id)
            except RunNotFoundClientError as exc:
                raise _http_error(
                    status.HTTP_404_NOT_FOUND,
                    "run_not_found",
                    str(exc),
                ) from exc
            if not view.is_waiting or view.wait is None:
                raise _http_error(
                    status.HTTP_409_CONFLICT,
                    "wait_mismatch",
                    f"运行 {run_id} 当前处于 {view.phase.value}，无法唤醒",
                )
            if view.wait.kind is WaitKind.APPROVAL:
                return _sse_stream(
                    sdk.agent.resume_run(
                        run_id,
                        approve=req.approve,
                        decisions=req.decisions,
                        user_id=tool_ctx.user_id,
                        tool_ctx=tool_ctx,
                        budget=budget,
                    )
                )

            async def _replay_events() -> AsyncIterator[AgentEvent]:
                handle = await sdk.resume(
                    run_id,
                    approve=req.approve,
                    decisions=req.decisions,
                    user_input=req.user_input,
                    input_data=req.input_data,
                    signal_key=req.signal_key,
                    signal_data=req.signal_data,
                    user_id=tool_ctx.user_id,
                    tool_ctx=tool_ctx,
                    budget=budget,
                )
                for ev in handle.events:
                    yield ev

            return _sse_stream(_replay_events())

        try:
            handle = await sdk.resume(
                run_id,
                approve=req.approve,
                decisions=req.decisions,
                user_input=req.user_input,
                input_data=req.input_data,
                signal_key=req.signal_key,
                signal_data=req.signal_data,
                user_id=tool_ctx.user_id,
                tool_ctx=tool_ctx,
                budget=budget,
            )
            view = await handle.status()
        except InvalidRunIdError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_run_id",
                str(exc),
            ) from exc
        except InvalidPhaseTransitionError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "invalid_phase_transition",
                str(exc),
            ) from exc
        except RunNotFoundClientError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "run_not_found",
                str(exc),
            ) from exc
        except (WaitMismatchError, RunAlreadyActiveError) as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "wait_mismatch",
                str(exc),
            ) from exc
        except DataPolicyViolationError as exc:
            raise _http_error(
                status.HTTP_403_FORBIDDEN,
                "data_policy_blocked",
                str(exc),
            ) from exc
        return view.to_record()

    @app.post(
        "/v2/runs/{run_id}/input",
        dependencies=[Depends(verify_api_key)],
    )
    async def provide_run_input(
        run_id: str,
        req: RunUserInputRequest,
        request: Request,
        sdk: AgentClient = Depends(get_client),
    ) -> dict:
        try:
            current = await sdk.get_run(run_id)
        except InvalidRunIdError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_run_id",
                str(exc),
            ) from exc
        except InvalidPhaseTransitionError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "invalid_phase_transition",
                str(exc),
            ) from exc
        except RunNotFoundClientError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "run_not_found",
                str(exc),
            ) from exc
        if not current.is_waiting or current.wait is None or current.wait.kind is not WaitKind.USER_INPUT:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "wait_mismatch",
                f"运行 {run_id} 当前不处于 USER_INPUT 等待状态",
            )
        tool_ctx = resolve_identity(
            request,
            req.user_id,
        )
        try:
            handle = await sdk.resume(
                run_id,
                user_input=req.user_input,
                input_data=req.input_data,
                user_id=tool_ctx.user_id,
                tool_ctx=tool_ctx,
                budget=_to_run_budget(req.budget),
            )
            view = await handle.status()
        except (WaitMismatchError, RunAlreadyActiveError) as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "wait_mismatch",
                str(exc),
            ) from exc
        return view.to_record()

    @app.post(
        "/v2/runs/{run_id}/signal",
        dependencies=[Depends(verify_api_key)],
    )
    async def deliver_run_signal(
        run_id: str,
        req: RunSignalRequest,
        request: Request,
        sdk: AgentClient = Depends(get_client),
    ) -> dict:
        try:
            current = await sdk.get_run(run_id)
        except InvalidRunIdError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_run_id",
                str(exc),
            ) from exc
        except InvalidPhaseTransitionError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "invalid_phase_transition",
                str(exc),
            ) from exc
        except RunNotFoundClientError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "run_not_found",
                str(exc),
            ) from exc
        if not current.is_waiting or current.wait is None or current.wait.kind is not WaitKind.EXTERNAL_SIGNAL:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "wait_mismatch",
                f"运行 {run_id} 当前不处于 EXTERNAL_SIGNAL 等待状态",
            )
        tool_ctx = resolve_identity(
            request,
            req.user_id,
        )
        try:
            handle = await sdk.resume(
                run_id,
                signal_key=req.signal_key,
                signal_data=req.signal_data,
                user_id=tool_ctx.user_id,
                tool_ctx=tool_ctx,
                budget=_to_run_budget(req.budget),
            )
            view = await handle.status()
        except (WaitMismatchError, RunAlreadyActiveError) as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "wait_mismatch",
                str(exc),
            ) from exc
        return view.to_record()

    @app.post(
        "/v2/runs/{run_id}/cancel",
        dependencies=[Depends(verify_api_key)],
    )
    async def cancel_run_v2(
        run_id: str,
        req: RunCancelRequest | None = None,
        sdk: AgentClient = Depends(get_client),
    ) -> dict:
        reason = req.reason if req is not None else "cancelled"
        try:
            view = await sdk.cancel(
                run_id,
                reason=reason,
            )
        except InvalidRunIdError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_run_id",
                str(exc),
            ) from exc
        except InvalidPhaseTransitionError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "invalid_phase_transition",
                str(exc),
            ) from exc
        except RunNotFoundClientError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "run_not_found",
                str(exc),
            ) from exc
        return view.to_record()

    @app.post("/v2/webhooks/{trigger_id}")
    async def receive_webhook(
        trigger_id: str,
        request: Request,
    ) -> dict:
        router: WebhookTriggerRouter | None = getattr(
            request.app.state,
            "webhook_router",
            None,
        )
        if router is None:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "webhook_router_not_configured",
                "服务未启用 Webhook 事件路由",
            )
        raw_body = await request.body()
        try:
            result = await router.handle_event(
                trigger_id,
                raw_body=raw_body,
                headers=dict(request.headers),
            )
        except WebhookNotFoundError as exc:
            raise _http_error(
                status.HTTP_404_NOT_FOUND,
                "webhook_not_found",
                str(exc),
            ) from exc
        except WebhookAuthError as exc:
            raise _http_error(
                exc.status_code,
                exc.code,
                str(exc),
            ) from exc
        except WaitMismatchError as exc:
            raise _http_error(
                status.HTTP_409_CONFLICT,
                "wait_mismatch",
                str(exc),
            ) from exc
        except ValueError as exc:
            raise _http_error(
                status.HTTP_400_BAD_REQUEST,
                "invalid_webhook_payload",
                str(exc),
            ) from exc
        return result.to_record()

    return app


app = create_app()