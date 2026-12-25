"""A2A（Agent-to-Agent）远程代理协议适配：AgentCard、传输抽象、脱敏外发与跨服务 Trace 透传。"""
from __future__ import annotations

import copy
import hashlib
import hmac
import inspect
import json
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from agent.agent_spec import AgentSpec, compute_config_hash
from agent.data_policy import (
    DataEgressPolicy,
    DataPurpose,
    EgressContext,
    RuleBasedDataPolicy,
)
from agent.observability.tracer import (
    Trace,
    Tracer,
    activate_trace,
    current_trace,
    deactivate_trace,
    span,
)
from agent.run_control import (
    CancellationToken,
    RunCancelledError,
    RunDeadlineExceededError,
)
from agent.run_state import RunRecord
from agent.run_wait import WaitKind, WaitMismatchError, get_pending_wait
from agent.tools.base import RiskLevel, ToolContext
from agent.workflow import (
    StepError,
    StepExecutionRecord,
    StepResult,
    StepStatus,
    Workflow,
    WorkflowContext,
    WorkflowResult,
    WorkflowRunner,
)

AGENT_CARD_VERSION = 1


class A2AError(RuntimeError):
    """A2A 协议通信、发现或远端调用失败时抛出。"""

    def __init__(
        self,
        message: str,
        *,
        code: str = "a2a_error",
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.retryable = retryable
        self.details = dict(details or {})
        super().__init__(message)


class A2ATaskStatus(str, Enum):
    """远端 A2A 任务执行状态。"""

    SUBMITTED = "SUBMITTED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"

    @property
    def is_terminal(self) -> bool:
        return self in (
            A2ATaskStatus.SUCCEEDED,
            A2ATaskStatus.FAILED,
            A2ATaskStatus.CANCELLED,
        )


def _clean_non_empty(
    value: Any,
    field_name: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 必须是非空字符串")
    return value.strip()


def _clean_str_set(
    items: Iterable[str] | None,
    field_name: str,
) -> frozenset[str]:
    if items is None:
        return frozenset()
    if isinstance(items, (str, bytes)):
        raise ValueError(f"{field_name} 必须是字符串集合或序列，不能传单个字符串")
    out: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} 包含无效元素: {item!r}")
        out.add(item.strip())
    return frozenset(out)


def _clean_json_dict(
    value: Any,
    field_name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} 必须是字典对象")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 包含不可严格 JSON 编码的值: {exc}") from exc
    return json.loads(encoded)


@dataclass(frozen=True)
class TracePropagationContext:
    """跨服务追踪透传载体（兼容自定义头与 W3C traceparent 格式）。"""

    trace_id: str
    parent_span_id: str | None = None
    baggage: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "trace_id",
            _clean_non_empty(
                self.trace_id,
                "trace_id",
            ),
        )
        clean_baggage = {
            str(k): str(v)
            for k, v in (self.baggage or {}).items()
            if str(k).strip()
        }
        object.__setattr__(self, "baggage", clean_baggage)

    def to_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "X-Trace-Id": self.trace_id,
        }
        if self.parent_span_id:
            headers["X-Parent-Span-Id"] = self.parent_span_id
        span_part = (self.parent_span_id or "0" * 16)[:16].ljust(16, "0")
        trace_part = self.trace_id[:32].ljust(32, "0")
        headers["traceparent"] = f"00-{trace_part}-{span_part}-01"
        if self.baggage:
            headers["X-Trace-Baggage"] = json.dumps(
                self.baggage,
                ensure_ascii=False,
                sort_keys=True,
            )
        return headers

    def to_record(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "baggage": dict(self.baggage),
        }

    @classmethod
    def from_headers(cls, headers: dict[str, str] | None) -> TracePropagationContext | None:
        if not headers:
            return None
        lowered = {k.lower(): v for k, v in headers.items()}
        trace_id = lowered.get("x-trace-id", "").strip()
        parent_span_id = lowered.get("x-parent-span-id", "").strip() or None
        if not trace_id and "traceparent" in lowered:
            parts = lowered["traceparent"].strip().split("-")
            if len(parts) >= 3 and parts[1]:
                trace_id = parts[1]
                parent_span_id = parent_span_id or parts[2]
        if not trace_id:
            return None
        baggage: dict[str, str] = {}
        raw_baggage = lowered.get("x-trace-baggage")
        if raw_baggage:
            try:
                parsed = json.loads(raw_baggage)
                if isinstance(parsed, dict):
                    baggage = {str(k): str(v) for k, v in parsed.items()}
            except ValueError:
                pass
        return cls(
            trace_id=trace_id,
            parent_span_id=parent_span_id,
            baggage=baggage,
        )

    @classmethod
    def from_record(cls, raw: dict[str, Any] | None) -> TracePropagationContext | None:
        if not isinstance(raw, dict) or not raw.get("trace_id"):
            return None
        return cls(
            trace_id=str(raw["trace_id"]),
            parent_span_id=str(raw["parent_span_id"]) if raw.get("parent_span_id") else None,
            baggage=dict(raw.get("baggage") or {}),
        )


@dataclass(frozen=True)
class AgentCard:
    """远程 Agent 名片：声明身份、版本、输入输出契约、能力集与接入端点（不含密钥）。"""

    agent_id: str
    version: str
    endpoint: str
    name: str = ""
    description: str = ""
    input_schema: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    capabilities: frozenset[str] = field(default_factory=frozenset)
    auth_scheme: str = "none"
    max_risk_level: RiskLevel = RiskLevel.READ_ONLY
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = AGENT_CARD_VERSION

    def __post_init__(self) -> None:
        aid = _clean_non_empty(self.agent_id, "agent_id")
        ver = _clean_non_empty(self.version, "version")
        ep = _clean_non_empty(self.endpoint, "endpoint")
        name = self.name.strip() if isinstance(self.name, str) and self.name.strip() else aid
        desc = self.description.strip() if isinstance(self.description, str) else ""
        in_schema = (
            None
            if self.input_schema is None
            else _clean_json_dict(self.input_schema, "input_schema")
        )
        out_schema = (
            None
            if self.output_schema is None
            else _clean_json_dict(self.output_schema, "output_schema")
        )
        caps = _clean_str_set(self.capabilities, "capabilities")
        auth = _clean_non_empty(self.auth_scheme, "auth_scheme").lower()
        if auth not in {"none", "bearer", "hmac_sha256", "api_key"}:
            raise ValueError(f"不支持的 auth_scheme: {auth!r}")
        risk = self.max_risk_level
        if not isinstance(risk, RiskLevel):
            risk = RiskLevel(risk)
        meta = _clean_json_dict(self.metadata, "metadata")
        if self.schema_version != AGENT_CARD_VERSION:
            raise ValueError(f"不支持的 AgentCard schema_version: {self.schema_version}")

        object.__setattr__(self, "agent_id", aid)
        object.__setattr__(self, "version", ver)
        object.__setattr__(self, "endpoint", ep)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "description", desc)
        object.__setattr__(self, "input_schema", in_schema)
        object.__setattr__(self, "output_schema", out_schema)
        object.__setattr__(self, "capabilities", caps)
        object.__setattr__(self, "auth_scheme", auth)
        object.__setattr__(self, "max_risk_level", risk)
        object.__setattr__(self, "metadata", meta)

    def to_record(self, *, include_hash: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "agent_id": self.agent_id,
            "version": self.version,
            "name": self.name,
            "description": self.description,
            "endpoint": self.endpoint,
            "input_schema": copy.deepcopy(self.input_schema),
            "output_schema": copy.deepcopy(self.output_schema),
            "capabilities": sorted(self.capabilities),
            "auth_scheme": self.auth_scheme,
            "max_risk_level": self.max_risk_level.value,
            "metadata": copy.deepcopy(self.metadata),
        }
        if include_hash:
            payload["config_hash"] = compute_config_hash(payload)
        return payload

    @property
    def config_hash(self) -> str:
        return compute_config_hash(self.to_record(include_hash=False))

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> AgentCard:
        if not isinstance(raw, dict):
            raise ValueError("AgentCard 记录必须是字典对象")
        declared_hash = raw.get("config_hash")
        card = cls(
            schema_version=raw.get("schema_version", AGENT_CARD_VERSION),
            agent_id=raw.get("agent_id", ""),
            version=raw.get("version", ""),
            name=raw.get("name", ""),
            description=raw.get("description", ""),
            endpoint=raw.get("endpoint", ""),
            input_schema=raw.get("input_schema"),
            output_schema=raw.get("output_schema"),
            capabilities=raw.get("capabilities") or (),
            auth_scheme=raw.get("auth_scheme", "none"),
            max_risk_level=raw.get("max_risk_level", RiskLevel.READ_ONLY),
            metadata=raw.get("metadata") or {},
        )
        if declared_hash is not None and declared_hash != card.config_hash:
            raise ValueError(
                f"AgentCard 指纹校验失败: 声明 {declared_hash!r}，实际 {card.config_hash!r}"
            )
        return card

    @classmethod
    def from_agent_spec(
        cls,
        spec: AgentSpec,
        *,
        endpoint: str,
        capabilities: Iterable[str] = (),
        auth_scheme: str = "none",
    ) -> AgentCard:
        merged_caps = set(spec.required_capabilities) | set(capabilities)
        return cls(
            agent_id=spec.agent_id,
            version=spec.version,
            name=spec.name,
            description=spec.description,
            endpoint=endpoint,
            input_schema=spec.input_schema,
            output_schema=spec.output_schema,
            capabilities=frozenset(merged_caps),
            auth_scheme=auth_scheme,
            max_risk_level=spec.max_risk_level or RiskLevel.READ_ONLY,
            metadata={
                **spec.metadata,
                "spec_config_hash": spec.config_hash,
            },
        )


class AgentCardRegistry:
    """本地缓存的远程 AgentCard 目录（支持版本查询与能力筛选）。"""

    def __init__(self) -> None:
        self._cards: dict[tuple[str, str], AgentCard] = {}
        self._versions: dict[str, list[str]] = {}

    def register(self, card: AgentCard) -> AgentCard:
        key = (card.agent_id, card.version)
        existing = self._cards.get(key)
        if existing is not None:
            if existing.config_hash == card.config_hash:
                return existing
            raise A2AError(
                f"AgentCard {card.agent_id}@{card.version} 配置冲突",
                code="agent_card_conflict",
            )
        self._cards[key] = card
        self._versions.setdefault(card.agent_id, []).append(card.version)
        return card

    def get(
        self,
        agent_id: str,
        version: str | None = None,
    ) -> AgentCard:
        versions = self._versions.get(agent_id)
        if not versions:
            raise A2AError(
                f"未找到远程 AgentCard: {agent_id}",
                code="agent_card_not_found",
            )
        target = versions[-1] if version is None else version
        card = self._cards.get((agent_id, target))
        if card is None:
            raise A2AError(
                f"未找到远程 AgentCard: {agent_id}@{target}",
                code="agent_card_not_found",
            )
        return card

    def find_by_capability(self, capability: str) -> list[AgentCard]:
        return [
            self._cards[(aid, versions[-1])]
            for aid, versions in sorted(self._versions.items())
            if capability in self._cards[(aid, versions[-1])].capabilities
        ]

    def list_cards(self) -> list[AgentCard]:
        return [
            self._cards[(aid, ver)]
            for aid in sorted(self._versions)
            for ver in self._versions[aid]
        ]


@dataclass(frozen=True)
class A2ATaskRequest:
    """发送给远程 Agent 的标准化委托任务报文。"""

    agent_id: str
    input_payload: dict[str, Any]
    task_id: str = field(default_factory=lambda: f"a2a_{uuid.uuid4().hex[:16]}")
    agent_version: str = ""
    session_id: str = "default"
    user_id: str = "default"
    tenant_id: str = "default"
    async_mode: bool = False
    callback_url: str | None = None
    trace_context: TracePropagationContext | None = None
    delegation: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "tenant_id": self.tenant_id,
            "input_payload": copy.deepcopy(self.input_payload),
            "async_mode": self.async_mode,
            "callback_url": self.callback_url,
            "trace_context": (
                self.trace_context.to_record()
                if self.trace_context is not None
                else None
            ),
            "delegation": copy.deepcopy(self.delegation),
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> A2ATaskRequest:
        return cls(
            task_id=str(raw.get("task_id") or f"a2a_{uuid.uuid4().hex[:16]}"),
            agent_id=str(raw["agent_id"]),
            agent_version=str(raw.get("agent_version") or ""),
            session_id=str(raw.get("session_id") or "default"),
            user_id=str(raw.get("user_id") or "default"),
            tenant_id=str(raw.get("tenant_id") or "default"),
            input_payload=dict(raw.get("input_payload") or {}),
            async_mode=bool(raw.get("async_mode", False)),
            callback_url=raw.get("callback_url"),
            trace_context=TracePropagationContext.from_record(raw.get("trace_context")),
            delegation=dict(raw["delegation"]) if isinstance(raw.get("delegation"), dict) else None,
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True)
class A2ATaskResponse:
    """远程 Agent 返回的标准化任务回执/结果。"""

    task_id: str
    agent_id: str
    status: A2ATaskStatus
    agent_version: str = ""
    output: Any = None
    text: str = ""
    error_code: str | None = None
    error_message: str | None = None
    trace_id: str | None = None
    child_run_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is A2ATaskStatus.SUCCEEDED

    def to_record(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "status": self.status.value,
            "output": copy.deepcopy(self.output),
            "text": self.text,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "trace_id": self.trace_id,
            "child_run_id": self.child_run_id,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> A2ATaskResponse:
        return cls(
            task_id=str(raw["task_id"]),
            agent_id=str(raw.get("agent_id") or ""),
            agent_version=str(raw.get("agent_version") or ""),
            status=A2ATaskStatus(raw["status"]),
            output=copy.deepcopy(raw.get("output")),
            text=str(raw.get("text") or ""),
            error_code=raw.get("error_code"),
            error_message=raw.get("error_message"),
            trace_id=raw.get("trace_id"),
            child_run_id=raw.get("child_run_id"),
            metadata=dict(raw.get("metadata") or {}),
        )


@runtime_checkable
class A2ATransport(Protocol):
    """A2A 底层传输协议抽象（可插拔 HTTP / 内存仿真）。"""

    async def fetch_card(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> AgentCard:
        """从远端端点拉取 AgentCard。"""

    async def submit_task(
        self,
        card: AgentCard,
        request: A2ATaskRequest,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        """向远端提交任务（同步直接返回终态或异步返回 SUBMITTED/RUNNING）。"""

    async def get_task_status(
        self,
        card: AgentCard,
        task_id: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        """查询远端异步任务当前状态。"""

    async def cancel_task(
        self,
        card: AgentCard,
        task_id: str,
        *,
        reason: str = "cancelled",
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        """请求远端取消正在执行的任务。"""


class HttpA2ATransport:
    """基于 httpx 的标准 HTTP A2A 传输实现（延迟导入 httpx，无强依赖）。"""

    def __init__(
        self,
        *,
        default_timeout: float = 30.0,
        card_path: str = "/.well-known/agent.json",
        tasks_path: str = "/a2a/tasks",
    ) -> None:
        self.default_timeout = default_timeout
        self.card_path = card_path
        self.tasks_path = tasks_path

    def _require_httpx(self) -> Any:
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise A2AError(
                "HttpA2ATransport 需要安装可选依赖 httpx",
                code="missing_dependency",
            ) from exc
        return httpx

    async def fetch_card(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> AgentCard:
        httpx = self._require_httpx()
        url = endpoint.rstrip("/") + self.card_path
        try:
            async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as cli:
                resp = await cli.get(url, headers=headers or {})
                resp.raise_for_status()
                return AgentCard.from_record(resp.json())
        except Exception as exc:
            raise A2AError(
                f"拉取远端 AgentCard 失败({url}): {exc}",
                code="a2a_discovery_failed",
                retryable=True,
            ) from exc

    async def submit_task(
        self,
        card: AgentCard,
        request: A2ATaskRequest,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        httpx = self._require_httpx()
        url = card.endpoint.rstrip("/") + self.tasks_path
        try:
            async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as cli:
                resp = await cli.post(
                    url,
                    json=request.to_record(),
                    headers=headers or {},
                )
                resp.raise_for_status()
                return A2ATaskResponse.from_record(resp.json())
        except Exception as exc:
            raise A2AError(
                f"提交远端 A2A 任务失败({url}): {exc}",
                code="a2a_submit_failed",
                retryable=True,
            ) from exc

    async def get_task_status(
        self,
        card: AgentCard,
        task_id: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        httpx = self._require_httpx()
        url = f"{card.endpoint.rstrip('/')}{self.tasks_path}/{task_id}"
        try:
            async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as cli:
                resp = await cli.get(url, headers=headers or {})
                resp.raise_for_status()
                return A2ATaskResponse.from_record(resp.json())
        except Exception as exc:
            raise A2AError(
                f"查询远端 A2A 任务状态失败({url}): {exc}",
                code="a2a_poll_failed",
                retryable=True,
            ) from exc

    async def cancel_task(
        self,
        card: AgentCard,
        task_id: str,
        *,
        reason: str = "cancelled",
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        httpx = self._require_httpx()
        url = f"{card.endpoint.rstrip('/')}{self.tasks_path}/{task_id}/cancel"
        try:
            async with httpx.AsyncClient(timeout=timeout or self.default_timeout) as cli:
                resp = await cli.post(
                    url,
                    json={"reason": reason},
                    headers=headers or {},
                )
                resp.raise_for_status()
                return A2ATaskResponse.from_record(resp.json())
        except Exception as exc:
            raise A2AError(
                f"取消远端 A2A 任务失败({url}): {exc}",
                code="a2a_cancel_failed",
                retryable=True,
            ) from exc


RemoteTaskHandler = Callable[
    [A2ATaskRequest, dict[str, str]],
    Any | Awaitable[Any],
]


class MockRemoteAgentServer:
    """确定性离线远端 Agent 服务端仿真器（带独立 Tracer、任务台账与取消记录）。"""

    def __init__(
        self,
        card: AgentCard,
        handler: RemoteTaskHandler,
        *,
        tracer: Tracer | None = None,
        async_defer: bool = False,
        expected_auth_header: str | None = None,
    ) -> None:
        self.card = card
        self.handler = handler
        self.tracer = tracer or Tracer()
        self.async_defer = async_defer
        self.expected_auth_header = expected_auth_header
        self.tasks: dict[str, A2ATaskResponse] = {}
        self.received_requests: list[tuple[A2ATaskRequest, dict[str, str]]] = []
        self.cancelled_tasks: list[tuple[str, str]] = []

    def _check_auth(self, headers: dict[str, str]) -> None:
        if self.expected_auth_header is None:
            return
        lowered = {k.lower(): v for k, v in headers.items()}
        actual = lowered.get("authorization", "")
        if actual != self.expected_auth_header:
            raise A2AError(
                f"远端 Agent '{self.card.agent_id}' 鉴权失败",
                code="a2a_unauthorized",
                retryable=False,
            )

    async def handle_submit(
        self,
        request: A2ATaskRequest,
        headers: dict[str, str] | None = None,
    ) -> A2ATaskResponse:
        hdrs = dict(headers or {})
        self._check_auth(hdrs)
        self.received_requests.append((request, hdrs))

        propagated = request.trace_context or TracePropagationContext.from_headers(hdrs)
        child_run_id = f"remote_run_{uuid.uuid4().hex[:12]}"
        remote_trace = self.tracer.start_trace(
            f"remote_agent.{self.card.agent_id}",
            session_id=request.session_id,
            user_id=request.user_id,
            input=request.input_payload,
        )
        if propagated is not None:
            remote_trace.trace_id = propagated.trace_id
            remote_trace.attributes["parent_span_id"] = propagated.parent_span_id
            if propagated.baggage:
                remote_trace.attributes["baggage"] = dict(propagated.baggage)
        remote_trace.attributes["remote_agent_id"] = self.card.agent_id
        remote_trace.attributes["remote_task_id"] = request.task_id
        remote_trace.attributes["child_run_id"] = child_run_id

        tokens = activate_trace(remote_trace)
        err_msg: str | None = None
        try:
            with span(
                "remote_agent_exec",
                self.card.agent_id,
                task_id=request.task_id,
                parent_span_id=propagated.parent_span_id if propagated else None,
            ) as sp:
                if request.async_mode and self.async_defer:
                    pending = A2ATaskResponse(
                        task_id=request.task_id,
                        agent_id=self.card.agent_id,
                        agent_version=self.card.version,
                        status=A2ATaskStatus.RUNNING,
                        trace_id=remote_trace.trace_id,
                        child_run_id=child_run_id,
                        metadata={"async_deferred": True},
                    )
                    self.tasks[request.task_id] = pending
                    sp.update(status="running_deferred")
                    return pending

                raw = self.handler(request, hdrs)
                if inspect.isawaitable(raw):
                    raw = await raw
                if isinstance(raw, A2ATaskResponse):
                    resp = A2ATaskResponse(
                        task_id=raw.task_id or request.task_id,
                        agent_id=raw.agent_id or self.card.agent_id,
                        agent_version=raw.agent_version or self.card.version,
                        status=raw.status,
                        output=raw.output,
                        text=raw.text,
                        error_code=raw.error_code,
                        error_message=raw.error_message,
                        trace_id=raw.trace_id or remote_trace.trace_id,
                        child_run_id=raw.child_run_id or child_run_id,
                        metadata=dict(raw.metadata),
                    )
                else:
                    text = raw if isinstance(raw, str) else (
                        str(raw.get("text"))
                        if isinstance(raw, dict) and isinstance(raw.get("text"), str)
                        else json.dumps(raw, ensure_ascii=False, default=str)
                    )
                    resp = A2ATaskResponse(
                        task_id=request.task_id,
                        agent_id=self.card.agent_id,
                        agent_version=self.card.version,
                        status=A2ATaskStatus.SUCCEEDED,
                        output=raw,
                        text=text,
                        trace_id=remote_trace.trace_id,
                        child_run_id=child_run_id,
                    )
                self.tasks[request.task_id] = resp
                sp.update(status=resp.status.value)
                return resp
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            failed = A2ATaskResponse(
                task_id=request.task_id,
                agent_id=self.card.agent_id,
                agent_version=self.card.version,
                status=A2ATaskStatus.FAILED,
                error_code=getattr(exc, "code", "remote_agent_error"),
                error_message=err_msg,
                trace_id=remote_trace.trace_id,
                child_run_id=child_run_id,
            )
            self.tasks[request.task_id] = failed
            return failed
        finally:
            self.tracer.finish_trace(remote_trace, error=err_msg)
            deactivate_trace(tokens)

    def complete_deferred_task(
        self,
        task_id: str,
        *,
        output: Any = None,
        text: str = "",
        status: A2ATaskStatus = A2ATaskStatus.SUCCEEDED,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> A2ATaskResponse:
        existing = self.tasks.get(task_id)
        if existing is None:
            raise A2AError(f"未知远端任务: {task_id}", code="a2a_task_not_found")
        if existing.status is A2ATaskStatus.CANCELLED:
            return existing
        done = A2ATaskResponse(
            task_id=task_id,
            agent_id=self.card.agent_id,
            agent_version=self.card.version,
            status=status,
            output=output,
            text=text or (output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)),
            error_code=error_code,
            error_message=error_message,
            trace_id=existing.trace_id,
            child_run_id=existing.child_run_id,
            metadata=dict(existing.metadata),
        )
        self.tasks[task_id] = done
        return done

    async def handle_get_status(
        self,
        task_id: str,
        headers: dict[str, str] | None = None,
    ) -> A2ATaskResponse:
        self._check_auth(dict(headers or {}))
        resp = self.tasks.get(task_id)
        if resp is None:
            raise A2AError(f"未知远端任务: {task_id}", code="a2a_task_not_found")
        return resp

    async def handle_cancel(
        self,
        task_id: str,
        *,
        reason: str = "cancelled",
        headers: dict[str, str] | None = None,
    ) -> A2ATaskResponse:
        self._check_auth(dict(headers or {}))
        self.cancelled_tasks.append((task_id, reason))
        existing = self.tasks.get(task_id)
        cancelled = A2ATaskResponse(
            task_id=task_id,
            agent_id=self.card.agent_id,
            agent_version=self.card.version,
            status=A2ATaskStatus.CANCELLED,
            error_code="cancelled",
            error_message=reason,
            trace_id=existing.trace_id if existing else None,
            child_run_id=existing.child_run_id if existing else None,
        )
        self.tasks[task_id] = cancelled
        return cancelled


class InMemoryA2ATransport:
    """多服务离线仿真传输器：按 endpoint 路由到已注册的 MockRemoteAgentServer。"""

    def __init__(self) -> None:
        self._servers: dict[str, MockRemoteAgentServer] = {}

    def register_server(self, server: MockRemoteAgentServer) -> None:
        self._servers[server.card.endpoint.rstrip("/")] = server

    def _resolve(self, endpoint: str) -> MockRemoteAgentServer:
        server = self._servers.get(endpoint.rstrip("/"))
        if server is None:
            raise A2AError(
                f"未注册的离线 A2A 端点: {endpoint}",
                code="a2a_endpoint_not_found",
                retryable=False,
            )
        return server

    async def fetch_card(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> AgentCard:
        server = self._resolve(endpoint)
        return server.card

    async def submit_task(
        self,
        card: AgentCard,
        request: A2ATaskRequest,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        server = self._resolve(card.endpoint)
        return await server.handle_submit(request, headers=headers)

    async def get_task_status(
        self,
        card: AgentCard,
        task_id: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        server = self._resolve(card.endpoint)
        return await server.handle_get_status(task_id, headers=headers)

    async def cancel_task(
        self,
        card: AgentCard,
        task_id: str,
        *,
        reason: str = "cancelled",
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        server = self._resolve(card.endpoint)
        return await server.handle_cancel(task_id, reason=reason, headers=headers)


class RemoteAgentClient:
    """远程 A2A 代理客户端：统一处理发现、外发脱敏、凭证头注入与跨服务 Trace 透传。"""

    def __init__(
        self,
        transport: A2ATransport,
        *,
        data_policy: DataEgressPolicy | None = None,
        registry: AgentCardRegistry | None = None,
        auth_header_provider: Callable[[AgentCard], dict[str, str]] | None = None,
    ) -> None:
        self.transport = transport
        self.data_policy: DataEgressPolicy = (
            data_policy if data_policy is not None else RuleBasedDataPolicy.default_safe()
        )
        self.registry = registry or AgentCardRegistry()
        self.auth_header_provider = auth_header_provider

    def _build_headers(
        self,
        card: AgentCard,
        trace_ctx: TracePropagationContext | None,
    ) -> dict[str, str]:
        headers: dict[str, str] = {}
        if trace_ctx is not None:
            headers.update(trace_ctx.to_headers())
        if self.auth_header_provider is not None:
            headers.update(self.auth_header_provider(card))
        return headers

    async def discover(
        self,
        endpoint: str,
        *,
        timeout: float | None = None,
    ) -> AgentCard:
        card = await self.transport.fetch_card(
            endpoint,
            timeout=timeout,
        )
        self.registry.register(card)
        return card

    async def invoke(
        self,
        card: AgentCard,
        input_payload: dict[str, Any],
        *,
        session_id: str = "default",
        user_id: str = "default",
        tenant_id: str = "default",
        async_mode: bool = False,
        callback_url: str | None = None,
        timeout: float | None = None,
        delegation: dict[str, Any] | None = None,
        delegation_ctx: Any | None = None,
        metadata: dict[str, Any] | None = None,
        token: CancellationToken | None = None,
    ) -> A2ATaskResponse:
        if token is not None:
            token.check()

        resolved_delegation = delegation
        if delegation_ctx is not None:
            child_del = delegation_ctx.derive_child(card.agent_id)
            resolved_delegation = child_del.to_record()

        # 外发报文强制走 DataEgressPolicy
        egress = self.data_policy.enforce(
            input_payload,
            EgressContext(
                recipient=f"a2a:{card.agent_id}",
                purpose=DataPurpose.TOOL_CALL,
                tenant_id=tenant_id,
                user_id=user_id,
            ),
        )
        safe_payload = (
            egress.payload
            if isinstance(egress.payload, dict)
            else {"value": egress.payload}
        )

        with span(
            "a2a_call",
            f"{card.agent_id}@{card.version}",
            remote_agent_id=card.agent_id,
            remote_endpoint=card.endpoint,
            async_mode=async_mode,
            redacted_fields=list(egress.redacted_fields),
        ) as sp:
            active_trace = current_trace()
            trace_id = (
                active_trace.trace_id
                if active_trace is not None
                else sp.trace_id
            )
            trace_ctx = (
                TracePropagationContext(
                    trace_id=trace_id,
                    parent_span_id=sp.span_id,
                    baggage={"caller_tenant": tenant_id},
                )
                if trace_id and trace_id != "-"
                else None
            )
            req = A2ATaskRequest(
                agent_id=card.agent_id,
                agent_version=card.version,
                session_id=session_id,
                user_id=user_id,
                tenant_id=tenant_id,
                input_payload=safe_payload,
                async_mode=async_mode,
                callback_url=callback_url,
                trace_context=trace_ctx,
                delegation=resolved_delegation,
                metadata=dict(metadata or {}),
            )
            headers = self._build_headers(card, trace_ctx)
            resp = await self.transport.submit_task(
                card,
                req,
                headers=headers,
                timeout=timeout,
            )
            sp.update(
                remote_task_id=resp.task_id,
                remote_status=resp.status.value,
                child_run_id=resp.child_run_id,
            )
            return resp

    async def get_status(
        self,
        card: AgentCard,
        task_id: str,
        *,
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        headers = self._build_headers(card, None)
        return await self.transport.get_task_status(
            card,
            task_id,
            headers=headers,
            timeout=timeout,
        )

    async def cancel(
        self,
        card: AgentCard,
        task_id: str,
        *,
        reason: str = "cancelled",
        timeout: float | None = None,
    ) -> A2ATaskResponse:
        headers = self._build_headers(card, None)
        return await self.transport.cancel_task(
            card,
            task_id,
            reason=reason,
            headers=headers,
            timeout=timeout,
        )


class RemoteAgentStep:
    """将远程 A2A Agent 封装为标准 16.5 WorkflowStep，可直接嵌入任意 Workflow。"""

    kind: str = "remote_agent"

    def __init__(
        self,
        name: str,
        client: RemoteAgentClient,
        card: AgentCard,
        *,
        input_builder: Callable[[WorkflowContext], dict[str, Any]]
        | dict[str, Any]
        | None = None,
        timeout: float | None = None,
        async_mode: bool = False,
        callback_url: str | None = None,
    ) -> None:
        self.name = _clean_non_empty(name, "RemoteAgentStep.name")
        self.client = client
        self.card = card
        self.input_builder = input_builder
        self.timeout = timeout
        self.async_mode = async_mode
        self.callback_url = callback_url

    async def execute(self, ctx: WorkflowContext) -> StepResult:
        ctx.check_cancelled()
        path = ctx.step_path(self.name)
        started = time.perf_counter()

        # 若为异步回调恢复，直接采用外部信号带回的结果
        if ctx.resume_state and ctx.resume_state.get("signal_data") is not None:
            sig = ctx.resume_state["signal_data"]
            duration_ms = (time.perf_counter() - started) * 1000
            status_val = str(sig.get("status", A2ATaskStatus.SUCCEEDED.value))
            if status_val == A2ATaskStatus.SUCCEEDED.value:
                rec = StepExecutionRecord(
                    step_name=self.name,
                    step_kind=self.kind,
                    path=path,
                    status=StepStatus.SUCCEEDED,
                    run_id=ctx.run_id,
                    child_run_id=sig.get("child_run_id"),
                    duration_ms=duration_ms,
                    metadata={
                        "remote_agent_id": self.card.agent_id,
                        "remote_task_id": sig.get("task_id"),
                        "resumed_from_signal": True,
                    },
                )
                return StepResult.succeeded(
                    sig.get("output"),
                    records=(rec,),
                    child_run_ids=(
                        (sig["child_run_id"],) if sig.get("child_run_id") else ()
                    ),
                )
            err = StepError(
                code=str(sig.get("error_code") or "remote_agent_failed"),
                message=str(sig.get("error_message") or "远端异步任务执行失败"),
                step_name=self.name,
                step_kind=self.kind,
            )
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.FAILED,
                run_id=ctx.run_id,
                child_run_id=sig.get("child_run_id"),
                duration_ms=duration_ms,
                error=err,
            )
            return StepResult.failed(err, records=(rec,))

        if self.input_builder is None:
            payload = dict(ctx.inputs)
        elif callable(self.input_builder):
            payload = dict(self.input_builder(ctx))
        else:
            payload = dict(self.input_builder)

        tenant_id = ctx.tool_ctx.tenant_id if ctx.tool_ctx is not None else "default"
        try:
            resp = await self.client.invoke(
                self.card,
                payload,
                session_id=ctx.session_id,
                user_id=ctx.user_id,
                tenant_id=tenant_id,
                async_mode=self.async_mode,
                callback_url=self.callback_url,
                timeout=self.timeout,
                token=ctx.token,
            )
        except (RunCancelledError, RunDeadlineExceededError):
            raise
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            err = StepError(
                code=getattr(exc, "code", "a2a_call_error"),
                message=str(exc),
                step_name=self.name,
                step_kind=self.kind,
                retryable=bool(getattr(exc, "retryable", False)),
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

        duration_ms = (time.perf_counter() - started) * 1000
        child_ids = (resp.child_run_id,) if resp.child_run_id else ()

        if resp.status in (A2ATaskStatus.SUBMITTED, A2ATaskStatus.RUNNING):
            signal_key = f"a2a:{resp.task_id}"
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.WAITING,
                run_id=ctx.run_id,
                child_run_id=resp.child_run_id,
                duration_ms=duration_ms,
                metadata={
                    "remote_agent_id": self.card.agent_id,
                    "remote_task_id": resp.task_id,
                    "signal_key": signal_key,
                },
            )
            return StepResult.waiting(
                {
                    "wait_kind": WaitKind.EXTERNAL_SIGNAL.value,
                    "signal_key": signal_key,
                    "prompt": f"等待远程 Agent '{self.card.agent_id}' 完成任务 {resp.task_id}",
                    "remote_agent_id": self.card.agent_id,
                    "remote_endpoint": self.card.endpoint,
                    "remote_task_id": resp.task_id,
                    "child_run_id": resp.child_run_id,
                    "step_name": self.name,
                    "step_path": path,
                },
                records=(rec,),
                child_run_ids=child_ids,
            )

        if resp.status is A2ATaskStatus.SUCCEEDED:
            rec = StepExecutionRecord(
                step_name=self.name,
                step_kind=self.kind,
                path=path,
                status=StepStatus.SUCCEEDED,
                run_id=ctx.run_id,
                child_run_id=resp.child_run_id,
                duration_ms=duration_ms,
                metadata={
                    "remote_agent_id": self.card.agent_id,
                    "remote_task_id": resp.task_id,
                    "remote_trace_id": resp.trace_id,
                },
            )
            return StepResult.succeeded(
                resp.output,
                records=(rec,),
                child_run_ids=child_ids,
            )

        err = StepError(
            code=resp.error_code or f"remote_agent_{resp.status.value.lower()}",
            message=resp.error_message or f"远端 Agent 返回状态 {resp.status.value}",
            step_name=self.name,
            step_kind=self.kind,
        )
        rec = StepExecutionRecord(
            step_name=self.name,
            step_kind=self.kind,
            path=path,
            status=StepStatus.FAILED,
            run_id=ctx.run_id,
            child_run_id=resp.child_run_id,
            duration_ms=duration_ms,
            error=err,
        )
        return StepResult.failed(
            err,
            output=resp.output,
            records=(rec,),
            child_run_ids=child_ids,
        )


class A2ACallbackSignatureError(PermissionError):
    """远端 A2A 异步回调签名校验失败时抛出。"""


def _canonical_callback_bytes(
    *,
    run_id: str,
    wait_id: str,
    signal_key: str,
    payload: dict[str, Any],
) -> bytes:
    canonical = json.dumps(
        {
            "run_id": run_id,
            "wait_id": wait_id,
            "signal_key": signal_key,
            "payload": payload,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return canonical.encode("utf-8")


def sign_a2a_callback(
    *,
    run_id: str,
    wait_id: str,
    signal_key: str,
    payload: dict[str, Any],
    secret: str,
) -> str:
    """对远端 A2A 回调信封生成 HMAC-SHA256 签名（前缀 sha256=）。"""
    if not isinstance(secret, str) or not secret:
        raise ValueError("callback secret 不能为空")
    body = _canonical_callback_bytes(
        run_id=run_id,
        wait_id=wait_id,
        signal_key=signal_key,
        payload=payload,
    )
    digest = hmac.new(
        secret.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()
    return f"sha256={digest}"


def verify_a2a_callback(
    *,
    run_id: str,
    wait_id: str,
    signal_key: str,
    payload: dict[str, Any],
    signature: str,
    secret: str,
) -> bool:
    """恒定时间核对远端 A2A 回调 HMAC-SHA256 签名。"""
    if not isinstance(signature, str) or not signature.strip() or not secret:
        return False
    expected = sign_a2a_callback(
        run_id=run_id,
        wait_id=wait_id,
        signal_key=signal_key,
        payload=payload,
        secret=secret,
    )
    return hmac.compare_digest(
        expected,
        signature.strip(),
    )


class A2ACallbackDispatcher:
    """A2A 异步长任务回调调度器：验签唤醒、轮询兜底与父子取消传播。"""

    def __init__(
        self,
        runner: WorkflowRunner,
        *,
        callback_secret: str,
    ) -> None:
        if not isinstance(callback_secret, str) or not callback_secret:
            raise ValueError("callback_secret 不能为空")
        self.runner = runner
        self.callback_secret = callback_secret

    async def handle_callback(
        self,
        workflow: Workflow,
        *,
        run_id: str,
        wait_id: str,
        signal_key: str,
        payload: dict[str, Any],
        signature: str,
        tool_ctx: ToolContext | None = None,
    ) -> WorkflowResult:
        """校验 HMAC 签名及 wait_id/signal_key 后唤醒挂起中的父 Workflow。"""
        if not verify_a2a_callback(
            run_id=run_id,
            wait_id=wait_id,
            signal_key=signal_key,
            payload=payload,
            signature=signature,
            secret=self.callback_secret,
        ):
            raise A2ACallbackSignatureError("A2A 回调签名校验失败")
        return await self.runner.resume_signal(
            workflow,
            run_id,
            signal_key=signal_key,
            data=payload,
            wait_id=wait_id,
            tool_ctx=tool_ctx,
        )

    async def poll_and_resume(
        self,
        workflow: Workflow,
        *,
        run_id: str,
        client: RemoteAgentClient,
        card: AgentCard,
        tool_ctx: ToolContext | None = None,
    ) -> WorkflowResult | None:
        """轮询兜底：若回调丢失，主动查询远端任务状态；已终结则自动唤醒父运行。"""
        rec = await self.runner.run_store.get(run_id)
        wait_rec = get_pending_wait(rec)
        if wait_rec is None or wait_rec.kind is not WaitKind.EXTERNAL_SIGNAL:
            raise WaitMismatchError(f"运行 {run_id} 未处于 EXTERNAL_SIGNAL 等待态")
        signal_key = str(wait_rec.payload.get("signal_key") or "")
        meta = dict(wait_rec.payload.get("metadata") or {})
        remote_task_id = str(meta.get("remote_task_id") or "")
        if not remote_task_id and signal_key.startswith("a2a:"):
            remote_task_id = signal_key[len("a2a:"):]
        if not remote_task_id:
            raise A2AError(
                f"等待记录 {wait_rec.wait_id} 缺少 remote_task_id，无法轮询",
                code="a2a_missing_remote_task_id",
            )
        resp = await client.get_status(card, remote_task_id)
        if not resp.status.is_terminal:
            return None
        return await self.runner.resume_signal(
            workflow,
            run_id,
            signal_key=signal_key,
            data=resp.to_record(),
            wait_id=wait_rec.wait_id,
            tool_ctx=tool_ctx,
        )

    async def cancel_with_propagation(
        self,
        *,
        run_id: str,
        client: RemoteAgentClient,
        card: AgentCard,
        reason: str = "parent_cancelled",
    ) -> tuple[RunRecord, A2ATaskResponse | None]:
        """取消父运行的同时将取消信号同步传播至远端正在执行的 A2A 任务。"""
        rec = await self.runner.run_store.get(run_id)
        wait_rec = get_pending_wait(rec)
        remote_task_id: str | None = None
        if wait_rec is not None and wait_rec.kind is WaitKind.EXTERNAL_SIGNAL:
            meta = dict(wait_rec.payload.get("metadata") or {})
            remote_task_id = meta.get("remote_task_id")
            if not remote_task_id:
                sig = str(wait_rec.payload.get("signal_key") or "")
                if sig.startswith("a2a:"):
                    remote_task_id = sig[len("a2a:"):]
        cancelled_rec = await self.runner.cancel(run_id, reason=reason)
        remote_resp: A2ATaskResponse | None = None
        if remote_task_id:
            remote_resp = await client.cancel(
                card,
                remote_task_id,
                reason=reason,
            )
        return cancelled_rec, remote_resp
