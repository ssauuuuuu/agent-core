"""Webhook 事件接入与防风暴：HMAC/Token 验签、EXTERNAL_SIGNAL 唤醒与冷却窗口去重。"""
from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from agent.execution_policy import RunBudget
from agent.task import TaskRequest
from agent.tools.base import ToolContext
from agent.triggers.scheduler import (
    ServiceAccountContext,
    TriggerValidationError,
    _budget_has_limit,
)

if TYPE_CHECKING:
    from agent.client import AgentClient

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9_\-]+")


class WebhookAuthError(PermissionError):
    """Webhook 鉴权/签名校验失败时抛出（对应 HTTP 401/403）。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 401,
        code: str = "webhook_auth_failed",
    ) -> None:
        self.status_code = status_code
        self.code = code
        super().__init__(message)


class WebhookNotFoundError(KeyError):
    """未注册的 webhook trigger_id。"""


class WebhookAuthMode(str, Enum):
    """Webhook 入站验签/鉴权模式。"""

    HMAC_SHA256 = "hmac_sha256"
    BEARER_TOKEN = "bearer_token"


def compute_webhook_signature(
    raw_body: bytes,
    secret: str,
) -> str:
    """对原始请求体字节计算 HMAC-SHA256 签名（前缀 sha256=）。"""
    if not isinstance(secret, str) or not secret:
        raise ValueError("webhook secret 不能为空")
    digest = hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    return f"sha256={digest}"


def verify_webhook_signature(
    raw_body: bytes,
    signature: str | None,
    secret: str,
) -> bool:
    """恒定时间校验 Webhook HMAC-SHA256 签名。"""
    if not signature or not isinstance(signature, str) or not secret:
        return False
    cleaned = signature.strip()
    expected = compute_webhook_signature(raw_body, secret)
    if cleaned.startswith("sha256="):
        return hmac.compare_digest(expected, cleaned)
    return hmac.compare_digest(expected[len("sha256="):], cleaned)


def _default_idempotency_key(
    payload: dict[str, Any],
    headers: dict[str, str],
) -> str:
    lowered = {k.lower(): v for k, v in headers.items()}
    for h in ("x-idempotency-key", "x-event-id", "x-delivery-id"):
        if lowered.get(h, "").strip():
            return lowered[h].strip()
    for field_name in ("idempotency_key", "event_id", "alert_id", "dedup_key"):
        val = payload.get(field_name)
        if isinstance(val, str) and val.strip():
            return val.strip()
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _default_event_mapper(
    trigger_id: str,
    payload: dict[str, Any],
    idempotency_key: str,
) -> TaskRequest:
    safe_tid = _SAFE_KEY_RE.sub("_", trigger_id).strip("_") or "wh"
    safe_key = hashlib.sha256(idempotency_key.encode("utf-8")).hexdigest()[:12]
    sid = f"wh_{safe_tid}_{safe_key}"[:64]
    summary = (
        str(payload.get("summary") or payload.get("message") or "").strip()
        or f"处理来自 Webhook '{trigger_id}' 的外部事件"
    )
    return TaskRequest(
        session_id=sid,
        text=summary,
        params=dict(payload),
        metadata={
            "trigger_id": trigger_id,
            "invocation_source": "webhook",
            "idempotency_key": idempotency_key,
        },
    )


@dataclass(frozen=True)
class WebhookTriggerSpec:
    """Webhook 事件触发器声明。"""

    trigger_id: str
    secret: str
    service_account: ServiceAccountContext
    auth_mode: WebhookAuthMode = WebhookAuthMode.HMAC_SHA256
    signature_header: str = "x-webhook-signature"
    cooldown_seconds: float = 60.0
    budget: RunBudget | None = None
    deadline_seconds: float | None = None
    signal_only: bool = False
    idempotency_key_extractor: Callable[[dict[str, Any], dict[str, str]], str] | None = None
    event_mapper: Callable[[dict[str, Any]], TaskRequest] | None = None
    signal_extractor: Callable[[dict[str, Any]], tuple[str, str, dict[str, Any]] | None] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.trigger_id, str) or not self.trigger_id.strip():
            raise TriggerValidationError("trigger_id 不能为空")
        object.__setattr__(self, "trigger_id", self.trigger_id.strip())
        if not isinstance(self.secret, str) or not self.secret:
            raise TriggerValidationError("WebhookTriggerSpec 必须配置非空 secret")
        if self.cooldown_seconds < 0:
            raise TriggerValidationError("cooldown_seconds 不能为负数")
        mode = (
            self.auth_mode
            if isinstance(self.auth_mode, WebhookAuthMode)
            else WebhookAuthMode(self.auth_mode)
        )
        object.__setattr__(self, "auth_mode", mode)

    def require_unattended_guards(self) -> None:
        if self.signal_only:
            return
        if not _budget_has_limit(self.budget):
            raise TriggerValidationError(
                f"Webhook 触发器 '{self.trigger_id}' 必须配置带限额的 RunBudget"
            )
        if self.deadline_seconds is None or self.deadline_seconds <= 0:
            raise TriggerValidationError(
                f"Webhook 触发器 '{self.trigger_id}' 必须配置正数 deadline_seconds"
            )


@dataclass
class _DedupBucket:
    window_start: float
    last_seen: float
    run_id: str | None = None
    suppressed_count: int = 0


class StormDeduplicator:
    """基于 (trigger_id, idempotency_key) + 冷却窗口的告警风暴合并去重器。"""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._buckets: dict[tuple[str, str], _DedupBucket] = {}

    def check_or_open(
        self,
        trigger_id: str,
        idempotency_key: str,
        *,
        cooldown_seconds: float,
        now: float | None = None,
    ) -> tuple[bool, str | None, int]:
        """返回 (is_duplicate, existing_run_id, suppressed_count)。"""
        current = self.clock() if now is None else now
        k = (trigger_id, idempotency_key)
        bucket = self._buckets.get(k)
        if (
            bucket is not None
            and cooldown_seconds > 0
            and (current - bucket.window_start) < cooldown_seconds
        ):
            bucket.last_seen = current
            bucket.suppressed_count += 1
            return True, bucket.run_id, bucket.suppressed_count

        self._buckets[k] = _DedupBucket(
            window_start=current,
            last_seen=current,
        )
        return False, None, 0

    def bind_run_id(
        self,
        trigger_id: str,
        idempotency_key: str,
        run_id: str,
    ) -> None:
        bucket = self._buckets.get((trigger_id, idempotency_key))
        if bucket is not None:
            bucket.run_id = run_id

    def get_suppressed_count(
        self,
        trigger_id: str,
        idempotency_key: str,
    ) -> int:
        bucket = self._buckets.get((trigger_id, idempotency_key))
        return bucket.suppressed_count if bucket is not None else 0


@dataclass(frozen=True)
class WebhookDeliveryResult:
    """Webhook 事件接入处置回执。"""

    status: str  # "dispatched" | "deduplicated" | "signal_resumed"
    trigger_id: str
    idempotency_key: str
    run_id: str | None = None
    suppressed_count: int = 0
    signal_key: str | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "trigger_id": self.trigger_id,
            "idempotency_key": self.idempotency_key,
            "run_id": self.run_id,
            "suppressed_count": self.suppressed_count,
            "signal_key": self.signal_key,
        }


WebhookSubmitFn = Callable[
    [TaskRequest, ToolContext, RunBudget | None, float | None, WebhookTriggerSpec],
    str | Awaitable[str],
]
WebhookSignalFn = Callable[
    [str, str, dict[str, Any], ToolContext],
    Any | Awaitable[Any],
]


class WebhookTriggerRouter:
    """Webhook 路由器：验签鉴权、风暴合并去重、EXTERNAL_SIGNAL 唤醒与 TaskRequest 分发。"""

    def __init__(
        self,
        *,
        client: AgentClient | None = None,
        submit_handler: WebhookSubmitFn | None = None,
        signal_handler: WebhookSignalFn | None = None,
        clock: Callable[[], float] = time.time,
        enforce_unattended_guard: bool = True,
    ) -> None:
        self.client = client
        self.submit_handler = submit_handler
        self.signal_handler = signal_handler
        self.clock = clock
        self.enforce_unattended_guard = enforce_unattended_guard
        self.deduplicator = StormDeduplicator(clock=clock)
        self._specs: dict[str, WebhookTriggerSpec] = {}

    def register(self, spec: WebhookTriggerSpec) -> None:
        if self.enforce_unattended_guard:
            spec.require_unattended_guards()
        self._specs[spec.trigger_id] = spec

    def get(self, trigger_id: str) -> WebhookTriggerSpec:
        spec = self._specs.get(trigger_id)
        if spec is None:
            raise WebhookNotFoundError(f"未注册的 Webhook 触发器: {trigger_id}")
        return spec

    def _authenticate(
        self,
        spec: WebhookTriggerSpec,
        raw_body: bytes,
        headers: dict[str, str],
    ) -> None:
        lowered = {k.lower(): v for k, v in headers.items()}
        if spec.auth_mode is WebhookAuthMode.BEARER_TOKEN:
            auth = lowered.get("authorization", "").strip()
            if not auth.lower().startswith("bearer "):
                raise WebhookAuthError(
                    "缺少 Bearer Token 凭据",
                    status_code=401,
                    code="missing_webhook_token",
                )
            token = auth[7:].strip()
            if not hmac.compare_digest(token, spec.secret):
                raise WebhookAuthError(
                    "Webhook Bearer Token 校验失败",
                    status_code=403,
                    code="invalid_webhook_token",
                )
            return

        sig = lowered.get(spec.signature_header.lower())
        if not sig:
            raise WebhookAuthError(
                f"缺少签名头 {spec.signature_header}",
                status_code=401,
                code="missing_webhook_signature",
            )
        if not verify_webhook_signature(raw_body, sig, spec.secret):
            raise WebhookAuthError(
                "Webhook HMAC-SHA256 签名校验失败",
                status_code=403,
                code="invalid_webhook_signature",
            )

    def _extract_signal(
        self,
        spec: WebhookTriggerSpec,
        payload: dict[str, Any],
    ) -> tuple[str, str, dict[str, Any]] | None:
        if spec.signal_extractor is not None:
            return spec.signal_extractor(payload)
        if spec.signal_only or payload.get("event_type") == "external_signal":
            run_id = payload.get("run_id")
            signal_key = payload.get("signal_key")
            if isinstance(run_id, str) and run_id.strip() and isinstance(signal_key, str) and signal_key.strip():
                sig_data = payload.get("signal_data")
                if not isinstance(sig_data, dict):
                    sig_data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
                return run_id.strip(), signal_key.strip(), dict(sig_data)
        return None

    async def handle_event(
        self,
        trigger_id: str,
        *,
        raw_body: bytes,
        headers: dict[str, str],
        now: float | None = None,
    ) -> WebhookDeliveryResult:
        spec = self.get(trigger_id)
        self._authenticate(spec, raw_body, headers)

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Webhook 请求体不是合法 JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Webhook JSON 顶层必须是对象")

        idem_key = (
            spec.idempotency_key_extractor(payload, headers)
            if spec.idempotency_key_extractor is not None
            else _default_idempotency_key(payload, headers)
        )

        # 1. 优先识别 EXTERNAL_SIGNAL 唤醒回调
        sig_info = self._extract_signal(spec, payload)
        if sig_info is not None:
            run_id, signal_key, signal_data = sig_info
            tctx = ToolContext(
                session_id="webhook_signal",
                user_id=f"svc:{spec.service_account.service_account_id}",
                run_id=run_id,
                tenant_id=spec.service_account.tenant_id,
                roles=spec.service_account.roles,
                permissions=spec.service_account.permissions,
                invocation_source="webhook",
            )
            if self.signal_handler is not None:
                res = self.signal_handler(run_id, signal_key, signal_data, tctx)
                if inspect.isawaitable(res):
                    await res
            elif self.client is not None:
                await self.client.resume(
                    run_id,
                    signal_key=signal_key,
                    signal_data=signal_data,
                    user_id=tctx.user_id,
                    tool_ctx=tctx,
                    budget=spec.budget,
                )
            else:
                raise RuntimeError("WebhookTriggerRouter 未配置 client 或 signal_handler")
            return WebhookDeliveryResult(
                status="signal_resumed",
                trigger_id=trigger_id,
                idempotency_key=idem_key,
                run_id=run_id,
                signal_key=signal_key,
            )

        # 2. 告警风暴去重（冷却窗口内合并）
        current = self.clock() if now is None else now
        is_dup, existing_run_id, suppressed = self.deduplicator.check_or_open(
            trigger_id,
            idem_key,
            cooldown_seconds=spec.cooldown_seconds,
            now=current,
        )
        if is_dup:
            return WebhookDeliveryResult(
                status="deduplicated",
                trigger_id=trigger_id,
                idempotency_key=idem_key,
                run_id=existing_run_id,
                suppressed_count=suppressed,
            )

        # 3. 映射为标准 TaskRequest 并以最小权限服务账号提交
        req = (
            spec.event_mapper(payload)
            if spec.event_mapper is not None
            else _default_event_mapper(trigger_id, payload, idem_key)
        )
        tctx = ToolContext(
            session_id=req.session_id,
            user_id=f"svc:{spec.service_account.service_account_id}",
            tenant_id=spec.service_account.tenant_id,
            roles=spec.service_account.roles,
            permissions=spec.service_account.permissions,
            invocation_source="webhook",
        )
        deadline_at = (
            current + spec.deadline_seconds
            if spec.deadline_seconds is not None
            else None
        )
        if self.submit_handler is not None:
            raw_rid = self.submit_handler(req, tctx, spec.budget, deadline_at, spec)
            run_id = await raw_rid if inspect.isawaitable(raw_rid) else raw_rid
        elif self.client is not None:
            handle = await self.client.submit(
                req,
                user_id=tctx.user_id,
                deadline_at=deadline_at,
                tool_ctx=tctx,
                budget=spec.budget,
            )
            run_id = handle.run_id
        else:
            raise RuntimeError("WebhookTriggerRouter 未配置 client 或 submit_handler")

        self.deduplicator.bind_run_id(trigger_id, idem_key, run_id)
        return WebhookDeliveryResult(
            status="dispatched",
            trigger_id=trigger_id,
            idempotency_key=idem_key,
            run_id=run_id,
        )
