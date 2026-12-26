"""生产可观测性导出：OpenTelemetry (OTLP) Span 脱敏导出与 Prometheus 指标注册表。"""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from typing import Any

from agent.data_policy import (
    DataEgressPolicy,
    DataPurpose,
    EgressContext,
    RuleBasedDataPolicy,
)
from agent.observability.tracer import Trace


def _percentile(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


class MetricsRegistry:
    """零强依赖线程安全 Prometheus 指标注册表（覆盖 QPS、TTFT、P95、错误率、审批挂起与 Token/费用）。"""

    def __init__(
        self,
        *,
        namespace: str = "agent_core",
        max_samples: int = 2000,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.namespace = namespace
        self.max_samples = max(10, max_samples)
        self.clock = clock
        self._started_at = clock()
        self._lock = threading.Lock()
        self.requests_ok: int = 0
        self.requests_error: int = 0
        self.errors_by_code: dict[str, int] = {}
        self.tokens_total: int = 0
        self.cost_usd_total: float = 0.0
        self.latency_ms_samples: list[float] = []
        self.ttft_ms_samples: list[float] = []
        self.approval_wait_seconds_samples: list[float] = []

    def _append_sample(self, buf: list[float], val: float) -> None:
        if val < 0 or not math.isfinite(val):
            return
        buf.append(float(val))
        if len(buf) > self.max_samples:
            del buf[: len(buf) - self.max_samples]

    def record_request(
        self,
        *,
        duration_ms: float,
        ok: bool = True,
        ttft_ms: float | None = None,
        error_code: str | None = None,
        tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            if ok:
                self.requests_ok += 1
            else:
                self.requests_error += 1
                code = (error_code or "unknown").strip() or "unknown"
                self.errors_by_code[code] = self.errors_by_code.get(code, 0) + 1
            self._append_sample(self.latency_ms_samples, duration_ms)
            if ttft_ms is not None:
                self._append_sample(self.ttft_ms_samples, ttft_ms)
            if tokens > 0:
                self.tokens_total += int(tokens)
            if cost_usd > 0:
                self.cost_usd_total += float(cost_usd)

    def record_approval_wait(self, wait_seconds: float) -> None:
        with self._lock:
            self._append_sample(self.approval_wait_seconds_samples, wait_seconds)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = self.requests_ok + self.requests_error
            elapsed = max(0.001, self.clock() - self._started_at)
            return {
                "requests_total": total,
                "requests_ok": self.requests_ok,
                "requests_error": self.requests_error,
                "error_rate": round(self.requests_error / total, 4) if total else 0.0,
                "qps": round(total / elapsed, 4),
                "latency_p50_ms": round(_percentile(self.latency_ms_samples, 50), 2),
                "latency_p95_ms": round(_percentile(self.latency_ms_samples, 95), 2),
                "ttft_p95_ms": round(_percentile(self.ttft_ms_samples, 95), 2),
                "approval_wait_p95_seconds": round(
                    _percentile(self.approval_wait_seconds_samples, 95),
                    3,
                ),
                "tokens_total": self.tokens_total,
                "cost_usd_total": round(self.cost_usd_total, 6),
                "errors_by_code": dict(self.errors_by_code),
            }

    def render_prometheus(self) -> str:
        """输出标准 Prometheus Text Exposition Format (0.0.4)。"""
        snap = self.summary()
        ns = self.namespace
        lines: list[str] = [
            f"# HELP {ns}_requests_total Total agent requests processed by status.",
            f"# TYPE {ns}_requests_total counter",
            f'{ns}_requests_total{{status="ok"}} {snap["requests_ok"]}',
            f'{ns}_requests_total{{status="error"}} {snap["requests_error"]}',
            f"# HELP {ns}_error_rate Current ratio of failed requests.",
            f"# TYPE {ns}_error_rate gauge",
            f'{ns}_error_rate {snap["error_rate"]}',
            f"# HELP {ns}_qps Average requests per second since start.",
            f"# TYPE {ns}_qps gauge",
            f'{ns}_qps {snap["qps"]}',
            f"# HELP {ns}_latency_p95_ms 95th percentile end-to-end latency in milliseconds.",
            f"# TYPE {ns}_latency_p95_ms gauge",
            f'{ns}_latency_p95_ms {snap["latency_p95_ms"]}',
            f"# HELP {ns}_ttft_p95_ms 95th percentile time-to-first-token in milliseconds.",
            f"# TYPE {ns}_ttft_p95_ms gauge",
            f'{ns}_ttft_p95_ms {snap["ttft_p95_ms"]}',
            f"# HELP {ns}_approval_wait_p95_seconds 95th percentile approval wait duration in seconds.",
            f"# TYPE {ns}_approval_wait_p95_seconds gauge",
            f'{ns}_approval_wait_p95_seconds {snap["approval_wait_p95_seconds"]}',
            f"# HELP {ns}_tokens_total Total LLM tokens consumed.",
            f"# TYPE {ns}_tokens_total counter",
            f'{ns}_tokens_total {snap["tokens_total"]}',
            f"# HELP {ns}_cost_usd_total Total estimated USD cost.",
            f"# TYPE {ns}_cost_usd_total counter",
            f'{ns}_cost_usd_total {snap["cost_usd_total"]}',
        ]
        if snap["errors_by_code"]:
            lines.append(f"# HELP {ns}_errors_by_code_total Errors grouped by error code.")
            lines.append(f"# TYPE {ns}_errors_by_code_total counter")
            for code, cnt in sorted(snap["errors_by_code"].items()):
                safe_code = (
                    code.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("\n", "\\n")
                    .replace("\r", "")
                )
                lines.append(f'{ns}_errors_by_code_total{{code="{safe_code}"}} {cnt}')
        return "\n".join(lines) + "\n"


def _to_unix_nano(ts: float | None) -> int:
    return int(round((ts if ts is not None else time.time()) * 1_000_000_000))


class OtelTraceExporter:
    """OpenTelemetry 标准格式 TraceExporter：脱敏后导出 OTLP Span 批次并联动 MetricsRegistry。"""

    def __init__(
        self,
        *,
        service_name: str = "agent-core",
        data_policy: DataEgressPolicy | None = None,
        metrics: MetricsRegistry | None = None,
        sink: Callable[[dict[str, Any]], None] | None = None,
        cost_per_1k_tokens_usd: float = 0.002,
        max_retained_batches: int = 200,
    ) -> None:
        self.service_name = service_name
        self.data_policy: DataEgressPolicy = (
            data_policy if data_policy is not None else RuleBasedDataPolicy.default_safe()
        )
        self.metrics = metrics
        self.sink = sink
        self.cost_per_1k_tokens_usd = cost_per_1k_tokens_usd
        self.max_retained_batches = max(0, int(max_retained_batches))
        self.exported_batches: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _build_otlp_payload(self, sanitized_trace: dict[str, Any]) -> dict[str, Any]:
        trace_id = str(sanitized_trace.get("trace_id") or "")
        root_span_id = trace_id[:16] if len(trace_id) >= 16 else trace_id.ljust(16, "0")
        otlp_spans: list[dict[str, Any]] = [
            {
                "traceId": trace_id,
                "spanId": root_span_id,
                "parentSpanId": sanitized_trace.get("attributes", {}).get("parent_span_id") or "",
                "name": str(sanitized_trace.get("name") or "agent.run"),
                "kind": "SPAN_KIND_SERVER",
                "startTimeUnixNano": _to_unix_nano(sanitized_trace.get("start")),
                "endTimeUnixNano": _to_unix_nano(sanitized_trace.get("end")),
                "status": {
                    "code": "STATUS_CODE_ERROR" if sanitized_trace.get("status") == "error" else "STATUS_CODE_OK",
                    "message": str(sanitized_trace.get("error") or ""),
                },
                "attributes": {
                    "session.id": sanitized_trace.get("session_id", ""),
                    "user.id": sanitized_trace.get("user_id", ""),
                    "usage": sanitized_trace.get("usage", {}),
                    **dict(sanitized_trace.get("attributes") or {}),
                },
            }
        ]
        for sp in sanitized_trace.get("spans") or []:
            otlp_spans.append(
                {
                    "traceId": str(sp.get("trace_id") or trace_id),
                    "spanId": str(sp.get("span_id") or ""),
                    "parentSpanId": str(sp.get("parent_id") or root_span_id),
                    "name": f"{sp.get('kind', 'span')}.{sp.get('name', 'op')}",
                    "kind": "SPAN_KIND_INTERNAL",
                    "startTimeUnixNano": _to_unix_nano(sp.get("start")),
                    "endTimeUnixNano": _to_unix_nano(sp.get("end")),
                    "status": {
                        "code": "STATUS_CODE_ERROR" if sp.get("status") == "error" else "STATUS_CODE_OK",
                        "message": str(sp.get("error") or ""),
                    },
                    "attributes": {
                        "span.kind": sp.get("kind", ""),
                        "input": sp.get("input"),
                        "output": sp.get("output"),
                        **dict(sp.get("attributes") or {}),
                    },
                }
            )
        return {
            "resource": {
                "attributes": {
                    "service.name": self.service_name,
                }
            },
            "scopeSpans": [
                {
                    "scope": {"name": "agent-core.tracer"},
                    "spans": otlp_spans,
                }
            ],
        }

    def export(self, trace: Trace) -> None:
        raw = trace.to_dict()
        decision = self.data_policy.enforce(
            raw,
            EgressContext(
                recipient=f"otel:{self.service_name}",
                purpose=DataPurpose.AUDIT_EXPORT,
                user_id=trace.user_id or "default",
            ),
        )
        safe = decision.payload
        if decision.redacted_fields:
            attrs = dict(safe.get("attributes") or {})
            attrs["otel_redacted_fields"] = list(decision.redacted_fields)
            safe["attributes"] = attrs

        otlp = self._build_otlp_payload(safe)
        if self.max_retained_batches > 0:
            with self._lock:
                self.exported_batches.append(otlp)
                if len(self.exported_batches) > self.max_retained_batches:
                    del self.exported_batches[: len(self.exported_batches) - self.max_retained_batches]

        if self.metrics is not None:
            tokens = int((trace.usage or {}).get("total_tokens") or 0)
            if tokens <= 0:
                tokens = int((trace.usage or {}).get("prompt_tokens") or 0) + int(
                    (trace.usage or {}).get("completion_tokens") or 0
                )
            cost = (tokens / 1000.0) * self.cost_per_1k_tokens_usd
            ttft = trace.attributes.get("ttft_ms")
            self.metrics.record_request(
                duration_ms=float(trace.duration_ms or 0.0),
                ok=(trace.status != "error"),
                ttft_ms=float(ttft) if isinstance(ttft, (int, float)) else None,
                error_code=str(trace.error or "trace_error") if trace.status == "error" else None,
                tokens=tokens,
                cost_usd=cost,
            )

        if self.sink is not None:
            self.sink(otlp)
