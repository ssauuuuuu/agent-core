"""Trace 与动作审计：关联输入来源、运行、审批决定、工具回执与评测记录，并按数据策略脱敏导出。"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from agent.data_policy import (
    AllowAllDataPolicy,
    DataEgressPolicy,
    DataPolicyViolationError,
    DataPurpose,
    EgressContext,
)
from agent.evaluation_record import (
    EvaluationRecordStore,
    ReplyEvaluationRecord,
    validate_record_id,
)
from agent.memory.knowledge import KnowledgeSource
from agent.observability.tracer import Trace
from agent.result import TaskResult
from agent.run_state import RunPhase, RunRecord
from agent.run_store import RunStore
from agent.tools.contracts import ToolResult
from agent.tools.receipts import ActionReceipt, ActionReceiptStore

AUDIT_BUNDLE_VERSION = 1


class AuditError(RuntimeError):
    """审计存储与导出异常基类。"""


class AuditRecordNotFoundError(KeyError):
    """按 audit_id 查无审计包时抛出。"""


class AuditRecordCorruptedError(AuditError):
    """持久化审计包 JSON 损坏、版本不兼容或主键不一致时抛出。"""


def new_audit_id() -> str:
    """生成带前缀的稳定审计包标识。"""
    return f"aud_{uuid.uuid4().hex[:16]}"


def _clean_required_str(
    value: Any,
    field_name: str,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 必须是非空字符串")
    return value.strip()


def _clean_optional_str(
    value: Any,
    field_name: str,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 必须是非空字符串或 None")
    return value.strip()


def _clean_finite_float(
    value: Any,
    field_name: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是数字，当前值: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} 不能为 NaN 或 Infinity")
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


@dataclass(frozen=True)
class InputSourceRecord:
    """统一输入与知识来源审计记录（可从 KnowledgeSource 或普通字典构造）。"""

    source_id: str
    kind: str = "document"
    title: str = ""
    uri: str = ""
    version: str = ""
    excerpt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_id",
            _clean_required_str(
                self.source_id,
                "source_id",
            ),
        )
        object.__setattr__(
            self,
            "kind",
            _clean_required_str(
                self.kind,
                "source.kind",
            ),
        )
        object.__setattr__(self, "title", (self.title or "").strip())
        object.__setattr__(self, "uri", (self.uri or "").strip())
        object.__setattr__(self, "version", (self.version or "").strip())
        object.__setattr__(self, "excerpt", (self.excerpt or "").strip())
        if not isinstance(self.metadata, dict):
            raise ValueError("source.metadata 必须是字典对象")
        object.__setattr__(self, "metadata", _to_json_safe(dict(self.metadata)))

    @classmethod
    def from_knowledge_source(
        cls,
        source: KnowledgeSource,
        *,
        excerpt: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> InputSourceRecord:
        return cls(
            source_id=source.source_id,
            kind=source.kind,
            title=source.title,
            uri=source.uri,
            version=source.version,
            excerpt=excerpt,
            metadata=metadata or {},
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "kind": self.kind,
            "title": self.title,
            "uri": self.uri,
            "version": self.version,
            "excerpt": self.excerpt,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> InputSourceRecord:
        if not isinstance(raw, dict):
            raise ValueError("InputSourceRecord 必须是字典对象")
        return cls(
            source_id=raw.get("source_id", ""),
            kind=raw.get("kind", "document"),
            title=raw.get("title", ""),
            uri=raw.get("uri", ""),
            version=raw.get("version", ""),
            excerpt=raw.get("excerpt", ""),
            metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
        )


@dataclass(frozen=True)
class ApprovalDecisionRecord:
    """人工审批决定审计记录：明确谁在何时对哪些工具调用作出批准或拒绝。"""

    wait_id: str
    run_id: str
    session_id: str
    actor_id: str
    decisions: dict[str, bool]
    reason: str = ""
    decided_at: float = field(default_factory=time.time)
    tool_names: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "wait_id",
            _clean_required_str(
                self.wait_id,
                "approval.wait_id",
            ),
        )
        object.__setattr__(
            self,
            "run_id",
            _clean_required_str(
                self.run_id,
                "approval.run_id",
            ),
        )
        object.__setattr__(
            self,
            "session_id",
            _clean_required_str(
                self.session_id,
                "approval.session_id",
            ),
        )
        object.__setattr__(
            self,
            "actor_id",
            _clean_required_str(
                self.actor_id,
                "approval.actor_id",
            ),
        )
        if not isinstance(self.decisions, dict) or not self.decisions:
            raise ValueError("approval.decisions 必须是非空 {tool_call_id: bool} 字典")
        cleaned_dec: dict[str, bool] = {}
        for cid, approved in self.decisions.items():
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"approval.decisions 含非法 tool_call_id: {cid!r}")
            if not isinstance(approved, bool):
                raise ValueError(f"approval.decisions[{cid!r}] 必须是布尔值")
            cleaned_dec[cid.strip()] = approved
        object.__setattr__(self, "decisions", cleaned_dec)
        object.__setattr__(self, "reason", (self.reason or "").strip())
        object.__setattr__(
            self,
            "decided_at",
            _clean_finite_float(
                self.decided_at,
                "approval.decided_at",
            ),
        )
        cleaned_names = {
            str(k).strip(): str(v).strip()
            for k, v in dict(self.tool_names).items()
            if str(k).strip() and str(v).strip()
        }
        object.__setattr__(self, "tool_names", cleaned_names)

    @property
    def approved_ids(self) -> tuple[str, ...]:
        return tuple(cid for cid, ok in self.decisions.items() if ok)

    @property
    def rejected_ids(self) -> tuple[str, ...]:
        return tuple(cid for cid, ok in self.decisions.items() if not ok)

    def to_record(self) -> dict[str, Any]:
        return {
            "wait_id": self.wait_id,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "actor_id": self.actor_id,
            "decisions": dict(self.decisions),
            "reason": self.reason,
            "decided_at": self.decided_at,
            "tool_names": dict(self.tool_names),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> ApprovalDecisionRecord:
        if not isinstance(raw, dict):
            raise ValueError("ApprovalDecisionRecord 必须是字典对象")
        return cls(
            wait_id=raw.get("wait_id", ""),
            run_id=raw.get("run_id", ""),
            session_id=raw.get("session_id", ""),
            actor_id=raw.get("actor_id", ""),
            decisions=raw.get("decisions") or {},
            reason=raw.get("reason", ""),
            decided_at=raw.get("decided_at", 0.0),
            tool_names=raw.get("tool_names") or {},
        )


@dataclass(frozen=True)
class ActionAuditEntry:
    """单次工具动作审计条目：交叉关联工具结果、动作回执、人工审批与 Trace Span。"""

    tool_name: str
    status: str
    tool_call_id: str = ""
    action_key: str | None = None
    ok: bool = False
    replayed: bool = False
    reconciled: bool = False
    needs_verification: bool = False
    supports_idempotency: bool | None = None
    external_id: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    approval_actor: str | None = None
    approval_decision: bool | None = None
    trace_id: str | None = None
    span_id: str | None = None
    duration_ms: float | None = None
    arguments_summary: Any = None
    output_summary: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tool_name",
            _clean_required_str(
                self.tool_name,
                "action.tool_name",
            ),
        )
        object.__setattr__(
            self,
            "status",
            _clean_required_str(
                self.status,
                "action.status",
            ).upper(),
        )
        object.__setattr__(self, "tool_call_id", (self.tool_call_id or "").strip())
        for opt in (
            "action_key",
            "external_id",
            "error_type",
            "error_message",
            "approval_actor",
            "trace_id",
            "span_id",
        ):
            object.__setattr__(
                self,
                opt,
                _clean_optional_str(
                    getattr(self, opt),
                    f"action.{opt}",
                ),
            )
        if self.duration_ms is not None:
            object.__setattr__(
                self,
                "duration_ms",
                _clean_finite_float(
                    self.duration_ms,
                    "action.duration_ms",
                ),
            )
        object.__setattr__(
            self,
            "arguments_summary",
            _to_json_safe(self.arguments_summary),
        )
        object.__setattr__(self, "output_summary", (self.output_summary or "").strip())

    def to_record(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "action_key": self.action_key,
            "status": self.status,
            "ok": self.ok,
            "replayed": self.replayed,
            "reconciled": self.reconciled,
            "needs_verification": self.needs_verification,
            "supports_idempotency": self.supports_idempotency,
            "external_id": self.external_id,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "approval_actor": self.approval_actor,
            "approval_decision": self.approval_decision,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "duration_ms": self.duration_ms,
            "arguments_summary": copy.deepcopy(self.arguments_summary),
            "output_summary": self.output_summary,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> ActionAuditEntry:
        if not isinstance(raw, dict):
            raise ValueError("ActionAuditEntry 必须是字典对象")
        return cls(
            tool_name=raw.get("tool_name", ""),
            tool_call_id=raw.get("tool_call_id", ""),
            action_key=raw.get("action_key"),
            status=raw.get("status", ""),
            ok=bool(raw.get("ok", False)),
            replayed=bool(raw.get("replayed", False)),
            reconciled=bool(raw.get("reconciled", False)),
            needs_verification=bool(raw.get("needs_verification", False)),
            supports_idempotency=raw.get("supports_idempotency"),
            external_id=raw.get("external_id"),
            error_type=raw.get("error_type"),
            error_message=raw.get("error_message"),
            approval_actor=raw.get("approval_actor"),
            approval_decision=raw.get("approval_decision"),
            trace_id=raw.get("trace_id"),
            span_id=raw.get("span_id"),
            duration_ms=raw.get("duration_ms"),
            arguments_summary=raw.get("arguments_summary"),
            output_summary=raw.get("output_summary", ""),
        )


@dataclass(frozen=True)
class AuditBundle:
    """一次运行/结果的全景审计包：统一关联输入来源、运行、审批、动作回执、Trace 与评测记录。"""

    run_id: str
    session_id: str
    audit_id: str = field(default_factory=new_audit_id)
    reply_id: str | None = None
    user_id: str = "default"
    tenant_id: str = "default"
    agent_id: str | None = None
    agent_version: str | None = None
    config_hash: str | None = None
    run_phase: str = RunPhase.COMPLETED.value
    task_outcome: str | None = None
    result_summary: str = ""
    task_result: dict[str, Any] | None = None
    input_query: str = ""
    sources: tuple[InputSourceRecord, ...] = ()
    approvals: tuple[ApprovalDecisionRecord, ...] = ()
    actions: tuple[ActionAuditEntry, ...] = ()
    traces: tuple[dict[str, Any], ...] = ()
    evaluations: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    schema_version: int = AUDIT_BUNDLE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "audit_id",
            validate_record_id(
                self.audit_id,
                "audit_id",
            ),
        )
        object.__setattr__(
            self,
            "run_id",
            _clean_required_str(
                self.run_id,
                "audit.run_id",
            ),
        )
        object.__setattr__(
            self,
            "session_id",
            _clean_required_str(
                self.session_id,
                "audit.session_id",
            ),
        )
        if self.reply_id is not None:
            object.__setattr__(
                self,
                "reply_id",
                validate_record_id(
                    self.reply_id,
                    "audit.reply_id",
                ),
            )
        object.__setattr__(self, "user_id", (self.user_id or "default").strip() or "default")
        object.__setattr__(self, "tenant_id", (self.tenant_id or "default").strip() or "default")
        for opt in ("agent_id", "agent_version", "config_hash", "task_outcome"):
            object.__setattr__(
                self,
                opt,
                _clean_optional_str(
                    getattr(self, opt),
                    f"audit.{opt}",
                ),
            )
        object.__setattr__(
            self,
            "run_phase",
            _clean_required_str(
                self.run_phase,
                "audit.run_phase",
            ),
        )
        object.__setattr__(self, "result_summary", (self.result_summary or "").strip())
        object.__setattr__(
            self,
            "task_result",
            _to_json_safe(copy.deepcopy(self.task_result))
            if self.task_result is not None
            else None,
        )
        object.__setattr__(
            self,
            "sources",
            tuple(
                s if isinstance(s, InputSourceRecord) else InputSourceRecord.from_record(s)
                for s in self.sources
            ),
        )
        object.__setattr__(
            self,
            "approvals",
            tuple(
                a if isinstance(a, ApprovalDecisionRecord) else ApprovalDecisionRecord.from_record(a)
                for a in self.approvals
            ),
        )
        object.__setattr__(
            self,
            "actions",
            tuple(
                act if isinstance(act, ActionAuditEntry) else ActionAuditEntry.from_record(act)
                for act in self.actions
            ),
        )
        object.__setattr__(
            self,
            "traces",
            tuple(_to_json_safe(dict(t)) for t in self.traces),
        )
        object.__setattr__(
            self,
            "evaluations",
            tuple(_to_json_safe(dict(e)) for e in self.evaluations),
        )
        object.__setattr__(self, "metadata", _to_json_safe(dict(self.metadata)))
        object.__setattr__(
            self,
            "created_at",
            _clean_finite_float(
                self.created_at,
                "audit.created_at",
            ),
        )
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version < 1
        ):
            raise ValueError(f"无效的 schema_version: {self.schema_version!r}")

    @property
    def trace_ids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for tr in self.traces:
            tid = tr.get("trace_id")
            if isinstance(tid, str) and tid and tid not in seen:
                seen.append(tid)
        return tuple(seen)

    @property
    def evaluation_ids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for ev in self.evaluations:
            eid = ev.get("evaluation_id")
            if isinstance(eid, str) and eid and eid not in seen:
                seen.append(eid)
        return tuple(seen)

    @property
    def action_keys(self) -> tuple[str, ...]:
        seen: list[str] = []
        for act in self.actions:
            if act.action_key and act.action_key not in seen:
                seen.append(act.action_key)
        return tuple(seen)

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(s.source_id for s in self.sources)

    def provenance_summary(self) -> dict[str, Any]:
        """从结果反向追溯所用来源、审批、动作状态、Trace 与评测结论的精简血缘图。"""
        approved_calls: list[str] = []
        rejected_calls: list[str] = []
        for appr in self.approvals:
            approved_calls.extend(appr.approved_ids)
            rejected_calls.extend(appr.rejected_ids)

        return {
            "audit_id": self.audit_id,
            "run_id": self.run_id,
            "reply_id": self.reply_id,
            "run_phase": self.run_phase,
            "task_outcome": self.task_outcome,
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "config_hash": self.config_hash,
            "source_ids": list(self.source_ids),
            "approved_calls": approved_calls,
            "rejected_calls": rejected_calls,
            "succeeded_actions": [
                a.tool_name for a in self.actions if a.status == "SUCCEEDED"
            ],
            "failed_actions": [
                a.tool_name for a in self.actions if a.status == "FAILED"
            ],
            "unknown_actions": [
                a.tool_name
                for a in self.actions
                if a.status in ("UNKNOWN", "PENDING") or a.needs_verification
            ],
            "rejected_actions": [
                a.tool_name
                for a in self.actions
                if a.status == "REJECTED"
                or a.error_type in ("unauthorized", "data_policy_blocked", "rejected")
            ],
            "action_keys": list(self.action_keys),
            "trace_ids": list(self.trace_ids),
            "evaluation_ids": list(self.evaluation_ids),
            "evaluation_statuses": [
                ev.get("status") for ev in self.evaluations
            ],
        }

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "audit_id": self.audit_id,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "reply_id": self.reply_id,
            "user_id": self.user_id,
            "tenant_id": self.tenant_id,
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "config_hash": self.config_hash,
            "run_phase": self.run_phase,
            "task_outcome": self.task_outcome,
            "result_summary": self.result_summary,
            "task_result": copy.deepcopy(self.task_result),
            "input_query": self.input_query,
            "sources": [s.to_record() for s in self.sources],
            "approvals": [a.to_record() for a in self.approvals],
            "actions": [a.to_record() for a in self.actions],
            "traces": [copy.deepcopy(t) for t in self.traces],
            "evaluations": [copy.deepcopy(e) for e in self.evaluations],
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> AuditBundle:
        if not isinstance(raw, dict):
            raise AuditRecordCorruptedError("审计包 JSON 必须是字典对象")
        version = raw.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise AuditRecordCorruptedError(f"审计包缺少有效 schema_version: {version!r}")
        if version > AUDIT_BUNDLE_VERSION:
            raise AuditRecordCorruptedError(
                f"审计包版本 {version} 高于当前支持版本 {AUDIT_BUNDLE_VERSION}"
            )
        try:
            return cls(
                schema_version=version,
                audit_id=raw.get("audit_id", ""),
                run_id=raw.get("run_id", ""),
                session_id=raw.get("session_id", ""),
                reply_id=raw.get("reply_id"),
                user_id=raw.get("user_id", "default"),
                tenant_id=raw.get("tenant_id", "default"),
                agent_id=raw.get("agent_id"),
                agent_version=raw.get("agent_version"),
                config_hash=raw.get("config_hash"),
                run_phase=raw.get("run_phase", RunPhase.COMPLETED.value),
                task_outcome=raw.get("task_outcome"),
                result_summary=raw.get("result_summary", ""),
                task_result=raw.get("task_result"),
                input_query=raw.get("input_query", ""),
                sources=tuple(
                    InputSourceRecord.from_record(s) for s in (raw.get("sources") or ())
                ),
                approvals=tuple(
                    ApprovalDecisionRecord.from_record(a) for a in (raw.get("approvals") or ())
                ),
                actions=tuple(
                    ActionAuditEntry.from_record(a) for a in (raw.get("actions") or ())
                ),
                traces=tuple(raw.get("traces") or ()),
                evaluations=tuple(raw.get("evaluations") or ()),
                metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
                created_at=raw.get("created_at", 0.0),
            )
        except AuditRecordCorruptedError:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            raise AuditRecordCorruptedError(f"审计包字段损坏: {exc}") from exc

class AuditStore(Protocol):
    """审计包存储协议：支持按 audit_id 读取与按任意结果标识反向溯源。"""

    async def save(self, bundle: AuditBundle) -> None:
        """持久化保存一条 AuditBundle。"""

    async def load(self, audit_id: str) -> AuditBundle | None:
        """按 audit_id 读取；不存在返回 None。"""

    async def get(self, audit_id: str) -> AuditBundle:
        """按 audit_id 读取；不存在抛 AuditRecordNotFoundError。"""

    async def find_by_run(self, run_id: str) -> list[AuditBundle]:
        """按 run_id 反查全部关联审计包（按 created_at 升序）。"""

    async def find_by_reply(self, reply_id: str) -> list[AuditBundle]:
        """按 reply_id 反查全部关联审计包（按 created_at 升序）。"""

    async def find_by_action_key(self, action_key: str) -> list[AuditBundle]:
        """按 action_key 反查触发该副作用动作的审计包。"""

    async def find_by_evaluation(self, evaluation_id: str) -> list[AuditBundle]:
        """按 evaluation_id 反查对应结果的审计包。"""


class InMemoryAuditStore:
    """线程安全的内存审计包存储（深拷贝隔离）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    async def save(self, bundle: AuditBundle) -> None:
        raw = bundle.to_record()
        with self._lock:
            self._items[bundle.audit_id] = raw

    async def load(self, audit_id: str) -> AuditBundle | None:
        safe_id = validate_record_id(
            audit_id,
            "audit_id",
        )
        with self._lock:
            raw = self._items.get(safe_id)
            if raw is None:
                return None
            return AuditBundle.from_record(copy.deepcopy(raw))

    async def get(self, audit_id: str) -> AuditBundle:
        loaded = await self.load(audit_id)
        if loaded is None:
            raise AuditRecordNotFoundError(f"未找到审计记录: {audit_id}")
        return loaded

    def _all_bundles(self) -> list[AuditBundle]:
        with self._lock:
            raws = [copy.deepcopy(v) for v in self._items.values()]
        bundles = [AuditBundle.from_record(r) for r in raws]
        bundles.sort(key=lambda b: b.created_at)
        return bundles

    async def find_by_run(self, run_id: str) -> list[AuditBundle]:
        return [b for b in self._all_bundles() if b.run_id == run_id]

    async def find_by_reply(self, reply_id: str) -> list[AuditBundle]:
        return [b for b in self._all_bundles() if b.reply_id == reply_id]

    async def find_by_action_key(self, action_key: str) -> list[AuditBundle]:
        return [b for b in self._all_bundles() if action_key in b.action_keys]

    async def find_by_evaluation(self, evaluation_id: str) -> list[AuditBundle]:
        return [b for b in self._all_bundles() if evaluation_id in b.evaluation_ids]


class JsonFileAuditStore:
    """本地原子 JSON 审计包存储（每条 audit_id 独立文件，支持跨重启反向溯源）。"""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self._lock = asyncio.Lock()

    def _path_for(self, audit_id: str) -> Path:
        safe_id = validate_record_id(
            audit_id,
            "audit_id",
        )
        return self.base_dir / f"{safe_id}.json"

    def _read_sync(self, audit_id: str) -> AuditBundle | None:
        path = self._path_for(audit_id)
        if not path.exists():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AuditRecordCorruptedError(
                f"读取审计文件失败({audit_id}): {exc}"
            ) from exc
        bundle = AuditBundle.from_record(raw)
        if bundle.audit_id != audit_id:
            raise AuditRecordCorruptedError(
                f"审计包主键不匹配: 文件期望 {audit_id}，实际 {bundle.audit_id}"
            )
        return bundle

    def _write_sync(self, bundle: AuditBundle) -> None:
        self.base_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        target = self._path_for(bundle.audit_id)
        payload = json.dumps(
            bundle.to_record(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=str,
        )
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.base_dir),
            prefix=f".{bundle.audit_id}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(
                fd,
                "w",
                encoding="utf-8",
            ) as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(
                tmp_name,
                target,
            )
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    def _list_all_sync(self) -> list[AuditBundle]:
        if not self.base_dir.exists():
            return []
        items: list[AuditBundle] = []
        for path in self.base_dir.glob("*.json"):
            bundle = self._read_sync(path.stem)
            if bundle is not None:
                items.append(bundle)
        items.sort(key=lambda b: b.created_at)
        return items

    async def save(self, bundle: AuditBundle) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._write_sync,
                bundle,
            )

    async def load(self, audit_id: str) -> AuditBundle | None:
        safe_id = validate_record_id(
            audit_id,
            "audit_id",
        )
        async with self._lock:
            return await asyncio.to_thread(
                self._read_sync,
                safe_id,
            )

    async def get(self, audit_id: str) -> AuditBundle:
        loaded = await self.load(audit_id)
        if loaded is None:
            raise AuditRecordNotFoundError(f"未找到审计记录: {audit_id}")
        return loaded

    async def find_by_run(self, run_id: str) -> list[AuditBundle]:
        async with self._lock:
            items = await asyncio.to_thread(self._list_all_sync)
        return [b for b in items if b.run_id == run_id]

    async def find_by_reply(self, reply_id: str) -> list[AuditBundle]:
        async with self._lock:
            items = await asyncio.to_thread(self._list_all_sync)
        return [b for b in items if b.reply_id == reply_id]

    async def find_by_action_key(self, action_key: str) -> list[AuditBundle]:
        async with self._lock:
            items = await asyncio.to_thread(self._list_all_sync)
        return [b for b in items if action_key in b.action_keys]

    async def find_by_evaluation(self, evaluation_id: str) -> list[AuditBundle]:
        async with self._lock:
            items = await asyncio.to_thread(self._list_all_sync)
        return [b for b in items if evaluation_id in b.evaluation_ids]


async def trace_lineage(
    store: AuditStore,
    *,
    audit_id: str | None = None,
    run_id: str | None = None,
    reply_id: str | None = None,
    evaluation_id: str | None = None,
    action_key: str | None = None,
) -> AuditBundle | None:
    """从任意结果句柄反向追溯其最新的完整审计包（支持 audit/run/reply/evaluation/action_key）。"""
    if audit_id is not None:
        return await store.load(audit_id)
    if evaluation_id is not None:
        matches = await store.find_by_evaluation(evaluation_id)
        return matches[-1] if matches else None
    if reply_id is not None:
        matches = await store.find_by_reply(reply_id)
        return matches[-1] if matches else None
    if action_key is not None:
        matches = await store.find_by_action_key(action_key)
        return matches[-1] if matches else None
    if run_id is not None:
        matches = await store.find_by_run(run_id)
        return matches[-1] if matches else None
    raise ValueError("trace_lineage 至少需要提供一个检索标识")


class AuditAssembler:
    """跨存储审计组装器：关联运行、输入来源、审批、动作回执、Trace 与评测记录。"""

    def __init__(
        self,
        *,
        run_store: RunStore | None = None,
        receipt_store: ActionReceiptStore | None = None,
        evaluation_store: EvaluationRecordStore | None = None,
        audit_store: AuditStore | None = None,
    ) -> None:
        self.run_store = run_store
        self.receipt_store = receipt_store
        self.evaluation_store = evaluation_store
        self.audit_store = audit_store

    @staticmethod
    def _normalize_sources(
        sources: Iterable[InputSourceRecord | KnowledgeSource | dict[str, Any]],
    ) -> tuple[InputSourceRecord, ...]:
        result: list[InputSourceRecord] = []
        for item in sources:
            if isinstance(item, InputSourceRecord):
                result.append(item)
            elif isinstance(item, KnowledgeSource):
                result.append(InputSourceRecord.from_knowledge_source(item))
            elif isinstance(item, dict):
                result.append(InputSourceRecord.from_record(item))
            else:
                raise TypeError(f"不支持的来源类型: {type(item).__name__}")
        return tuple(result)

    @staticmethod
    def _correlate_actions(
        *,
        tool_results: list[ToolResult],
        receipts: list[ActionReceipt],
        approvals: list[ApprovalDecisionRecord],
        traces: list[dict[str, Any]],
    ) -> tuple[ActionAuditEntry, ...]:
        approval_by_call: dict[str, tuple[str, bool, str]] = {}
        for appr in approvals:
            for cid, approved in appr.decisions.items():
                approval_by_call[cid] = (
                    appr.actor_id,
                    approved,
                    appr.tool_names.get(cid, ""),
                )

        receipt_by_key: dict[str, ActionReceipt] = {
            r.action_key: r for r in receipts
        }
        receipt_by_call: dict[str, ActionReceipt] = {
            r.tool_call_id: r for r in receipts if r.tool_call_id
        }

        span_by_key: dict[str, dict[str, Any]] = {}
        spans_by_tool: dict[str, list[dict[str, Any]]] = {}
        all_tool_spans: list[dict[str, Any]] = []
        for tr in traces:
            tid = tr.get("trace_id")
            for sp in tr.get("spans") or ():
                if not isinstance(sp, dict) or sp.get("kind") != "tool":
                    continue
                enriched = dict(sp)
                enriched.setdefault("trace_id", tid)
                all_tool_spans.append(enriched)
                attrs = enriched.get("attributes") or {}
                ak = attrs.get("action_key")
                if isinstance(ak, str) and ak:
                    span_by_key[ak] = enriched
                tname = str(enriched.get("name") or "")
                if tname:
                    spans_by_tool.setdefault(tname, []).append(enriched)

        consumed_receipt_keys: set[str] = set()
        consumed_call_ids: set[str] = set()
        consumed_span_ids: set[str] = set()
        entries: list[ActionAuditEntry] = []

        def _pop_span(
            tool_name: str,
            action_key: str | None,
        ) -> dict[str, Any] | None:
            if action_key and action_key in span_by_key:
                sp = span_by_key[action_key]
                sid = str(sp.get("span_id") or "")
                if sid not in consumed_span_ids:
                    if sid:
                        consumed_span_ids.add(sid)
                    return sp
            for sp in spans_by_tool.get(tool_name, ()):
                sid = str(sp.get("span_id") or "")
                if sid not in consumed_span_ids:
                    if sid:
                        consumed_span_ids.add(sid)
                    return sp
            return None

        # 1. 以运行期 ToolResult 为主轴对齐回执、审批与 Span
        for tr in tool_results:
            rec = (
                receipt_by_key.get(tr.action_key)
                if tr.action_key
                else receipt_by_call.get(tr.tool_call_id)
            )
            if rec is not None:
                consumed_receipt_keys.add(rec.action_key)
            if tr.tool_call_id:
                consumed_call_ids.add(tr.tool_call_id)
            appr_info = approval_by_call.get(tr.tool_call_id)
            action_key = (
                rec.action_key
                if rec is not None
                else tr.action_key
            )
            sp = _pop_span(
                tr.name,
                action_key,
            )
            status = (
                rec.status.value
                if rec is not None and rec.reconciled
                else (tr.status.value if tr.status is not None else ("SUCCEEDED" if tr.ok else "FAILED"))
            )
            ok = status == "SUCCEEDED" if rec is not None and rec.reconciled else tr.ok
            entries.append(
                ActionAuditEntry(
                    tool_name=tr.name,
                    tool_call_id=tr.tool_call_id,
                    action_key=action_key,
                    status=status,
                    ok=ok,
                    replayed=tr.replayed,
                    reconciled=rec.reconciled if rec is not None else False,
                    needs_verification=(
                        rec.needs_verification
                        if rec is not None and rec.reconciled
                        else tr.needs_verification
                    ),
                    supports_idempotency=(
                        rec.supports_idempotency
                        if rec is not None
                        else tr.supports_idempotency
                    ),
                    external_id=rec.external_id if rec is not None else None,
                    error_type=tr.error_type or (rec.error_type if rec is not None else None),
                    error_message=(
                        tr.error.message
                        if tr.error is not None
                        else (rec.error_message if rec is not None else None)
                    ),
                    approval_actor=appr_info[0] if appr_info else None,
                    approval_decision=appr_info[1] if appr_info else None,
                    trace_id=sp.get("trace_id") if sp else None,
                    span_id=sp.get("span_id") if sp else None,
                    duration_ms=tr.duration_ms,
                    arguments_summary=sp.get("input") if sp else None,
                    output_summary=(tr.content or (rec.content if rec else ""))[:300],
                )
            )

        # 2. 补录仅存于 ReceiptStore 的持久化回执（如跨进程事后组装）
        for rec in receipts:
            if rec.action_key in consumed_receipt_keys:
                continue
            consumed_receipt_keys.add(rec.action_key)
            if rec.tool_call_id:
                consumed_call_ids.add(rec.tool_call_id)
            appr_info = approval_by_call.get(rec.tool_call_id)
            sp = _pop_span(
                rec.tool_name,
                rec.action_key,
            )
            entries.append(
                ActionAuditEntry(
                    tool_name=rec.tool_name,
                    tool_call_id=rec.tool_call_id,
                    action_key=rec.action_key,
                    status=rec.status.value,
                    ok=rec.status.value == "SUCCEEDED",
                    replayed=False,
                    reconciled=rec.reconciled,
                    needs_verification=rec.needs_verification,
                    supports_idempotency=rec.supports_idempotency,
                    external_id=rec.external_id,
                    error_type=rec.error_type,
                    error_message=rec.error_message,
                    approval_actor=appr_info[0] if appr_info else None,
                    approval_decision=appr_info[1] if appr_info else None,
                    trace_id=sp.get("trace_id") if sp else None,
                    span_id=sp.get("span_id") if sp else None,
                    duration_ms=sp.get("duration_ms") if sp else None,
                    arguments_summary=sp.get("input") if sp else None,
                    output_summary=(rec.content or "")[:300],
                )
            )

        # 3. 补录被人工审批拒绝且未落回执的调用
        for cid, (actor_id, approved, tool_name) in approval_by_call.items():
            if cid in consumed_call_ids or approved:
                continue
            consumed_call_ids.add(cid)
            entries.append(
                ActionAuditEntry(
                    tool_name=tool_name or "rejected_tool",
                    tool_call_id=cid,
                    status="REJECTED",
                    ok=False,
                    error_type="rejected",
                    error_message="人工审批拒绝执行该动作",
                    approval_actor=actor_id,
                    approval_decision=False,
                )
            )

        # 4. 补录仅存在于 Trace Tool Span 的记录（如只读调用、越权拒绝或数据策略拦截）
        for sp in all_tool_spans:
            sid = str(sp.get("span_id") or "")
            if sid and sid in consumed_span_ids:
                continue
            if sid:
                consumed_span_ids.add(sid)
            attrs = sp.get("attributes") or {}
            tname = str(sp.get("name") or "unknown_tool")
            ok_flag = bool(attrs.get("ok", sp.get("status") == "ok"))
            raw_status = attrs.get("status")
            if isinstance(raw_status, str) and raw_status.strip():
                status = raw_status.strip().upper()
            else:
                status = "SUCCEEDED" if ok_flag else "FAILED"
            entries.append(
                ActionAuditEntry(
                    tool_name=tname,
                    action_key=attrs.get("action_key"),
                    status=status,
                    ok=ok_flag,
                    replayed=bool(attrs.get("replayed", False)),
                    needs_verification=bool(attrs.get("needs_verification", False)),
                    error_type=attrs.get("error_type") or sp.get("error"),
                    trace_id=sp.get("trace_id"),
                    span_id=sid or None,
                    duration_ms=sp.get("duration_ms"),
                    arguments_summary=sp.get("input"),
                    output_summary=str(sp.get("output") or "")[:300],
                )
            )

        return tuple(entries)

    async def assemble(
        self,
        *,
        run_id: str,
        session_id: str | None = None,
        reply_id: str | None = None,
        user_id: str = "default",
        tenant_id: str = "default",
        input_query: str = "",
        run_record: RunRecord | None = None,
        task_result: TaskResult | dict[str, Any] | None = None,
        sources: Iterable[InputSourceRecord | KnowledgeSource | dict[str, Any]] = (),
        approvals: Iterable[ApprovalDecisionRecord | dict[str, Any]] = (),
        tool_results: Iterable[ToolResult] = (),
        receipts: Iterable[ActionReceipt] = (),
        traces: Iterable[Trace | dict[str, Any]] = (),
        evaluations: Iterable[ReplyEvaluationRecord | dict[str, Any]] = (),
        metadata: dict[str, Any] | None = None,
    ) -> AuditBundle:
        if run_record is None and self.run_store is not None:
            run_record = await self.run_store.load(run_id)

        resolved_session = (
            session_id
            or (run_record.session_id if run_record is not None else None)
            or "default"
        )
        run_phase = (
            run_record.phase.value
            if run_record is not None
            else RunPhase.COMPLETED.value
        )

        # 合并回执（按 action_key 去重，显式传入覆盖同 key 旧快照）
        receipt_map: dict[str, ActionReceipt] = {}
        if self.receipt_store is not None:
            for stored in await self.receipt_store.list_by_run(run_id):
                receipt_map[stored.action_key] = stored
        for incoming in receipts:
            receipt_map[incoming.action_key] = incoming
        merged_receipts = list(receipt_map.values())

        # 合并评测记录（按 evaluation_id 去重）
        eval_map: dict[str, dict[str, Any]] = {}
        if self.evaluation_store is not None:
            for stored_ev in await self.evaluation_store.list_by_run(run_id):
                eval_map[stored_ev.evaluation_id] = stored_ev.to_record()
            if reply_id is not None:
                for stored_ev in await self.evaluation_store.list_by_reply(reply_id):
                    eval_map[stored_ev.evaluation_id] = stored_ev.to_record()
        for ev_item in evaluations:
            ev_dict = (
                ev_item.to_record()
                if isinstance(ev_item, ReplyEvaluationRecord)
                else dict(ev_item)
            )
            eid = str(ev_dict.get("evaluation_id") or f"ev_{len(eval_map)}")
            eval_map[eid] = ev_dict
        merged_evals = tuple(
            sorted(
                eval_map.values(),
                key=lambda item: float(item.get("created_at") or 0.0),
            )
        )

        # 标准化任务结果
        result_dict: dict[str, Any] | None = None
        if isinstance(task_result, TaskResult):
            result_dict = task_result.model_dump(mode="json")
        elif isinstance(task_result, dict):
            result_dict = copy.deepcopy(task_result)
        elif run_record is not None and run_record.result is not None:
            result_dict = copy.deepcopy(run_record.result)

        task_outcome: str | None = None
        result_summary = ""
        if result_dict is not None:
            raw_outcome = result_dict.get("outcome")
            if isinstance(raw_outcome, str) and raw_outcome.strip():
                task_outcome = raw_outcome.strip()
            result_summary = str(result_dict.get("text") or "").strip()[:300]

        norm_sources = self._normalize_sources(sources)
        norm_approvals = tuple(
            a if isinstance(a, ApprovalDecisionRecord) else ApprovalDecisionRecord.from_record(a)
            for a in approvals
        )
        norm_traces = tuple(
            t.to_dict() if isinstance(t, Trace) else dict(t)
            for t in traces
        )
        correlated_actions = self._correlate_actions(
            tool_results=list(tool_results),
            receipts=merged_receipts,
            approvals=list(norm_approvals),
            traces=list(norm_traces),
        )

        bundle = AuditBundle(
            run_id=run_id,
            session_id=resolved_session,
            reply_id=reply_id,
            user_id=user_id,
            tenant_id=tenant_id,
            agent_id=run_record.agent_id if run_record is not None else None,
            agent_version=run_record.agent_version if run_record is not None else None,
            config_hash=run_record.config_hash if run_record is not None else None,
            run_phase=run_phase,
            task_outcome=task_outcome,
            result_summary=result_summary,
            task_result=result_dict,
            input_query=input_query,
            sources=norm_sources,
            approvals=norm_approvals,
            actions=correlated_actions,
            traces=norm_traces,
            evaluations=merged_evals,
            metadata=metadata or {},
        )
        if self.audit_store is not None:
            await self.audit_store.save(bundle)
        return bundle


@dataclass(frozen=True)
class AuditExportResult:
    """单条审计包脱敏导出回执。"""

    allowed: bool
    payload: dict[str, Any] | None
    redacted_fields: tuple[str, ...] = ()
    blocked_reason: str = ""
    recipient: str = "audit:export"
    purpose: DataPurpose = DataPurpose.AUDIT_EXPORT


def export_audit_bundle(
    bundle: AuditBundle,
    *,
    data_policy: DataEgressPolicy | None = None,
    recipient: str = "audit:export",
    purpose: DataPurpose = DataPurpose.AUDIT_EXPORT,
    strict: bool = False,
) -> AuditExportResult:
    """按 DataEgressPolicy 对审计包做脱敏/拦截过滤，绝不修改内存原对象。"""
    policy: DataEgressPolicy = data_policy or AllowAllDataPolicy()
    ctx = EgressContext(
        recipient=recipient,
        purpose=purpose,
        tenant_id=bundle.tenant_id,
        user_id=bundle.user_id,
    )
    decision = policy.inspect(
        bundle.to_record(),
        ctx,
    )
    if not decision.allowed:
        if strict:
            raise DataPolicyViolationError(
                recipient=recipient,
                purpose=purpose,
                reason=decision.blocked_reason or "审计导出被数据策略拒绝",
                matched_fields=decision.redacted_fields,
            )
        return AuditExportResult(
            allowed=False,
            payload=None,
            redacted_fields=tuple(decision.redacted_fields),
            blocked_reason=decision.blocked_reason or "审计导出被数据策略拒绝",
            recipient=recipient,
            purpose=purpose,
        )

    payload = decision.payload
    if decision.redacted_fields:
        meta = dict(payload.get("metadata") or {})
        meta["audit_redacted_fields"] = list(decision.redacted_fields)
        payload["metadata"] = meta
    return AuditExportResult(
        allowed=True,
        payload=payload,
        redacted_fields=tuple(decision.redacted_fields),
        recipient=recipient,
        purpose=purpose,
    )


def export_audit_jsonl(
    bundles: Iterable[AuditBundle],
    path: str | Path,
    *,
    data_policy: DataEgressPolicy | None = None,
    recipient: str = "audit:export_jsonl",
    purpose: DataPurpose = DataPurpose.AUDIT_EXPORT,
    strict: bool = True,
) -> dict[str, Any]:
    """将一批审计包按数据策略脱敏后原子写入 JSONL 文件，供外部合规或 SIEM 消费。"""
    target = Path(path)
    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    lines: list[str] = []
    exported = 0
    blocked = 0
    redacted_total = 0

    for bundle in bundles:
        res = export_audit_bundle(
            bundle,
            data_policy=data_policy,
            recipient=recipient,
            purpose=purpose,
            strict=strict,
        )
        if not res.allowed or res.payload is None:
            blocked += 1
            continue
        exported += 1
        redacted_total += len(res.redacted_fields)
        lines.append(
            json.dumps(
                res.payload,
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
        )

    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as fh:
            for line in lines:
                fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(
            tmp_name,
            target,
        )
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise

    return {
        "exported": exported,
        "blocked": blocked,
        "redacted_total": redacted_total,
        "path": str(target),
    }