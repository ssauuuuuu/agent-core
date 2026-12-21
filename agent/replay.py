"""脱敏回放、结果更正版本链与下游引用影响面定位。"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agent.audit import AuditBundle, export_audit_bundle
from agent.data_policy import (
    DataEgressPolicy,
    DataPurpose,
    RuleBasedDataPolicy,
)
from agent.evaluation_record import (
    ReplyEvaluationRecord,
    validate_record_id,
)
from agent.evaluators import EvaluationInput, ReplyEvaluator
from agent.result import TaskOutcome
from agent.run_state import RunPhase
from agent.success_criteria import (
    SuccessVerdict,
    TaskSuccessCriteria,
    VerdictContext,
    evaluate_task_success,
)
from agent.tools.contracts import ToolResult, ToolResultStatus
from agent.tools.receipts import (
    ActionReceipt,
    ActionReceiptStatus,
    compute_args_digest,
)

REPLAY_CASE_VERSION = 1
CORRECTION_RECORD_VERSION = 1


class ReplayError(RuntimeError):
    """脱敏回放与用例加载异常基类。"""


class CorrectionError(RuntimeError):
    """结果更正版本链或下游引用校验异常。"""


def new_replay_case_id() -> str:
    return f"rpl_{uuid.uuid4().hex[:16]}"


def new_correction_id() -> str:
    return f"cor_{uuid.uuid4().hex[:16]}"


def new_downstream_ref_id() -> str:
    return f"dref_{uuid.uuid4().hex[:16]}"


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


def _atomic_write_text(
    target: Path,
    content: str,
) -> None:
    target.parent.mkdir(
        parents=True,
        exist_ok=True,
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
            fh.write(content)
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


# ================================================================== 1. 脱敏回放与固化用例
@dataclass(frozen=True)
class ReplayToolStub:
    """固化在回放用例中的单次脱敏工具结果快照（回放时绝不触发真实外部副作用）。"""

    tool_name: str
    status: str = "SUCCEEDED"
    ok: bool = True
    tool_call_id: str = ""
    arguments: Any = None
    content: str = ""
    data: Any = None
    error_type: str | None = None
    action_key: str | None = None
    external_id: str | None = None
    reconciled: bool = False
    needs_verification: bool = False
    supports_idempotency: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "tool_name",
            _clean_required_str(
                self.tool_name,
                "stub.tool_name",
            ),
        )
        object.__setattr__(
            self,
            "status",
            _clean_required_str(
                self.status,
                "stub.status",
            ).upper(),
        )
        object.__setattr__(self, "tool_call_id", (self.tool_call_id or "").strip())
        object.__setattr__(self, "arguments", copy.deepcopy(self.arguments))
        object.__setattr__(self, "content", str(self.content or ""))
        object.__setattr__(self, "data", copy.deepcopy(self.data))
        for opt in ("error_type", "action_key", "external_id"):
            object.__setattr__(
                self,
                opt,
                _clean_optional_str(
                    getattr(self, opt),
                    f"stub.{opt}",
                ),
            )

    def to_tool_result(self, fallback_call_id: str = "replay_call") -> ToolResult:
        """把保存的快照还原为 ToolResult，供规则判定与评测器离线复验。"""
        if self.status == "SUCCEEDED":
            tr_status = ToolResultStatus.SUCCEEDED
        elif self.status in ("UNKNOWN", "PENDING") or self.needs_verification:
            tr_status = ToolResultStatus.UNKNOWN
        else:
            tr_status = ToolResultStatus.FAILED
        return ToolResult(
            tool_call_id=self.tool_call_id or fallback_call_id,
            name=self.tool_name,
            content=self.content,
            ok=self.ok and tr_status is ToolResultStatus.SUCCEEDED,
            error_type=self.error_type,
            status=tr_status,
            data=copy.deepcopy(self.data),
            needs_verification=self.needs_verification or tr_status is ToolResultStatus.UNKNOWN,
            action_key=self.action_key,
            replayed=True,
            supports_idempotency=self.supports_idempotency,
        )

    def to_receipt(
        self,
        *,
        run_id: str,
        session_id: str,
    ) -> ActionReceipt | None:
        """若快照关联了 action_key，还原持久化 ActionReceipt 供回放核验。"""
        if self.action_key is None:
            return None
        if self.status == "SUCCEEDED":
            rec_status = ActionReceiptStatus.SUCCEEDED
        elif self.status == "PENDING":
            rec_status = ActionReceiptStatus.PENDING
        elif self.status == "UNKNOWN" or self.needs_verification:
            rec_status = ActionReceiptStatus.UNKNOWN
        else:
            rec_status = ActionReceiptStatus.FAILED
        args_obj = self.arguments if isinstance(self.arguments, dict) else {"raw": self.arguments}
        return ActionReceipt(
            action_key=self.action_key,
            tool_name=self.tool_name,
            args_digest=compute_args_digest(args_obj),
            tool_call_id=self.tool_call_id,
            run_id=run_id,
            session_id=session_id,
            supports_idempotency=bool(self.supports_idempotency),
            status=rec_status,
            content=self.content,
            data=copy.deepcopy(self.data),
            external_id=self.external_id,
            error_type=self.error_type,
            needs_verification=self.needs_verification or rec_status is ActionReceiptStatus.UNKNOWN,
            reconciled=self.reconciled,
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "arguments": copy.deepcopy(self.arguments),
            "status": self.status,
            "ok": self.ok,
            "content": self.content,
            "data": copy.deepcopy(self.data),
            "error_type": self.error_type,
            "action_key": self.action_key,
            "external_id": self.external_id,
            "reconciled": self.reconciled,
            "needs_verification": self.needs_verification,
            "supports_idempotency": self.supports_idempotency,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> ReplayToolStub:
        if not isinstance(raw, dict):
            raise ReplayError("ReplayToolStub 必须是 JSON 对象")
        return cls(
            tool_name=raw.get("tool_name", ""),
            tool_call_id=raw.get("tool_call_id", ""),
            arguments=raw.get("arguments"),
            status=raw.get("status", "SUCCEEDED"),
            ok=bool(raw.get("ok", False)),
            content=raw.get("content", ""),
            data=raw.get("data"),
            error_type=raw.get("error_type"),
            action_key=raw.get("action_key"),
            external_id=raw.get("external_id"),
            reconciled=bool(raw.get("reconciled", False)),
            needs_verification=bool(raw.get("needs_verification", False)),
            supports_idempotency=raw.get("supports_idempotency"),
        )


@dataclass(frozen=True)
class ReplayCase:
    """从脱敏审计包固化的可复现回归用例（绑定原审计 ID、脱敏入参与保存的工具结果）。"""

    case_id: str
    source_audit_id: str
    source_run_id: str
    session_id: str
    source_reply_id: str | None = None
    user_query: str = ""
    original_reply_text: str = ""
    original_outcome: str | None = None
    run_phase: str = RunPhase.COMPLETED.value
    tool_stubs: tuple[ReplayToolStub, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    expected_facts: tuple[str, ...] = ()
    expected_outcome: str | None = None
    redacted_fields: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    schema_version: int = REPLAY_CASE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "case_id",
            validate_record_id(
                self.case_id,
                "case_id",
            ),
        )
        object.__setattr__(
            self,
            "source_audit_id",
            _clean_required_str(
                self.source_audit_id,
                "source_audit_id",
            ),
        )
        object.__setattr__(
            self,
            "source_run_id",
            _clean_required_str(
                self.source_run_id,
                "source_run_id",
            ),
        )
        object.__setattr__(
            self,
            "session_id",
            _clean_required_str(
                self.session_id,
                "session_id",
            ),
        )
        object.__setattr__(
            self,
            "source_reply_id",
            _clean_optional_str(
                self.source_reply_id,
                "source_reply_id",
            ),
        )
        object.__setattr__(
            self,
            "original_outcome",
            _clean_optional_str(
                self.original_outcome,
                "original_outcome",
            ),
        )
        object.__setattr__(
            self,
            "expected_outcome",
            _clean_optional_str(
                self.expected_outcome,
                "expected_outcome",
            ),
        )
        object.__setattr__(
            self,
            "tool_stubs",
            tuple(
                s if isinstance(s, ReplayToolStub) else ReplayToolStub.from_record(s)
                for s in self.tool_stubs
            ),
        )
        object.__setattr__(
            self,
            "sources",
            tuple(copy.deepcopy(dict(s)) for s in self.sources),
        )
        object.__setattr__(
            self,
            "expected_facts",
            tuple(str(f).strip() for f in self.expected_facts if str(f).strip()),
        )
        object.__setattr__(
            self,
            "redacted_fields",
            tuple(str(f) for f in self.redacted_fields),
        )
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))
        object.__setattr__(
            self,
            "created_at",
            _clean_finite_float(
                self.created_at,
                "case.created_at",
            ),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "case_id": self.case_id,
            "source_audit_id": self.source_audit_id,
            "source_run_id": self.source_run_id,
            "session_id": self.session_id,
            "source_reply_id": self.source_reply_id,
            "user_query": self.user_query,
            "original_reply_text": self.original_reply_text,
            "original_outcome": self.original_outcome,
            "run_phase": self.run_phase,
            "tool_stubs": [s.to_record() for s in self.tool_stubs],
            "sources": [copy.deepcopy(s) for s in self.sources],
            "expected_facts": list(self.expected_facts),
            "expected_outcome": self.expected_outcome,
            "redacted_fields": list(self.redacted_fields),
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> ReplayCase:
        if not isinstance(raw, dict):
            raise ReplayError("ReplayCase 必须是 JSON 对象")
        ver = raw.get("schema_version")
        if isinstance(ver, bool) or not isinstance(ver, int) or ver < 1 or ver > REPLAY_CASE_VERSION:
            raise ReplayError(f"不支持的 ReplayCase 版本: {ver!r}")
        return cls(
            schema_version=ver,
            case_id=raw.get("case_id", ""),
            source_audit_id=raw.get("source_audit_id", ""),
            source_run_id=raw.get("source_run_id", ""),
            session_id=raw.get("session_id", ""),
            source_reply_id=raw.get("source_reply_id"),
            user_query=raw.get("user_query", ""),
            original_reply_text=raw.get("original_reply_text", ""),
            original_outcome=raw.get("original_outcome"),
            run_phase=raw.get("run_phase", RunPhase.COMPLETED.value),
            tool_stubs=tuple(
                ReplayToolStub.from_record(s) for s in (raw.get("tool_stubs") or ())
            ),
            sources=tuple(raw.get("sources") or ()),
            expected_facts=tuple(raw.get("expected_facts") or ()),
            expected_outcome=raw.get("expected_outcome"),
            redacted_fields=tuple(raw.get("redacted_fields") or ()),
            metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
            created_at=raw.get("created_at", 0.0),
        )


def build_replay_case_from_audit(
    bundle: AuditBundle,
    *,
    data_policy: DataEgressPolicy | None = None,
    case_id: str | None = None,
    expected_facts: Iterable[str] = (),
    expected_outcome: TaskOutcome | str | None = None,
    recipient: str = "audit:replay_fixture",
    strict: bool = True,
) -> ReplayCase:
    """先按数据策略脱敏 AuditBundle，再提取可复现的离线 ReplayCase（默认启用 default_safe 脱敏）。"""
    effective_policy = (
        data_policy
        if data_policy is not None
        else RuleBasedDataPolicy.default_safe()
    )
    exported = export_audit_bundle(
        bundle,
        data_policy=effective_policy,
        recipient=recipient,
        purpose=DataPurpose.AUDIT_EXPORT,
        strict=strict,
    )
    if not exported.allowed or exported.payload is None:
        raise ReplayError(f"审计包被数据策略拦截，无法生成回放用例: {exported.blocked_reason}")

    sanitized = exported.payload
    stubs: list[ReplayToolStub] = []
    for act in sanitized.get("actions") or ():
        stubs.append(
            ReplayToolStub(
                tool_name=str(act.get("tool_name") or ""),
                tool_call_id=str(act.get("tool_call_id") or ""),
                arguments=act.get("arguments_summary"),
                status=str(act.get("status") or "FAILED"),
                ok=bool(act.get("ok", False)),
                content=str(act.get("output_summary") or ""),
                error_type=act.get("error_type"),
                action_key=act.get("action_key"),
                external_id=act.get("external_id"),
                reconciled=bool(act.get("reconciled", False)),
                needs_verification=bool(act.get("needs_verification", False)),
                supports_idempotency=act.get("supports_idempotency"),
            )
        )

    exp_out = (
        expected_outcome.value
        if isinstance(expected_outcome, TaskOutcome)
        else expected_outcome
    )
    return ReplayCase(
        case_id=case_id or new_replay_case_id(),
        source_audit_id=bundle.audit_id,
        source_run_id=bundle.run_id,
        session_id=bundle.session_id,
        source_reply_id=bundle.reply_id,
        user_query=str(sanitized.get("input_query") or ""),
        original_reply_text=str(sanitized.get("result_summary") or ""),
        original_outcome=sanitized.get("task_outcome"),
        run_phase=str(sanitized.get("run_phase") or RunPhase.COMPLETED.value),
        tool_stubs=tuple(stubs),
        sources=tuple(sanitized.get("sources") or ()),
        expected_facts=tuple(expected_facts),
        expected_outcome=exp_out,
        redacted_fields=exported.redacted_fields,
        metadata={
            "agent_id": sanitized.get("agent_id"),
            "agent_version": sanitized.get("agent_version"),
            "config_hash": sanitized.get("config_hash"),
        },
    )


def save_replay_cases_jsonl(
    cases: Iterable[ReplayCase],
    path: str | Path,
) -> int:
    """将脱敏回放用例原子写入 JSONL 文件，返回写入条数。"""
    lines: list[str] = []
    for case in cases:
        lines.append(
            json.dumps(
                case.to_record(),
                ensure_ascii=False,
                allow_nan=False,
                default=str,
            )
        )
    content = "\n".join(lines) + ("\n" if lines else "")
    _atomic_write_text(
        Path(path),
        content,
    )
    return len(lines)


def load_replay_cases_jsonl(path: str | Path) -> list[ReplayCase]:
    """从 JSONL 文件读取固化的脱敏回放用例。"""
    file_path = Path(path)
    if not file_path.exists():
        raise ReplayError(f"回放用例文件不存在: {file_path}")
    cases: list[ReplayCase] = []
    for idx, line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ReplayError(f"回放用例第 {idx} 行 JSON 损坏: {exc}") from exc
        cases.append(ReplayCase.from_record(raw))
    return cases


ReplayReplyFn = Callable[
    [ReplayCase, tuple[ToolResult, ...]],
    str | Awaitable[str],
]


@dataclass(frozen=True)
class ReplayOutcome:
    """单条脱敏回放的执行结果（明确标注复用保存的工具结果与结论变化）。"""

    case_id: str
    source_run_id: str
    replayed_reply_text: str
    used_recorded_tools: bool
    replayed_tool_count: int
    original_outcome: str | None
    replayed_outcome: str | None
    matched_expected: bool | None
    verdict: SuccessVerdict | None = None
    evaluation: ReplyEvaluationRecord | None = None


async def run_sanitized_replay(
    case: ReplayCase,
    *,
    replay_reply_fn: ReplayReplyFn | None = None,
    criteria: TaskSuccessCriteria | None = None,
    evaluator: ReplyEvaluator | None = None,
) -> ReplayOutcome:
    """严格使用保存的脱敏工具结果进行离线回放（零真实副作用调用），并可选重跑规则/评测器。"""
    replayed_results = tuple(
        stub.to_tool_result(fallback_call_id=f"{case.case_id}_t{idx + 1}")
        for idx, stub in enumerate(case.tool_stubs)
    )
    replayed_receipts = tuple(
        rec
        for stub in case.tool_stubs
        if (
            rec := stub.to_receipt(
                run_id=case.source_run_id,
                session_id=case.session_id,
            )
        )
        is not None
    )

    if replay_reply_fn is not None:
        raw_reply = replay_reply_fn(
            case,
            replayed_results,
        )
        reply_text = (
            await raw_reply
            if inspect.isawaitable(raw_reply)
            else str(raw_reply)
        )
    else:
        reply_text = case.original_reply_text

    effective_criteria = criteria
    if effective_criteria is None and case.expected_facts:
        effective_criteria = TaskSuccessCriteria(
            required_facts=case.expected_facts,
        )

    verdict: SuccessVerdict | None = None
    replayed_outcome: str | None = case.original_outcome
    if effective_criteria is not None:
        v_ctx = VerdictContext(
            run_id=case.source_run_id,
            run_phase=RunPhase(case.run_phase),
            text=reply_text,
            tool_results=replayed_results,
            receipts=replayed_receipts,
            sources=case.sources,
        )
        verdict = evaluate_task_success(
            effective_criteria,
            v_ctx,
        )
        replayed_outcome = verdict.outcome.value

    evaluation: ReplyEvaluationRecord | None = None
    if evaluator is not None:
        eval_input = EvaluationInput(
            reply_id=case.source_reply_id or f"rep_{case.case_id}",
            run_id=case.source_run_id,
            session_id=case.session_id,
            user_query=case.user_query,
            reply_text=reply_text,
            run_phase=RunPhase(case.run_phase),
            tool_results=replayed_results,
            receipts=replayed_receipts,
            sources=case.sources,
        )
        evaluation = await evaluator.evaluate(eval_input)

    matched_expected: bool | None = None
    if case.expected_outcome is not None:
        matched_expected = replayed_outcome == case.expected_outcome

    return ReplayOutcome(
        case_id=case.case_id,
        source_run_id=case.source_run_id,
        replayed_reply_text=reply_text,
        used_recorded_tools=True,
        replayed_tool_count=len(replayed_results),
        original_outcome=case.original_outcome,
        replayed_outcome=replayed_outcome,
        matched_expected=matched_expected,
        verdict=verdict,
        evaluation=evaluation,
    )


# ================================================================== 2. 结果更正版本链与下游引用定位
@dataclass(frozen=True)
class DownstreamRef:
    """记录消费某次运行/回复/评测结论的下游引用（如工单、报表、通知、缓存或子任务）。"""

    kind: str  # ticket | report | notification | cache | downstream_run
    target_id: str
    referenced_run_id: str
    ref_id: str = field(default_factory=new_downstream_ref_id)
    referenced_reply_id: str | None = None
    referenced_evaluation_id: str | None = None
    referenced_version: int = 0  # 0 表示消费原始结论，>=1 表示已同步至第 N 个更正版本
    owner: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "ref_id",
            validate_record_id(
                self.ref_id,
                "downstream.ref_id",
            ),
        )
        object.__setattr__(
            self,
            "kind",
            _clean_required_str(
                self.kind,
                "downstream.kind",
            ),
        )
        object.__setattr__(
            self,
            "target_id",
            _clean_required_str(
                self.target_id,
                "downstream.target_id",
            ),
        )
        object.__setattr__(
            self,
            "referenced_run_id",
            _clean_required_str(
                self.referenced_run_id,
                "downstream.referenced_run_id",
            ),
        )
        object.__setattr__(
            self,
            "referenced_reply_id",
            _clean_optional_str(
                self.referenced_reply_id,
                "downstream.referenced_reply_id",
            ),
        )
        object.__setattr__(
            self,
            "referenced_evaluation_id",
            _clean_optional_str(
                self.referenced_evaluation_id,
                "downstream.referenced_evaluation_id",
            ),
        )
        if (
            isinstance(self.referenced_version, bool)
            or not isinstance(self.referenced_version, int)
            or self.referenced_version < 0
        ):
            raise ValueError("downstream.referenced_version 必须是 >= 0 的整数")
        object.__setattr__(self, "owner", (self.owner or "").strip())
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))
        object.__setattr__(
            self,
            "created_at",
            _clean_finite_float(
                self.created_at,
                "downstream.created_at",
            ),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "kind": self.kind,
            "target_id": self.target_id,
            "referenced_run_id": self.referenced_run_id,
            "referenced_reply_id": self.referenced_reply_id,
            "referenced_evaluation_id": self.referenced_evaluation_id,
            "referenced_version": self.referenced_version,
            "owner": self.owner,
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> DownstreamRef:
        if not isinstance(raw, dict):
            raise CorrectionError("DownstreamRef 必须是 JSON 对象")
        return cls(
            ref_id=raw.get("ref_id", ""),
            kind=raw.get("kind", ""),
            target_id=raw.get("target_id", ""),
            referenced_run_id=raw.get("referenced_run_id", ""),
            referenced_reply_id=raw.get("referenced_reply_id"),
            referenced_evaluation_id=raw.get("referenced_evaluation_id"),
            referenced_version=int(raw.get("referenced_version", 0)),
            owner=raw.get("owner", ""),
            metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
            created_at=raw.get("created_at", 0.0),
        )


@dataclass(frozen=True)
class ResultCorrection:
    """不可变的结果更正版本记录：严格关联更正前后结论、评测版本与更正链。"""

    run_id: str
    version_number: int
    previous_outcome: str
    corrected_outcome: str
    reason: str
    actor_id: str
    correction_id: str = field(default_factory=new_correction_id)
    reply_id: str | None = None
    supersedes_correction_id: str | None = None
    previous_text: str = ""
    corrected_text: str = ""
    previous_evaluation_id: str | None = None
    corrected_evaluation_id: str | None = None
    evidence_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    schema_version: int = CORRECTION_RECORD_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "correction_id",
            validate_record_id(
                self.correction_id,
                "correction_id",
            ),
        )
        object.__setattr__(
            self,
            "run_id",
            _clean_required_str(
                self.run_id,
                "correction.run_id",
            ),
        )
        if (
            isinstance(self.version_number, bool)
            or not isinstance(self.version_number, int)
            or self.version_number < 1
        ):
            raise ValueError("version_number 必须是 >= 1 的整数")
        object.__setattr__(
            self,
            "previous_outcome",
            _clean_required_str(
                self.previous_outcome,
                "previous_outcome",
            ),
        )
        object.__setattr__(
            self,
            "corrected_outcome",
            _clean_required_str(
                self.corrected_outcome,
                "corrected_outcome",
            ),
        )
        object.__setattr__(
            self,
            "reason",
            _clean_required_str(
                self.reason,
                "correction.reason",
            ),
        )
        object.__setattr__(
            self,
            "actor_id",
            _clean_required_str(
                self.actor_id,
                "correction.actor_id",
            ),
        )
        for opt in (
            "reply_id",
            "supersedes_correction_id",
            "previous_evaluation_id",
            "corrected_evaluation_id",
        ):
            object.__setattr__(
                self,
                opt,
                _clean_optional_str(
                    getattr(self, opt),
                    f"correction.{opt}",
                ),
            )
        if self.version_number > 1 and self.supersedes_correction_id is None:
            raise ValueError("version_number > 1 时必须指定 supersedes_correction_id 维持更正链")
        if self.supersedes_correction_id == self.correction_id:
            raise ValueError("supersedes_correction_id 不能指向当前记录自身")
        object.__setattr__(
            self,
            "evidence_refs",
            tuple(str(r).strip() for r in self.evidence_refs if str(r).strip()),
        )
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))
        object.__setattr__(
            self,
            "created_at",
            _clean_finite_float(
                self.created_at,
                "correction.created_at",
            ),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "correction_id": self.correction_id,
            "run_id": self.run_id,
            "reply_id": self.reply_id,
            "version_number": self.version_number,
            "supersedes_correction_id": self.supersedes_correction_id,
            "previous_outcome": self.previous_outcome,
            "corrected_outcome": self.corrected_outcome,
            "previous_text": self.previous_text,
            "corrected_text": self.corrected_text,
            "previous_evaluation_id": self.previous_evaluation_id,
            "corrected_evaluation_id": self.corrected_evaluation_id,
            "reason": self.reason,
            "actor_id": self.actor_id,
            "evidence_refs": list(self.evidence_refs),
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> ResultCorrection:
        if not isinstance(raw, dict):
            raise CorrectionError("ResultCorrection 必须是 JSON 对象")
        ver = raw.get("schema_version")
        if (
            isinstance(ver, bool)
            or not isinstance(ver, int)
            or ver < 1
            or ver > CORRECTION_RECORD_VERSION
        ):
            raise CorrectionError(f"不支持的 ResultCorrection 版本: {ver!r}")
        return cls(
            schema_version=ver,
            correction_id=raw.get("correction_id", ""),
            run_id=raw.get("run_id", ""),
            reply_id=raw.get("reply_id"),
            version_number=int(raw.get("version_number", 0)),
            supersedes_correction_id=raw.get("supersedes_correction_id"),
            previous_outcome=raw.get("previous_outcome", ""),
            corrected_outcome=raw.get("corrected_outcome", ""),
            previous_text=raw.get("previous_text", ""),
            corrected_text=raw.get("corrected_text", ""),
            previous_evaluation_id=raw.get("previous_evaluation_id"),
            corrected_evaluation_id=raw.get("corrected_evaluation_id"),
            reason=raw.get("reason", ""),
            actor_id=raw.get("actor_id", ""),
            evidence_refs=tuple(raw.get("evidence_refs") or ()),
            metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
            created_at=raw.get("created_at", 0.0),
        )


@dataclass(frozen=True)
class CorrectionImpactReport:
    """结果更正影响面报告：展示完整版本链与所有消费了过时版本的下游引用。"""

    run_id: str
    latest_version: int
    latest_correction: ResultCorrection | None
    version_chain: tuple[ResultCorrection, ...]
    impacted_refs: tuple[DownstreamRef, ...]
    synced_refs: tuple[DownstreamRef, ...]

    @property
    def impacted_targets_by_kind(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for ref in self.impacted_refs:
            grouped.setdefault(ref.kind, []).append(ref.target_id)
        return grouped

    def to_record(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "latest_version": self.latest_version,
            "latest_correction": (
                self.latest_correction.to_record()
                if self.latest_correction is not None
                else None
            ),
            "version_chain": [c.to_record() for c in self.version_chain],
            "impacted_refs": [r.to_record() for r in self.impacted_refs],
            "synced_refs": [r.to_record() for r in self.synced_refs],
            "impacted_targets_by_kind": self.impacted_targets_by_kind,
        }


class CorrectionStore(Protocol):
    """结果更正与下游引用持久化存储协议。"""

    async def save_correction(self, correction: ResultCorrection) -> None: ...

    async def list_corrections(self, run_id: str) -> list[ResultCorrection]: ...

    async def save_downstream_ref(self, ref: DownstreamRef) -> None: ...

    async def list_downstream_refs(self, run_id: str) -> list[DownstreamRef]: ...


class InMemoryCorrectionStore:
    """线程安全的内存更正与下游引用存储。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._corrections: dict[str, dict[str, Any]] = {}
        self._refs: dict[str, dict[str, Any]] = {}

    async def save_correction(self, correction: ResultCorrection) -> None:
        raw = correction.to_record()
        with self._lock:
            self._corrections[correction.correction_id] = raw

    async def list_corrections(self, run_id: str) -> list[ResultCorrection]:
        with self._lock:
            raws = [
                copy.deepcopy(v)
                for v in self._corrections.values()
                if v.get("run_id") == run_id
            ]
        items = [ResultCorrection.from_record(r) for r in raws]
        items.sort(key=lambda c: (c.version_number, c.created_at))
        return items

    async def save_downstream_ref(self, ref: DownstreamRef) -> None:
        raw = ref.to_record()
        with self._lock:
            self._refs[ref.ref_id] = raw

    async def list_downstream_refs(self, run_id: str) -> list[DownstreamRef]:
        with self._lock:
            raws = [
                copy.deepcopy(v)
                for v in self._refs.values()
                if v.get("referenced_run_id") == run_id
            ]
        items = [DownstreamRef.from_record(r) for r in raws]
        items.sort(key=lambda r: r.created_at)
        return items


class JsonFileCorrectionStore:
    """本地原子 JSON 更正与下游引用存储（支持跨重启查询版本链与受影响下游）。"""

    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self._corr_dir = self.base_dir / "corrections"
        self._ref_dir = self.base_dir / "downstream_refs"
        self._lock = asyncio.Lock()

    def _write_json(
        self,
        directory: Path,
        record_id: str,
        payload: dict[str, Any],
    ) -> None:
        safe_id = validate_record_id(
            record_id,
            "record_id",
        )
        text = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=str,
        )
        _atomic_write_text(
            directory / f"{safe_id}.json",
            text,
        )

    def _load_corrections_sync(self, run_id: str) -> list[ResultCorrection]:
        if not self._corr_dir.exists():
            return []
        items: list[ResultCorrection] = []
        for path in self._corr_dir.glob("*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CorrectionError(f"读取更正文件失败({path.name}): {exc}") from exc
            corr = ResultCorrection.from_record(raw)
            if corr.run_id == run_id:
                items.append(corr)
        items.sort(key=lambda c: (c.version_number, c.created_at))
        return items

    def _load_refs_sync(self, run_id: str) -> list[DownstreamRef]:
        if not self._ref_dir.exists():
            return []
        items: list[DownstreamRef] = []
        for path in self._ref_dir.glob("*.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CorrectionError(f"读取下游引用文件失败({path.name}): {exc}") from exc
            ref = DownstreamRef.from_record(raw)
            if ref.referenced_run_id == run_id:
                items.append(ref)
        items.sort(key=lambda r: r.created_at)
        return items

    async def save_correction(self, correction: ResultCorrection) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._write_json,
                self._corr_dir,
                correction.correction_id,
                correction.to_record(),
            )

    async def list_corrections(self, run_id: str) -> list[ResultCorrection]:
        async with self._lock:
            return await asyncio.to_thread(
                self._load_corrections_sync,
                run_id,
            )

    async def save_downstream_ref(self, ref: DownstreamRef) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._write_json,
                self._ref_dir,
                ref.ref_id,
                ref.to_record(),
            )

    async def list_downstream_refs(self, run_id: str) -> list[DownstreamRef]:
        async with self._lock:
            return await asyncio.to_thread(
                self._load_refs_sync,
                run_id,
            )


class CorrectionManager:
    """管理 append-only 结果更正版本链，并精准定位消费了旧版本结论的下游引用。"""

    def __init__(self, store: CorrectionStore | None = None) -> None:
        self.store: CorrectionStore = store or InMemoryCorrectionStore()

    async def record_correction(
        self,
        *,
        run_id: str,
        previous_outcome: TaskOutcome | str,
        corrected_outcome: TaskOutcome | str,
        reason: str,
        actor_id: str,
        reply_id: str | None = None,
        previous_text: str = "",
        corrected_text: str = "",
        previous_evaluation_id: str | None = None,
        corrected_evaluation_id: str | None = None,
        evidence_refs: Iterable[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ResultCorrection:
        """追加新版本更正记录：自动递增 version_number 并链接上一版本形成不可变链。"""
        chain = await self.get_version_chain(
            run_id,
            reply_id=reply_id,
        )
        prev = chain[-1] if chain else None
        next_version = (prev.version_number + 1) if prev is not None else 1
        prev_out_str = (
            previous_outcome.value
            if isinstance(previous_outcome, TaskOutcome)
            else str(previous_outcome)
        )
        corr_out_str = (
            corrected_outcome.value
            if isinstance(corrected_outcome, TaskOutcome)
            else str(corrected_outcome)
        )
        if prev is not None and prev.corrected_outcome != prev_out_str:
            raise CorrectionError(
                f"更正链不连续：上一版本 v{prev.version_number} 结论为 "
                f"{prev.corrected_outcome!r}，与当前声称的 previous_outcome={prev_out_str!r} 不一致"
            )
        corr = ResultCorrection(
            run_id=run_id,
            reply_id=reply_id,
            version_number=next_version,
            supersedes_correction_id=prev.correction_id if prev is not None else None,
            previous_outcome=prev_out_str,
            corrected_outcome=corr_out_str,
            previous_text=previous_text or (prev.corrected_text if prev is not None else ""),
            corrected_text=corrected_text,
            previous_evaluation_id=previous_evaluation_id or (
                prev.corrected_evaluation_id if prev is not None else None
            ),
            corrected_evaluation_id=corrected_evaluation_id,
            reason=reason,
            actor_id=actor_id,
            evidence_refs=tuple(evidence_refs),
            metadata=metadata or {},
        )
        await self.store.save_correction(corr)
        return corr

    async def get_version_chain(
        self,
        run_id: str,
        *,
        reply_id: str | None = None,
    ) -> list[ResultCorrection]:
        all_corrs = await self.store.list_corrections(run_id)
        if reply_id is not None:
            return [c for c in all_corrs if c.reply_id in (None, reply_id)]
        return all_corrs

    async def register_downstream_ref(self, ref: DownstreamRef) -> DownstreamRef:
        await self.store.save_downstream_ref(ref)
        return ref

    async def locate_impacted_downstream(
        self,
        run_id: str,
        *,
        reply_id: str | None = None,
        evaluation_id: str | None = None,
    ) -> CorrectionImpactReport:
        """定位所有消费了过时版本结论（或旧 evaluation_id）的下游引用，排除已同步到最新版本的下游。"""
        chain = await self.get_version_chain(
            run_id,
            reply_id=reply_id,
        )
        latest = chain[-1] if chain else None
        latest_version = latest.version_number if latest is not None else 0

        superseded_eval_ids: set[str] = set()
        for idx, corr in enumerate(chain):
            if corr.previous_evaluation_id:
                superseded_eval_ids.add(corr.previous_evaluation_id)
            if idx < len(chain) - 1 and corr.corrected_evaluation_id:
                superseded_eval_ids.add(corr.corrected_evaluation_id)
        if evaluation_id is not None and (
            latest is None or latest.corrected_evaluation_id != evaluation_id
        ):
            superseded_eval_ids.add(evaluation_id)

        refs = await self.store.list_downstream_refs(run_id)
        impacted: list[DownstreamRef] = []
        synced: list[DownstreamRef] = []
        for ref in refs:
            if reply_id is not None and ref.referenced_reply_id not in (None, reply_id):
                continue
            is_stale_eval = (
                ref.referenced_evaluation_id is not None
                and ref.referenced_evaluation_id in superseded_eval_ids
            )
            is_stale_ver = latest_version > 0 and ref.referenced_version < latest_version
            if is_stale_ver or is_stale_eval:
                impacted.append(ref)
            else:
                synced.append(ref)

        return CorrectionImpactReport(
            run_id=run_id,
            latest_version=latest_version,
            latest_correction=latest,
            version_chain=tuple(chain),
            impacted_refs=tuple(impacted),
            synced_refs=tuple(synced),
        )