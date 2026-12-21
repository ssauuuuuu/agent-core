"""逐回复评测记录：回复标识、分项维度评分、证据依据、评测器版本、不可判定状态与原子存储。"""
from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

EVALUATION_RECORD_VERSION = 1
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")


class EvaluationRecordError(RuntimeError):
    """评测记录存储与校验异常基类。"""


class EvaluationRecordNotFoundError(KeyError):
    """按 evaluation_id 查无评测记录时抛出。"""


class EvaluationRecordCorruptedError(EvaluationRecordError):
    """持久化评测记录 JSON 损坏、版本不兼容或主键不一致时抛出。"""


class EvaluatorKind(str, Enum):
    """评测器类型：区分规则、模型、混合与人工校准。"""

    RULE = "rule"
    MODEL = "model"
    HYBRID = "hybrid"
    HUMAN = "human"


class DimensionStatus(str, Enum):
    """单个评分维度的判定结论。"""

    PASSED = "PASSED"
    FAILED = "FAILED"
    UNDECIDABLE = "UNDECIDABLE"
    SKIPPED = "SKIPPED"


class EvaluationStatus(str, Enum):
    """整条回复评测记录的汇总结论。"""

    PASSED = "PASSED"
    FAILED = "FAILED"
    UNDECIDABLE = "UNDECIDABLE"
    ERROR = "ERROR"


def new_reply_id() -> str:
    """生成带前缀的稳定回复标识。"""
    return f"rep_{uuid.uuid4().hex[:16]}"


def new_evaluation_id() -> str:
    """生成带前缀的稳定评测记录标识。"""
    return f"eval_{uuid.uuid4().hex[:16]}"


def validate_record_id(
    value: Any,
    field_name: str = "id",
) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.match(value.strip()):
        raise ValueError(
            f"{field_name} 只能包含字母、数字、下划线和短横线，长度 1~128，当前值: {value!r}"
        )
    return value.strip()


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
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是数字，当前值: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} 不能为 NaN 或 Infinity")
    if strictly_positive and num <= 0:
        raise ValueError(f"{field_name} 必须大于 0，当前值: {num}")
    if min_value is not None and num < min_value:
        raise ValueError(f"{field_name} 不能小于 {min_value}，当前值: {num}")
    if max_value is not None and num > max_value:
        raise ValueError(f"{field_name} 不能大于 {max_value}，当前值: {num}")
    return num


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
        raise ValueError(f"{field_name} 包含无法严格 JSON 编码的值: {exc}") from exc
    return json.loads(encoded)


@dataclass(frozen=True)
class EvaluatorRef:
    """评测器版本引用：用于追溯规则变更、模型替换与人工标注来源。"""

    evaluator_id: str
    version: str
    kind: EvaluatorKind = EvaluatorKind.RULE
    model: str | None = None
    config_hash: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evaluator_id",
            _clean_required_str(
                self.evaluator_id,
                "evaluator_id",
            ),
        )
        object.__setattr__(
            self,
            "version",
            _clean_required_str(
                self.version,
                "evaluator.version",
            ),
        )
        if not isinstance(self.kind, EvaluatorKind):
            object.__setattr__(
                self,
                "kind",
                EvaluatorKind(self.kind),
            )
        object.__setattr__(
            self,
            "model",
            _clean_optional_str(
                self.model,
                "evaluator.model",
            ),
        )
        object.__setattr__(
            self,
            "config_hash",
            _clean_optional_str(
                self.config_hash,
                "evaluator.config_hash",
            ),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "evaluator_id": self.evaluator_id,
            "version": self.version,
            "kind": self.kind.value,
            "model": self.model,
            "config_hash": self.config_hash,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> EvaluatorRef:
        if not isinstance(raw, dict):
            raise ValueError("EvaluatorRef 记录必须是字典对象")
        return cls(
            evaluator_id=raw.get("evaluator_id", ""),
            version=raw.get("version", ""),
            kind=raw.get("kind", EvaluatorKind.RULE.value),
            model=raw.get("model"),
            config_hash=raw.get("config_hash"),
        )


@dataclass(frozen=True)
class EvidenceItem:
    """单条评测证据依据：关联来源、工具结果、回执、文本片段、规则检查或人工说明。"""

    kind: str  # source | tool_result | receipt | text_span | rule_check | model_rationale | human_note
    summary: str
    ref_id: str = ""
    excerpt: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "kind",
            _clean_required_str(
                self.kind,
                "evidence.kind",
            ),
        )
        object.__setattr__(
            self,
            "summary",
            _clean_required_str(
                self.summary,
                "evidence.summary",
            ),
        )
        object.__setattr__(
            self,
            "ref_id",
            (self.ref_id or "").strip(),
        )
        object.__setattr__(
            self,
            "excerpt",
            (self.excerpt or "").strip(),
        )
        object.__setattr__(
            self,
            "metadata",
            _clean_json_dict(
                self.metadata,
                "evidence.metadata",
            ),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "ref_id": self.ref_id,
            "summary": self.summary,
            "excerpt": self.excerpt,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> EvidenceItem:
        if not isinstance(raw, dict):
            raise ValueError("EvidenceItem 记录必须是字典对象")
        return cls(
            kind=raw.get("kind", ""),
            ref_id=raw.get("ref_id", ""),
            summary=raw.get("summary", ""),
            excerpt=raw.get("excerpt", ""),
            metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
        )


@dataclass(frozen=True)
class DimensionScore:
    """单个评分维度的分项结果（强制失败必带原因与证据，不可判定禁带伪造分数）。"""

    dimension: str
    status: DimensionStatus
    score: float | None = None
    max_score: float = 1.0
    threshold: float | None = None
    reason: str = ""
    evidence: tuple[EvidenceItem, ...] = ()
    evaluator: EvaluatorRef | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dimension",
            _clean_required_str(
                self.dimension,
                "dimension",
            ),
        )
        if not isinstance(self.status, DimensionStatus):
            object.__setattr__(
                self,
                "status",
                DimensionStatus(self.status),
            )
        max_sc = _clean_finite_float(
            self.max_score,
            "max_score",
            strictly_positive=True,
        )
        object.__setattr__(self, "max_score", max_sc)

        if self.threshold is not None:
            th = _clean_finite_float(
                self.threshold,
                "threshold",
                min_value=0.0,
                max_value=max_sc,
            )
            object.__setattr__(self, "threshold", th)

        if self.status in (DimensionStatus.UNDECIDABLE, DimensionStatus.SKIPPED):
            if self.score is not None:
                raise ValueError(
                    f"维度 '{self.dimension}' 状态为 {self.status.value} 时，score 必须为 None"
                )
        elif self.score is not None:
            sc = _clean_finite_float(
                self.score,
                "score",
                min_value=0.0,
                max_value=max_sc,
            )
            object.__setattr__(self, "score", sc)

        cleaned_reason = (self.reason or "").strip()
        object.__setattr__(self, "reason", cleaned_reason)

        ev_list: list[EvidenceItem] = []
        for item in self.evidence:
            if isinstance(item, EvidenceItem):
                ev_list.append(item)
            elif isinstance(item, dict):
                ev_list.append(EvidenceItem.from_record(item))
            else:
                raise ValueError(f"evidence 包含无效元素: {item!r}")
        ev_tuple = tuple(ev_list)
        object.__setattr__(self, "evidence", ev_tuple)

        if self.evaluator is not None and not isinstance(self.evaluator, EvaluatorRef):
            object.__setattr__(
                self,
                "evaluator",
                EvaluatorRef.from_record(self.evaluator),
            )

        if self.status is DimensionStatus.FAILED:
            if not cleaned_reason:
                raise ValueError(f"失败维度 '{self.dimension}' 必须提供非空 reason 说明失败原因")
            if not ev_tuple:
                raise ValueError(
                    f"失败维度 '{self.dimension}' 必须至少附带 1 条 EvidenceItem 具体依据"
                )
        elif self.status is DimensionStatus.UNDECIDABLE and not cleaned_reason:
            raise ValueError(f"无法判定维度 '{self.dimension}' 必须提供非空 reason 说明原因")

    @property
    def normalized_score(self) -> float | None:
        if self.score is None:
            return None
        return self.score / self.max_score

    def to_record(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "status": self.status.value,
            "score": self.score,
            "max_score": self.max_score,
            "threshold": self.threshold,
            "reason": self.reason,
            "evidence": [e.to_record() for e in self.evidence],
            "evaluator": self.evaluator.to_record() if self.evaluator is not None else None,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> DimensionScore:
        if not isinstance(raw, dict):
            raise ValueError("DimensionScore 记录必须是字典对象")
        ev_raw = raw.get("evaluator")
        return cls(
            dimension=raw.get("dimension", ""),
            status=raw.get("status", ""),
            score=raw.get("score"),
            max_score=raw.get("max_score", 1.0),
            threshold=raw.get("threshold"),
            reason=raw.get("reason", ""),
            evidence=tuple(
                EvidenceItem.from_record(e) for e in (raw.get("evidence") or ())
            ),
            evaluator=EvaluatorRef.from_record(ev_raw) if ev_raw is not None else None,
        )


@dataclass(frozen=True)
class ReplyEvaluationRecord:
    """单条回复的持久化评测记录：独立于运行阶段与任务结果，支持多版本与更正链。"""

    reply_id: str
    run_id: str
    session_id: str
    status: EvaluationStatus
    evaluator: EvaluatorRef
    dimensions: tuple[DimensionScore, ...] = ()
    overall_score: float | None = None
    undecidable_reason: str = ""
    summary: str = ""
    evaluation_id: str = field(default_factory=new_evaluation_id)
    trace_id: str | None = None
    agent_id: str | None = None
    agent_version: str | None = None
    config_hash: str | None = None
    supersedes_evaluation_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    schema_version: int = EVALUATION_RECORD_VERSION

    def __post_init__(self) -> None:
        eval_id = validate_record_id(
            self.evaluation_id,
            "evaluation_id",
        )
        object.__setattr__(self, "evaluation_id", eval_id)
        object.__setattr__(
            self,
            "reply_id",
            validate_record_id(
                self.reply_id,
                "reply_id",
            ),
        )
        object.__setattr__(
            self,
            "run_id",
            _clean_required_str(
                self.run_id,
                "run_id",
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
        if not isinstance(self.status, EvaluationStatus):
            object.__setattr__(
                self,
                "status",
                EvaluationStatus(self.status),
            )
        if not isinstance(self.evaluator, EvaluatorRef):
            object.__setattr__(
                self,
                "evaluator",
                EvaluatorRef.from_record(self.evaluator),
            )

        dims: list[DimensionScore] = []
        seen_dims: set[str] = set()
        for item in self.dimensions:
            d = item if isinstance(item, DimensionScore) else DimensionScore.from_record(item)
            if d.dimension in seen_dims:
                raise ValueError(f"评测记录存在重复维度名: {d.dimension!r}")
            seen_dims.add(d.dimension)
            dims.append(d)
        dims_tuple = tuple(dims)
        object.__setattr__(self, "dimensions", dims_tuple)

        if self.overall_score is not None:
            osc = _clean_finite_float(
                self.overall_score,
                "overall_score",
                min_value=0.0,
                max_value=1.0,
            )
            object.__setattr__(self, "overall_score", osc)

        undec_reason = (self.undecidable_reason or "").strip()
        object.__setattr__(self, "undecidable_reason", undec_reason)
        object.__setattr__(self, "summary", (self.summary or "").strip())

        for opt_field in ("trace_id", "agent_id", "agent_version", "config_hash"):
            object.__setattr__(
                self,
                opt_field,
                _clean_optional_str(
                    getattr(self, opt_field),
                    opt_field,
                ),
            )

        if self.supersedes_evaluation_id is not None:
            sup_id = validate_record_id(
                self.supersedes_evaluation_id,
                "supersedes_evaluation_id",
            )
            if sup_id == eval_id:
                raise ValueError("supersedes_evaluation_id 不能指向当前记录自身")
            object.__setattr__(self, "supersedes_evaluation_id", sup_id)

        object.__setattr__(
            self,
            "metadata",
            _clean_json_dict(
                self.metadata,
                "metadata",
            ),
        )
        object.__setattr__(
            self,
            "created_at",
            _clean_finite_float(
                self.created_at,
                "created_at",
            ),
        )
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version < 1
        ):
            raise ValueError(f"无效的 schema_version: {self.schema_version!r}")

        # 交叉一致性校验：顶层状态与分项维度不可自相矛盾
        active_dims = [d for d in dims_tuple if d.status is not DimensionStatus.SKIPPED]
        failed_dims = [d for d in dims_tuple if d.status is DimensionStatus.FAILED]
        undec_dims = [d for d in dims_tuple if d.status is DimensionStatus.UNDECIDABLE]

        if self.status is EvaluationStatus.PASSED:
            if not active_dims:
                raise ValueError("PASSED 评测记录至少需要 1 个非 SKIPPED 维度")
            if failed_dims or undec_dims:
                raise ValueError("存在 FAILED 或 UNDECIDABLE 维度时，整体状态不能为 PASSED")
        elif self.status is EvaluationStatus.FAILED:
            if not failed_dims:
                raise ValueError("FAILED 评测记录必须包含至少 1 个 FAILED 维度以提供具体依据")
        elif self.status is EvaluationStatus.UNDECIDABLE:
            if self.overall_score is not None:
                raise ValueError("UNDECIDABLE 评测记录的 overall_score 必须为 None")
            if not undec_reason and not undec_dims:
                raise ValueError("UNDECIDABLE 评测记录必须提供 undecidable_reason 或 UNDECIDABLE 维度")
        elif self.status is EvaluationStatus.ERROR:
            if self.overall_score is not None:
                raise ValueError("ERROR 评测记录的 overall_score 必须为 None")
            if not undec_reason:
                raise ValueError("ERROR 评测记录必须通过 undecidable_reason 说明异常或超时原因")

    @classmethod
    def from_dimensions(
        cls,
        *,
        reply_id: str,
        run_id: str,
        session_id: str,
        evaluator: EvaluatorRef,
        dimensions: Iterable[DimensionScore],
        undecidable_reason: str = "",
        summary: str = "",
        evaluation_id: str | None = None,
        trace_id: str | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        config_hash: str | None = None,
        supersedes_evaluation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReplyEvaluationRecord:
        """根据分项维度自动聚合整体状态、归一化总分与摘要。"""
        dims = tuple(dimensions)
        active = [d for d in dims if d.status is not DimensionStatus.SKIPPED]
        failed = [d for d in active if d.status is DimensionStatus.FAILED]
        undec = [d for d in active if d.status is DimensionStatus.UNDECIDABLE]

        if failed:
            status = EvaluationStatus.FAILED
            resolved_undec = undecidable_reason
            if not undec and all(d.normalized_score is not None for d in active):
                overall: float | None = round(
                    sum(float(d.normalized_score) for d in active) / len(active),
                    4,
                )
            else:
                overall = None
            auto_summary = "单项未通过：" + "；".join(
                f"{d.dimension}({d.reason})" for d in failed
            )
        elif undec or not active:
            status = EvaluationStatus.UNDECIDABLE
            overall = None
            resolved_undec = undecidable_reason.strip() or (
                "；".join(f"{d.dimension}: {d.reason}" for d in undec)
                if undec
                else "无有效可判定评分维度"
            )
            auto_summary = f"无法判定：{resolved_undec}"
        else:
            status = EvaluationStatus.PASSED
            resolved_undec = ""
            scored = [d.normalized_score for d in active if d.normalized_score is not None]
            overall = round(sum(scored) / len(scored), 4) if scored else None
            auto_summary = f"全部 {len(active)} 个有效维度通过"

        return cls(
            evaluation_id=evaluation_id or new_evaluation_id(),
            reply_id=reply_id,
            run_id=run_id,
            session_id=session_id,
            status=status,
            evaluator=evaluator,
            dimensions=dims,
            overall_score=overall,
            undecidable_reason=resolved_undec,
            summary=summary or auto_summary,
            trace_id=trace_id,
            agent_id=agent_id,
            agent_version=agent_version,
            config_hash=config_hash,
            supersedes_evaluation_id=supersedes_evaluation_id,
            metadata=metadata or {},
        )

    @classmethod
    def for_error(
        cls,
        *,
        reply_id: str,
        run_id: str,
        session_id: str,
        evaluator: EvaluatorRef,
        error_message: str,
        evaluation_id: str | None = None,
        trace_id: str | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        config_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ReplyEvaluationRecord:
        """构造评测器异常/超时独立记录（与回复内容本身失败清晰隔离）。"""
        reason = _clean_required_str(
            error_message,
            "error_message",
        )
        return cls(
            evaluation_id=evaluation_id or new_evaluation_id(),
            reply_id=reply_id,
            run_id=run_id,
            session_id=session_id,
            status=EvaluationStatus.ERROR,
            evaluator=evaluator,
            dimensions=(),
            overall_score=None,
            undecidable_reason=reason,
            summary=f"评测器异常：{reason}",
            trace_id=trace_id,
            agent_id=agent_id,
            agent_version=agent_version,
            config_hash=config_hash,
            metadata=metadata or {},
        )

    @property
    def failed_dimensions(self) -> tuple[DimensionScore, ...]:
        return tuple(d for d in self.dimensions if d.status is DimensionStatus.FAILED)

    @property
    def undecidable_dimensions(self) -> tuple[DimensionScore, ...]:
        return tuple(
            d for d in self.dimensions if d.status is DimensionStatus.UNDECIDABLE
        )

    @property
    def all_evidence(self) -> tuple[EvidenceItem, ...]:
        items: list[EvidenceItem] = []
        for dim in self.dimensions:
            items.extend(dim.evidence)
        return tuple(items)

    def to_record(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "evaluation_id": self.evaluation_id,
            "reply_id": self.reply_id,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "status": self.status.value,
            "evaluator": self.evaluator.to_record(),
            "dimensions": [d.to_record() for d in self.dimensions],
            "overall_score": self.overall_score,
            "undecidable_reason": self.undecidable_reason,
            "summary": self.summary,
            "trace_id": self.trace_id,
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "config_hash": self.config_hash,
            "supersedes_evaluation_id": self.supersedes_evaluation_id,
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> ReplyEvaluationRecord:
        if not isinstance(raw, dict):
            raise EvaluationRecordCorruptedError("评测记录 JSON 必须是字典对象")
        version = raw.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise EvaluationRecordCorruptedError(f"评测记录缺少有效 schema_version: {version!r}")
        if version > EVALUATION_RECORD_VERSION:
            raise EvaluationRecordCorruptedError(
                f"评测记录版本 {version} 高于当前支持版本 {EVALUATION_RECORD_VERSION}"
            )
        try:
            return cls(
                schema_version=version,
                evaluation_id=raw.get("evaluation_id", ""),
                reply_id=raw.get("reply_id", ""),
                run_id=raw.get("run_id", ""),
                session_id=raw.get("session_id", ""),
                status=raw.get("status", ""),
                evaluator=EvaluatorRef.from_record(raw.get("evaluator") or {}),
                dimensions=tuple(
                    DimensionScore.from_record(d) for d in (raw.get("dimensions") or ())
                ),
                overall_score=raw.get("overall_score"),
                undecidable_reason=raw.get("undecidable_reason", ""),
                summary=raw.get("summary", ""),
                trace_id=raw.get("trace_id"),
                agent_id=raw.get("agent_id"),
                agent_version=raw.get("agent_version"),
                config_hash=raw.get("config_hash"),
                supersedes_evaluation_id=raw.get("supersedes_evaluation_id"),
                metadata=raw.get("metadata") if raw.get("metadata") is not None else {},
                created_at=raw.get("created_at", 0.0),
            )
        except EvaluationRecordCorruptedError:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            raise EvaluationRecordCorruptedError(f"评测记录字段损坏: {exc}") from exc


class EvaluationRecordStore(Protocol):
    """逐回复评测记录存储协议（支持内存与本地 JSON 文件原子持久）。"""

    async def save(self, record: ReplyEvaluationRecord) -> None:
        """写入或更新一条评测记录。"""

    async def load(self, evaluation_id: str) -> ReplyEvaluationRecord | None:
        """按 evaluation_id 读取记录；不存在返回 None。"""

    async def get(self, evaluation_id: str) -> ReplyEvaluationRecord:
        """按 evaluation_id 读取记录；不存在抛 EvaluationRecordNotFoundError。"""

    async def list_by_reply(self, reply_id: str) -> list[ReplyEvaluationRecord]:
        """列出指定 reply_id 关联的全部评测记录（按 created_at 升序）。"""

    async def list_by_run(self, run_id: str) -> list[ReplyEvaluationRecord]:
        """列出指定 run_id 关联的全部评测记录（按 created_at 升序）。"""

    async def latest_for_reply(
        self,
        reply_id: str,
        *,
        evaluator_id: str | None = None,
    ) -> ReplyEvaluationRecord | None:
        """查询指定回复最近一条评测记录（可按 evaluator_id 过滤）。"""


class InMemoryEvaluationStore:
    """线程安全的内存评测记录存储（深拷贝隔离）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}

    async def save(self, record: ReplyEvaluationRecord) -> None:
        raw = record.to_record()
        with self._lock:
            self._records[record.evaluation_id] = raw

    async def load(self, evaluation_id: str) -> ReplyEvaluationRecord | None:
        valid_id = validate_record_id(
            evaluation_id,
            "evaluation_id",
        )
        with self._lock:
            raw = self._records.get(valid_id)
            if raw is None:
                return None
            return ReplyEvaluationRecord.from_record(copy.deepcopy(raw))

    async def get(self, evaluation_id: str) -> ReplyEvaluationRecord:
        rec = await self.load(evaluation_id)
        if rec is None:
            raise EvaluationRecordNotFoundError(f"评测记录不存在: {evaluation_id}")
        return rec

    async def list_by_reply(self, reply_id: str) -> list[ReplyEvaluationRecord]:
        valid_reply = validate_record_id(
            reply_id,
            "reply_id",
        )
        with self._lock:
            matched = [
                ReplyEvaluationRecord.from_record(copy.deepcopy(raw))
                for raw in self._records.values()
                if raw.get("reply_id") == valid_reply
            ]
        matched.sort(key=lambda r: (r.created_at, r.evaluation_id))
        return matched

    async def list_by_run(self, run_id: str) -> list[ReplyEvaluationRecord]:
        target = _clean_required_str(
            run_id,
            "run_id",
        )
        with self._lock:
            matched = [
                ReplyEvaluationRecord.from_record(copy.deepcopy(raw))
                for raw in self._records.values()
                if raw.get("run_id") == target
            ]
        matched.sort(key=lambda r: (r.created_at, r.evaluation_id))
        return matched

    async def latest_for_reply(
        self,
        reply_id: str,
        *,
        evaluator_id: str | None = None,
    ) -> ReplyEvaluationRecord | None:
        items = await self.list_by_reply(reply_id)
        if evaluator_id is not None:
            target_eval = evaluator_id.strip()
            items = [r for r in items if r.evaluator.evaluator_id == target_eval]
        return items[-1] if items else None


class JsonFileEvaluationStore:
    """本地 JSON 文件原子评测存储（mkstemp + os.replace，防损坏与路径穿越）。"""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._lock = threading.Lock()

    def _path(self, evaluation_id: str) -> Path:
        valid_id = validate_record_id(
            evaluation_id,
            "evaluation_id",
        )
        return self.directory / f"{valid_id}.json"

    def _save_sync(self, record: ReplyEvaluationRecord) -> None:
        target = self._path(record.evaluation_id)
        payload = json.dumps(
            record.to_record(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        with self._lock:
            self.directory.mkdir(
                parents=True,
                exist_ok=True,
            )
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.directory),
                prefix=f".{record.evaluation_id}.",
                suffix=".tmp",
            )
            tmp_path = Path(tmp_name)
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
                    tmp_path,
                    target,
                )
            except BaseException:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

    def _load_file_sync(
        self,
        path: Path,
        expected_id: str | None = None,
    ) -> ReplyEvaluationRecord:
        try:
            raw_text = path.read_text(encoding="utf-8")
            raw = json.loads(raw_text)
        except (OSError, json.JSONDecodeError) as exc:
            raise EvaluationRecordCorruptedError(
                f"无法读取评测记录文件 {path.name}: {exc}"
            ) from exc
        record = ReplyEvaluationRecord.from_record(raw)
        if expected_id is not None and record.evaluation_id != expected_id:
            raise EvaluationRecordCorruptedError(
                f"评测记录文件 {path.name} 主键不一致: 文件期望 {expected_id}，内容为 {record.evaluation_id}"
            )
        return record

    def _load_sync(self, evaluation_id: str) -> ReplyEvaluationRecord | None:
        target = self._path(evaluation_id)
        with self._lock:
            if not target.exists():
                return None
            return self._load_file_sync(
                target,
                expected_id=evaluation_id.strip(),
            )

    def _list_all_sync(self) -> list[ReplyEvaluationRecord]:
        with self._lock:
            if not self.directory.exists():
                return []
            records: list[ReplyEvaluationRecord] = []
            for path in sorted(self.directory.glob("*.json")):
                records.append(self._load_file_sync(path))
            return records

    async def save(self, record: ReplyEvaluationRecord) -> None:
        await asyncio.to_thread(
            self._save_sync,
            record,
        )

    async def load(self, evaluation_id: str) -> ReplyEvaluationRecord | None:
        return await asyncio.to_thread(
            self._load_sync,
            evaluation_id,
        )

    async def get(self, evaluation_id: str) -> ReplyEvaluationRecord:
        rec = await self.load(evaluation_id)
        if rec is None:
            raise EvaluationRecordNotFoundError(f"评测记录不存在: {evaluation_id}")
        return rec

    async def list_by_reply(self, reply_id: str) -> list[ReplyEvaluationRecord]:
        valid_reply = validate_record_id(
            reply_id,
            "reply_id",
        )
        all_recs = await asyncio.to_thread(self._list_all_sync)
        matched = [r for r in all_recs if r.reply_id == valid_reply]
        matched.sort(key=lambda r: (r.created_at, r.evaluation_id))
        return matched

    async def list_by_run(self, run_id: str) -> list[ReplyEvaluationRecord]:
        target = _clean_required_str(
            run_id,
            "run_id",
        )
        all_recs = await asyncio.to_thread(self._list_all_sync)
        matched = [r for r in all_recs if r.run_id == target]
        matched.sort(key=lambda r: (r.created_at, r.evaluation_id))
        return matched

    async def latest_for_reply(
        self,
        reply_id: str,
        *,
        evaluator_id: str | None = None,
    ) -> ReplyEvaluationRecord | None:
        items = await self.list_by_reply(reply_id)
        if evaluator_id is not None:
            target_eval = evaluator_id.strip()
            items = [r for r in items if r.evaluator.evaluator_id == target_eval]
        return items[-1] if items else None


__all__ = [
    "EVALUATION_RECORD_VERSION",
    "DimensionScore",
    "DimensionStatus",
    "EvaluationRecordCorruptedError",
    "EvaluationRecordError",
    "EvaluationRecordNotFoundError",
    "EvaluationRecordStore",
    "EvaluationStatus",
    "EvaluatorKind",
    "EvaluatorRef",
    "EvidenceItem",
    "InMemoryEvaluationStore",
    "JsonFileEvaluationStore",
    "ReplyEvaluationRecord",
    "new_evaluation_id",
    "new_reply_id",
    "validate_record_id",
]