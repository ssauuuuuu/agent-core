"""规则与模型评测器：可核验事实优先规则评测、可替换模型裁判、混合流水线与人工标注校准。"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import math
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from agent.data_policy import (
    DataEgressPolicy,
    DataPolicyViolationError,
    DataPurpose,
)
from agent.evaluation_record import (
    DimensionScore,
    DimensionStatus,
    EvaluationRecordStore,
    EvaluationStatus,
    EvaluatorKind,
    EvaluatorRef,
    EvidenceItem,
    ReplyEvaluationRecord,
    validate_record_id,
)
from agent.llm.provider import LLMClient, PolicyEnforcingLLM
from agent.result import ArtifactRef, TaskError
from agent.run_state import RunPhase
from agent.success_criteria import (
    CheckCategory,
    CheckStatus,
    CriterionCheck,
    TaskSuccessCriteria,
    VerdictContext,
    evaluate_task_success,
)
from agent.tools.contracts import ToolResult
from agent.tools.receipts import ActionReceipt

DEFAULT_JUDGE_SYSTEM_PROMPT = (
    "你是一名严谨的 AI 回复质量裁判，只能依据提供的对话上下文、工具证据和评分标准打分。"
    "不要编造未出现的事实；证据不足时必须将对应维度标为 UNDECIDABLE 并将 score 设为 null。"
    "你必须只输出严格 JSON 对象，不要包含额外解释文本。"
)

_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _to_canonical_json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, Enum):
        return _to_canonical_json(value.value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"配置指纹不允许包含 NaN/Infinity: {value!r}")
        return value
    if isinstance(value, dict):
        return {
            str(k): _to_canonical_json(v)
            for k, v in sorted(
                value.items(),
                key=lambda kv: str(kv[0]),
            )
        }
    if isinstance(value, (list, tuple)):
        return [_to_canonical_json(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [_to_canonical_json(v) for v in sorted(value, key=str)]
    return str(value)


def compute_evaluator_hash(config_payload: dict[str, Any]) -> str:
    """计算评测器配置的规范化 SHA-256 指纹（格式：evl_<16位十六进制>）。"""
    canonical = json.dumps(
        _to_canonical_json(config_payload),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"evl_{digest}"


@dataclass(frozen=True)
class EvaluationInput:
    """单条待评测回复的完整上下文与执行证据快照。"""

    reply_id: str
    run_id: str
    session_id: str
    user_query: str = ""
    reply_text: str = ""
    run_phase: RunPhase = RunPhase.COMPLETED
    data: dict[str, Any] = field(default_factory=dict)
    tool_results: tuple[ToolResult, ...] = ()
    receipts: tuple[ActionReceipt, ...] = ()
    artifacts: tuple[ArtifactRef, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    execution_error: TaskError | None = None
    reference_answer: str | None = None
    trace_id: str | None = None
    agent_id: str | None = None
    agent_version: str | None = None
    config_hash: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reply_id",
            validate_record_id(
                self.reply_id,
                "reply_id",
            ),
        )
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("EvaluationInput.run_id 不能为空")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("EvaluationInput.session_id 不能为空")
        object.__setattr__(self, "run_id", self.run_id.strip())
        object.__setattr__(self, "session_id", self.session_id.strip())
        if not isinstance(self.run_phase, RunPhase):
            object.__setattr__(self, "run_phase", RunPhase(self.run_phase))
        object.__setattr__(self, "data", copy.deepcopy(dict(self.data)))
        object.__setattr__(self, "tool_results", tuple(self.tool_results))
        object.__setattr__(self, "receipts", tuple(self.receipts))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(
            self,
            "sources",
            tuple(copy.deepcopy(s) for s in self.sources),
        )
        object.__setattr__(self, "metadata", copy.deepcopy(dict(self.metadata)))

    def to_verdict_context(self) -> VerdictContext:
        """转换为 17.1 任务成功条件判定器所需的 VerdictContext。"""
        return VerdictContext(
            run_id=self.run_id,
            run_phase=self.run_phase,
            text=self.reply_text,
            data=self.data,
            tool_results=self.tool_results,
            receipts=self.receipts,
            artifacts=self.artifacts,
            sources=self.sources,
            execution_error=self.execution_error,
        )


class ReplyEvaluator(Protocol):
    """统一逐回复评测器协议（规则、模型裁判与自定义扩展共用）。"""

    @property
    def evaluator_ref(self) -> EvaluatorRef:
        """返回包含版本号与配置指纹的评测器引用。"""

    async def evaluate(self, item: EvaluationInput) -> ReplyEvaluationRecord:
        """对单条回复执行评测，失败或超时必须返回独立 ERROR 记录而非崩坏。"""


RuleFn = Callable[
    [EvaluationInput],
    DimensionScore | Awaitable[DimensionScore],
]


@dataclass(frozen=True)
class RuleSpec:
    """可插拔自定义确定性规则声明（支持同步或异步检查函数）。"""

    dimension: str
    fn: RuleFn
    description: str = ""
    config_fingerprint: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.dimension, str) or not self.dimension.strip():
            raise ValueError("RuleSpec.dimension 必须是非空字符串")
        if not callable(self.fn):
            raise TypeError("RuleSpec.fn 必须是可调用对象")
        object.__setattr__(self, "dimension", self.dimension.strip())
        object.__setattr__(self, "description", (self.description or "").strip())
        object.__setattr__(
            self,
            "config_fingerprint",
            copy.deepcopy(dict(self.config_fingerprint)),
        )


def _checks_to_dimension(
    category: CheckCategory,
    checks: list[CriterionCheck],
    *,
    allow_partial: bool,
    evaluator_ref: EvaluatorRef,
) -> DimensionScore:
    dim_name = f"rule:{category.value}"
    evidences = tuple(
        EvidenceItem(
            kind="rule_check",
            ref_id=chk.check_id,
            summary=chk.message,
            metadata=chk.to_record(),
        )
        for chk in checks
    )
    active = [c for c in checks if c.status is not CheckStatus.SKIPPED]
    if not active:
        return DimensionScore(
            dimension=dim_name,
            status=DimensionStatus.SKIPPED,
            score=None,
            reason="该规则维度无有效检查项",
            evidence=evidences,
            evaluator=evaluator_ref,
        )

    passed_count = sum(1 for c in active if c.status is CheckStatus.PASSED)
    ratio = round(passed_count / len(active), 4)
    required_failed = [
        c for c in active if c.status is CheckStatus.FAILED and c.required
    ]
    optional_failed = [
        c for c in active if c.status is CheckStatus.FAILED and not c.required
    ]
    needs_ver = [
        c for c in active if c.status is CheckStatus.NEEDS_VERIFICATION
    ]

    if required_failed or (optional_failed and not allow_partial):
        bad = required_failed or optional_failed
        bad_ev = tuple(
            EvidenceItem(
                kind="rule_check",
                ref_id=c.check_id,
                summary=c.message,
                metadata=c.to_record(),
            )
            for c in bad
        )
        return DimensionScore(
            dimension=dim_name,
            status=DimensionStatus.FAILED,
            score=ratio,
            max_score=1.0,
            threshold=1.0,
            reason="；".join(c.message for c in bad),
            evidence=bad_ev,
            evaluator=evaluator_ref,
        )

    if needs_ver:
        ver_ev = tuple(
            EvidenceItem(
                kind="rule_check",
                ref_id=c.check_id,
                summary=c.message,
                metadata=c.to_record(),
            )
            for c in needs_ver
        )
        return DimensionScore(
            dimension=dim_name,
            status=DimensionStatus.UNDECIDABLE,
            score=None,
            max_score=1.0,
            reason="；".join(c.message for c in needs_ver),
            evidence=ver_ev,
            evaluator=evaluator_ref,
        )

    if optional_failed:
        note = "必选项全部通过，可选缺项：" + "；".join(c.message for c in optional_failed)
    else:
        note = f"全部 {len(active)} 项规则检查通过"
    return DimensionScore(
        dimension=dim_name,
        status=DimensionStatus.PASSED,
        score=ratio,
        max_score=1.0,
        threshold=1.0 if not allow_partial else None,
        reason=note,
        evidence=evidences,
        evaluator=evaluator_ref,
    )


class RuleBasedEvaluator:
    """可核验事实优先的确定性规则评测器（封装 17.1 成功条件 + 可插拔自定义规则）。"""

    def __init__(
        self,
        *,
        criteria: TaskSuccessCriteria | None = None,
        rules: Iterable[RuleSpec] = (),
        evaluator_id: str = "rule_evaluator",
        version: str = "1.0.0",
        timeout: float | None = None,
    ) -> None:
        if timeout is not None and (isinstance(timeout, bool) or timeout <= 0):
            raise ValueError("timeout 必须是 > 0 的数字或 None")
        rule_list = tuple(rules)
        seen_names: set[str] = set()
        for spec in rule_list:
            if spec.dimension in seen_names:
                raise ValueError(f"自定义规则存在重复维度名: {spec.dimension!r}")
            seen_names.add(spec.dimension)
        if criteria is None and not rule_list:
            raise ValueError("RuleBasedEvaluator 至少需要配置 criteria 或 1 条自定义 RuleSpec")

        self.criteria = criteria
        self.rules = rule_list
        self.timeout = timeout
        config_hash = compute_evaluator_hash(
            {
                "evaluator_id": evaluator_id,
                "version": version,
                "criteria": criteria.to_record() if criteria is not None else None,
                "rules": [
                    {
                        "dimension": r.dimension,
                        "description": r.description,
                        "config": r.config_fingerprint,
                    }
                    for r in rule_list
                ],
            }
        )
        self._ref = EvaluatorRef(
            evaluator_id=evaluator_id,
            version=version,
            kind=EvaluatorKind.RULE,
            config_hash=config_hash,
        )

    @property
    def evaluator_ref(self) -> EvaluatorRef:
        return self._ref

    async def _run_rules(self, item: EvaluationInput) -> tuple[list[DimensionScore], dict[str, Any]]:
        dims: list[DimensionScore] = []
        meta: dict[str, Any] = {}

        if self.criteria is not None:
            verdict = evaluate_task_success(
                self.criteria,
                item.to_verdict_context(),
            )
            meta["verdict_outcome"] = verdict.outcome.value
            meta["false_success_claim_detected"] = verdict.false_success_claim_detected
            grouped: dict[CheckCategory, list[CriterionCheck]] = {}
            for chk in verdict.checks:
                grouped.setdefault(chk.category, []).append(chk)
            for cat in CheckCategory:
                if cat in grouped:
                    dims.append(
                        _checks_to_dimension(
                            cat,
                            grouped[cat],
                            allow_partial=self.criteria.allow_partial,
                            evaluator_ref=self._ref,
                        )
                    )

        for spec in self.rules:
            raw = spec.fn(item)
            dim = await raw if inspect.isawaitable(raw) else raw
            if not isinstance(dim, DimensionScore):
                raise TypeError(
                    f"规则 '{spec.dimension}' 必须返回 DimensionScore，实际为 {type(dim).__name__}"
                )
            if dim.evaluator is None:
                dim = DimensionScore(
                    dimension=dim.dimension,
                    status=dim.status,
                    score=dim.score,
                    max_score=dim.max_score,
                    threshold=dim.threshold,
                    reason=dim.reason,
                    evidence=dim.evidence,
                    evaluator=self._ref,
                )
            dims.append(dim)

        return dims, meta

    async def evaluate(self, item: EvaluationInput) -> ReplyEvaluationRecord:
        try:
            coro = self._run_rules(item)
            dims, meta = (
                await asyncio.wait_for(
                    coro,
                    timeout=self.timeout,
                )
                if self.timeout is not None
                else await coro
            )
            return ReplyEvaluationRecord.from_dimensions(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                dimensions=dims,
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
                metadata=meta,
            )
        except (asyncio.TimeoutError, TimeoutError):
            return ReplyEvaluationRecord.for_error(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                error_message=f"规则评测执行超时({self.timeout}s)",
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
                metadata={"error_type": "TimeoutError"},
            )
        except Exception as exc:
            return ReplyEvaluationRecord.for_error(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                error_message=f"规则评测异常({type(exc).__name__}): {exc}",
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
                metadata={"error_type": type(exc).__name__},
            )


@dataclass(frozen=True)
class JudgeRubric:
    """模型裁判的单个语义评分维度标准。"""

    dimension: str
    description: str
    max_score: float = 5.0
    pass_threshold: float = 4.0

    def __post_init__(self) -> None:
        if not isinstance(self.dimension, str) or not self.dimension.strip():
            raise ValueError("JudgeRubric.dimension 必须是非空字符串")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("JudgeRubric.description 必须是非空字符串")
        if (
            isinstance(self.max_score, bool)
            or not isinstance(self.max_score, (int, float))
            or not math.isfinite(self.max_score)
            or self.max_score <= 0
        ):
            raise ValueError("JudgeRubric.max_score 必须是 > 0 的有限数字")
        if (
            isinstance(self.pass_threshold, bool)
            or not isinstance(self.pass_threshold, (int, float))
            or not math.isfinite(self.pass_threshold)
            or self.pass_threshold < 0
            or self.pass_threshold > self.max_score
        ):
            raise ValueError(
                f"JudgeRubric.pass_threshold 必须在 [0, {self.max_score}] 之间"
            )
        object.__setattr__(self, "dimension", self.dimension.strip())
        object.__setattr__(self, "description", self.description.strip())
        object.__setattr__(self, "max_score", float(self.max_score))
        object.__setattr__(self, "pass_threshold", float(self.pass_threshold))

    def to_record(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "description": self.description,
            "max_score": self.max_score,
            "pass_threshold": self.pass_threshold,
        }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("模型裁判返回空响应")
    match = _JSON_FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("模型裁判响应根节点必须是 JSON 对象")
    return parsed


class ModelJudgeEvaluator:
    """可替换模型评测器：遵循 DataEgressPolicy(EVALUATION)、超时隔离与严格 JSON 契约。"""

    def __init__(
        self,
        llm: LLMClient,
        *,
        rubrics: Iterable[JudgeRubric],
        model_name: str = "judge-llm",
        evaluator_id: str = "model_judge",
        version: str = "1.0.0",
        system_prompt: str = DEFAULT_JUDGE_SYSTEM_PROMPT,
        temperature: float = 0.0,
        timeout: float = 30.0,
        data_policy: DataEgressPolicy | None = None,
    ) -> None:
        rubric_list = tuple(rubrics)
        if not rubric_list:
            raise ValueError("ModelJudgeEvaluator 至少需要 1 个 JudgeRubric")
        seen: set[str] = set()
        for r in rubric_list:
            if r.dimension in seen:
                raise ValueError(f"ModelJudgeEvaluator 存在重复维度: {r.dimension!r}")
            seen.add(r.dimension)
        if isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout 必须是 > 0 的数字")

        self.rubrics = rubric_list
        self.model_name = model_name.strip() or "judge-llm"
        self.system_prompt = system_prompt.strip()
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        if data_policy is not None and not isinstance(llm, PolicyEnforcingLLM):
            self._client: LLMClient = PolicyEnforcingLLM(
                llm,
                data_policy=data_policy,
                recipient=f"eval:{self.model_name}",
                purpose=DataPurpose.EVALUATION,
            )
        else:
            self._client = llm

        config_hash = compute_evaluator_hash(
            {
                "evaluator_id": evaluator_id,
                "version": version,
                "model": self.model_name,
                "system_prompt": self.system_prompt,
                "temperature": self.temperature,
                "rubrics": [r.to_record() for r in rubric_list],
            }
        )
        self._ref = EvaluatorRef(
            evaluator_id=evaluator_id,
            version=version,
            kind=EvaluatorKind.MODEL,
            model=self.model_name,
            config_hash=config_hash,
        )

    @property
    def evaluator_ref(self) -> EvaluatorRef:
        return self._ref

    def _build_messages(self, item: EvaluationInput) -> list[dict[str, Any]]:
        payload = {
            "user_query": item.user_query,
            "reply_text": item.reply_text,
            "reference_answer": item.reference_answer,
            "tool_results": [
                {
                    "name": tr.name,
                    "status": tr.status.value if tr.status else None,
                    "ok": tr.ok,
                    "content": tr.content[:500],
                }
                for tr in item.tool_results
            ],
            "receipts": [
                {
                    "tool_name": r.tool_name,
                    "status": r.status.value,
                    "external_id": r.external_id,
                    "reconciled": r.reconciled,
                }
                for r in item.receipts
            ],
            "sources": list(item.sources),
            "rubrics": [r.to_record() for r in self.rubrics],
            "output_format": {
                "dimensions": [
                    {
                        "dimension": "维度名",
                        "status": "PASSED | FAILED | UNDECIDABLE",
                        "score": "0~max_score 数字，UNDECIDABLE 时必须为 null",
                        "reason": "简明评判理由",
                        "evidence": ["支撑该判定的具体摘录或依据"],
                    }
                ]
            },
        }
        return [
            {
                "role": "system",
                "content": self.system_prompt,
            },
            {
                "role": "user",
                "content": json.dumps(
                    payload,
                    ensure_ascii=False,
                ),
            },
        ]

    def _parse_response(self, raw_text: str) -> tuple[DimensionScore, ...]:
        parsed = _extract_json_object(raw_text)
        raw_dims = parsed.get("dimensions")
        if not isinstance(raw_dims, list):
            raise ValueError("模型裁判 JSON 缺少列表字段 'dimensions'")
        by_name: dict[str, dict[str, Any]] = {}
        for entry in raw_dims:
            if not isinstance(entry, dict) or not isinstance(entry.get("dimension"), str):
                raise ValueError("dimensions 列表中存在格式非法的条目")
            key = entry["dimension"].strip()
            if key in by_name:
                raise ValueError(f"模型裁判返回了重复维度: {key!r}")
            by_name[key] = entry

        scores: list[DimensionScore] = []
        for rubric in self.rubrics:
            if rubric.dimension not in by_name:
                raise ValueError(f"模型裁判响应缺少必需维度: {rubric.dimension!r}")
            entry = by_name[rubric.dimension]
            raw_status = str(entry.get("status") or "").strip().upper()
            reason = str(entry.get("reason") or "").strip()
            raw_ev = entry.get("evidence")
            ev_items: list[EvidenceItem] = []
            if isinstance(raw_ev, list):
                for idx, snippet in enumerate(raw_ev):
                    text_val = str(snippet).strip()
                    if text_val:
                        ev_items.append(
                            EvidenceItem(
                                kind="model_rationale",
                                ref_id=f"judge:{rubric.dimension}:{idx + 1}",
                                summary=text_val,
                                excerpt=text_val[:200],
                            )
                        )
            elif isinstance(raw_ev, str) and raw_ev.strip():
                ev_items.append(
                    EvidenceItem(
                        kind="model_rationale",
                        ref_id=f"judge:{rubric.dimension}:1",
                        summary=raw_ev.strip(),
                        excerpt=raw_ev.strip()[:200],
                    )
                )

            if raw_status == DimensionStatus.UNDECIDABLE.value:
                final_reason = reason or f"模型裁判判定维度 '{rubric.dimension}' 信息不足，无法判定"
                if not ev_items:
                    ev_items.append(
                        EvidenceItem(
                            kind="model_rationale",
                            ref_id=f"judge:{rubric.dimension}",
                            summary=final_reason,
                        )
                    )
                scores.append(
                    DimensionScore(
                        dimension=rubric.dimension,
                        status=DimensionStatus.UNDECIDABLE,
                        score=None,
                        max_score=rubric.max_score,
                        threshold=rubric.pass_threshold,
                        reason=final_reason,
                        evidence=tuple(ev_items),
                        evaluator=self._ref,
                    )
                )
                continue

            raw_score = entry.get("score")
            if (
                isinstance(raw_score, bool)
                or not isinstance(raw_score, (int, float))
                or not math.isfinite(float(raw_score))
            ):
                raise ValueError(
                    f"维度 '{rubric.dimension}' 缺少合法数值分数: {raw_score!r}"
                )
            num_score = float(raw_score)
            if num_score < 0.0 or num_score > rubric.max_score:
                raise ValueError(
                    f"维度 '{rubric.dimension}' 分数 {num_score} 超出 [0, {rubric.max_score}]"
                )
            passed = num_score >= rubric.pass_threshold and raw_status != DimensionStatus.FAILED.value
            final_status = DimensionStatus.PASSED if passed else DimensionStatus.FAILED
            final_reason = reason or (
                f"得分 {num_score}/{rubric.max_score} 达到阈值 {rubric.pass_threshold}"
                if passed
                else f"得分 {num_score}/{rubric.max_score} 低于阈值 {rubric.pass_threshold}"
            )
            if not ev_items:
                ev_items.append(
                    EvidenceItem(
                        kind="model_rationale",
                        ref_id=f"judge:{rubric.dimension}",
                        summary=final_reason,
                    )
                )
            scores.append(
                DimensionScore(
                    dimension=rubric.dimension,
                    status=final_status,
                    score=num_score,
                    max_score=rubric.max_score,
                    threshold=rubric.pass_threshold,
                    reason=final_reason,
                    evidence=tuple(ev_items),
                    evaluator=self._ref,
                )
            )
        return tuple(scores)

    async def evaluate(self, item: EvaluationInput) -> ReplyEvaluationRecord:
        messages = self._build_messages(item)
        try:
            raw_text = await asyncio.wait_for(
                self._client.complete(
                    messages,
                    temperature=self.temperature,
                ),
                timeout=self.timeout,
            )
            dims = self._parse_response(raw_text)
            return ReplyEvaluationRecord.from_dimensions(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                dimensions=dims,
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
            )
        except (asyncio.TimeoutError, TimeoutError):
            return ReplyEvaluationRecord.for_error(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                error_message=f"模型裁判超时({self.timeout}s)",
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
                metadata={"error_type": "TimeoutError"},
            )
        except DataPolicyViolationError as exc:
            return ReplyEvaluationRecord.for_error(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                error_message=str(exc),
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
                metadata={"error_type": "DataPolicyViolationError"},
            )
        except Exception as exc:
            return ReplyEvaluationRecord.for_error(
                reply_id=item.reply_id,
                run_id=item.run_id,
                session_id=item.session_id,
                evaluator=self._ref,
                error_message=f"模型裁判失败({type(exc).__name__}): {exc}",
                trace_id=item.trace_id,
                agent_id=item.agent_id,
                agent_version=item.agent_version,
                config_hash=item.config_hash,
                metadata={"error_type": type(exc).__name__},
            )

@dataclass(frozen=True)
class HybridEvaluationResult:
    """规则优先混合评测流水线输出：同时保留汇总记录与规则/模型两份独立视图。"""

    record: ReplyEvaluationRecord
    rule_record: ReplyEvaluationRecord | None = None
    model_record: ReplyEvaluationRecord | None = None
    model_skipped: bool = False
    model_skip_reason: str = ""


class HybridEvaluationPipeline:
    """规则优先组合流水线：先规则后模型，失败可短路省成本，模型异常保规则并降级。"""

    def __init__(
        self,
        *,
        rule_evaluator: ReplyEvaluator | None = None,
        model_evaluator: ReplyEvaluator | None = None,
        evaluator_id: str = "hybrid_evaluator",
        version: str = "1.0.0",
        skip_model_on_rule_fail: bool = True,
        skip_model_on_rule_error: bool = True,
        degrade_model_error_to_undecidable: bool = True,
        store: EvaluationRecordStore | None = None,
    ) -> None:
        if rule_evaluator is None and model_evaluator is None:
            raise ValueError("HybridEvaluationPipeline 至少需要提供 rule_evaluator 或 model_evaluator")
        self.rule_evaluator = rule_evaluator
        self.model_evaluator = model_evaluator
        self.skip_model_on_rule_fail = bool(skip_model_on_rule_fail)
        self.skip_model_on_rule_error = bool(skip_model_on_rule_error)
        self.degrade_model_error_to_undecidable = bool(degrade_model_error_to_undecidable)
        self.store = store

        rule_ref = rule_evaluator.evaluator_ref if rule_evaluator is not None else None
        model_ref = model_evaluator.evaluator_ref if model_evaluator is not None else None
        config_hash = compute_evaluator_hash(
            {
                "evaluator_id": evaluator_id,
                "version": version,
                "rule_evaluator": rule_ref.to_record() if rule_ref is not None else None,
                "model_evaluator": model_ref.to_record() if model_ref is not None else None,
                "skip_model_on_rule_fail": self.skip_model_on_rule_fail,
                "skip_model_on_rule_error": self.skip_model_on_rule_error,
                "degrade_model_error_to_undecidable": self.degrade_model_error_to_undecidable,
            }
        )
        self._ref = EvaluatorRef(
            evaluator_id=evaluator_id,
            version=version,
            kind=EvaluatorKind.HYBRID,
            model=model_ref.model if model_ref is not None else None,
            config_hash=config_hash,
        )

    @property
    def evaluator_ref(self) -> EvaluatorRef:
        return self._ref

    @staticmethod
    def _merge_dimensions(
        primary: Iterable[DimensionScore],
        secondary: Iterable[DimensionScore],
    ) -> tuple[DimensionScore, ...]:
        merged: list[DimensionScore] = list(primary)
        used_names = {d.dimension for d in merged}
        for dim in secondary:
            if dim.dimension not in used_names:
                used_names.add(dim.dimension)
                merged.append(dim)
                continue
            prefix = dim.evaluator.evaluator_id if dim.evaluator is not None else "secondary"
            renamed = f"{prefix}:{dim.dimension}"
            idx = 2
            while renamed in used_names:
                renamed = f"{prefix}:{dim.dimension}:{idx}"
                idx += 1
            used_names.add(renamed)
            merged.append(
                DimensionScore(
                    dimension=renamed,
                    status=dim.status,
                    score=dim.score,
                    max_score=dim.max_score,
                    threshold=dim.threshold,
                    reason=dim.reason,
                    evidence=dim.evidence,
                    evaluator=dim.evaluator,
                )
            )
        return tuple(merged)

    async def _maybe_save(self, record: ReplyEvaluationRecord) -> None:
        if self.store is not None:
            await self.store.save(record)

    async def evaluate(self, item: EvaluationInput) -> HybridEvaluationResult:
        rule_record: ReplyEvaluationRecord | None = None
        model_record: ReplyEvaluationRecord | None = None

        if self.rule_evaluator is not None:
            rule_record = await self.rule_evaluator.evaluate(item)

        if rule_record is not None and self.model_evaluator is not None:
            if rule_record.status is EvaluationStatus.FAILED and self.skip_model_on_rule_fail:
                merged = ReplyEvaluationRecord.from_dimensions(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    dimensions=rule_record.dimensions,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={
                        "model_skipped": True,
                        "model_skip_reason": "rule_failed",
                        "rule_evaluation_id": rule_record.evaluation_id,
                    },
                )
                await self._maybe_save(merged)
                return HybridEvaluationResult(
                    record=merged,
                    rule_record=rule_record,
                    model_record=None,
                    model_skipped=True,
                    model_skip_reason="rule_failed",
                )
            if rule_record.status is EvaluationStatus.ERROR and self.skip_model_on_rule_error:
                err_record = ReplyEvaluationRecord.for_error(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    error_message=rule_record.undecidable_reason,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={
                        "model_skipped": True,
                        "model_skip_reason": "rule_error",
                        "rule_evaluation_id": rule_record.evaluation_id,
                    },
                )
                await self._maybe_save(err_record)
                return HybridEvaluationResult(
                    record=err_record,
                    rule_record=rule_record,
                    model_record=None,
                    model_skipped=True,
                    model_skip_reason="rule_error",
                )

        if self.model_evaluator is not None:
            model_record = await self.model_evaluator.evaluate(item)

        if rule_record is None:
            assert model_record is not None
            if model_record.status is EvaluationStatus.ERROR:
                final_record = ReplyEvaluationRecord.for_error(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    error_message=model_record.undecidable_reason,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={"model_evaluation_id": model_record.evaluation_id},
                )
            else:
                final_record = ReplyEvaluationRecord.from_dimensions(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    dimensions=model_record.dimensions,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={"model_evaluation_id": model_record.evaluation_id},
                )
            await self._maybe_save(final_record)
            return HybridEvaluationResult(
                record=final_record,
                rule_record=None,
                model_record=model_record,
            )

        if model_record is None:
            if rule_record.status is EvaluationStatus.ERROR:
                final_record = ReplyEvaluationRecord.for_error(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    error_message=rule_record.undecidable_reason,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={"rule_evaluation_id": rule_record.evaluation_id},
                )
            else:
                final_record = ReplyEvaluationRecord.from_dimensions(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    dimensions=rule_record.dimensions,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={"rule_evaluation_id": rule_record.evaluation_id},
                )
            await self._maybe_save(final_record)
            return HybridEvaluationResult(
                record=final_record,
                rule_record=rule_record,
                model_record=None,
            )

        if model_record.status is EvaluationStatus.ERROR:
            if (
                rule_record.status is not EvaluationStatus.ERROR
                and self.degrade_model_error_to_undecidable
            ):
                fallback_dim = DimensionScore(
                    dimension="model_judge",
                    status=DimensionStatus.UNDECIDABLE,
                    score=None,
                    reason=f"模型裁判异常，保留规则结论并降级为无法判定：{model_record.undecidable_reason}",
                    evidence=(
                        EvidenceItem(
                            kind="model_rationale",
                            ref_id=model_record.evaluation_id,
                            summary=model_record.undecidable_reason,
                        ),
                    ),
                    evaluator=model_record.evaluator,
                )
                combined = self._merge_dimensions(
                    rule_record.dimensions,
                    (fallback_dim,),
                )
                final_record = ReplyEvaluationRecord.from_dimensions(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    dimensions=combined,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={
                        "model_degraded": True,
                        "model_error": model_record.undecidable_reason,
                        "rule_evaluation_id": rule_record.evaluation_id,
                        "model_evaluation_id": model_record.evaluation_id,
                    },
                )
            else:
                final_record = ReplyEvaluationRecord.for_error(
                    reply_id=item.reply_id,
                    run_id=item.run_id,
                    session_id=item.session_id,
                    evaluator=self._ref,
                    error_message=model_record.undecidable_reason,
                    trace_id=item.trace_id,
                    agent_id=item.agent_id,
                    agent_version=item.agent_version,
                    config_hash=item.config_hash,
                    metadata={
                        "rule_evaluation_id": rule_record.evaluation_id,
                        "model_evaluation_id": model_record.evaluation_id,
                    },
                )
            await self._maybe_save(final_record)
            return HybridEvaluationResult(
                record=final_record,
                rule_record=rule_record,
                model_record=model_record,
            )

        if rule_record.status is EvaluationStatus.ERROR:
            rule_err_dim = DimensionScore(
                dimension="rule_evaluator",
                status=DimensionStatus.UNDECIDABLE,
                score=None,
                reason=f"规则评测异常：{rule_record.undecidable_reason}",
                evidence=(
                    EvidenceItem(
                        kind="rule_check",
                        ref_id=rule_record.evaluation_id,
                        summary=rule_record.undecidable_reason,
                    ),
                ),
                evaluator=rule_record.evaluator,
            )
            combined = self._merge_dimensions(
                (rule_err_dim,),
                model_record.dimensions,
            )
        else:
            combined = self._merge_dimensions(
                rule_record.dimensions,
                model_record.dimensions,
            )

        final_record = ReplyEvaluationRecord.from_dimensions(
            reply_id=item.reply_id,
            run_id=item.run_id,
            session_id=item.session_id,
            evaluator=self._ref,
            dimensions=combined,
            trace_id=item.trace_id,
            agent_id=item.agent_id,
            agent_version=item.agent_version,
            config_hash=item.config_hash,
            metadata={
                "model_skipped": False,
                "rule_evaluation_id": rule_record.evaluation_id,
                "model_evaluation_id": model_record.evaluation_id,
            },
        )
        await self._maybe_save(final_record)
        return HybridEvaluationResult(
            record=final_record,
            rule_record=rule_record,
            model_record=model_record,
        )


@dataclass(frozen=True)
class HumanAnnotation:
    """人工标注真值样本：可用于评测校准，也可直接转为 HUMAN 评测记录入库/更正。"""

    reply_id: str
    run_id: str
    session_id: str
    annotator_id: str
    expected_status: EvaluationStatus
    expected_score: float | None = None
    dimension_labels: dict[str, DimensionStatus] = field(default_factory=dict)
    notes: str = ""
    supersedes_evaluation_id: str | None = None
    version: str = "1.0.0"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reply_id",
            validate_record_id(
                self.reply_id,
                "reply_id",
            ),
        )
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("HumanAnnotation.run_id 不能为空")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("HumanAnnotation.session_id 不能为空")
        if not isinstance(self.annotator_id, str) or not self.annotator_id.strip():
            raise ValueError("HumanAnnotation.annotator_id 不能为空")
        object.__setattr__(self, "run_id", self.run_id.strip())
        object.__setattr__(self, "session_id", self.session_id.strip())
        object.__setattr__(self, "annotator_id", self.annotator_id.strip())

        status = (
            self.expected_status
            if isinstance(self.expected_status, EvaluationStatus)
            else EvaluationStatus(self.expected_status)
        )
        if status is EvaluationStatus.ERROR:
            raise ValueError("人工标注 expected_status 不能为 ERROR")
        object.__setattr__(self, "expected_status", status)

        if self.expected_score is not None:
            if status is EvaluationStatus.UNDECIDABLE:
                raise ValueError("人工标注为 UNDECIDABLE 时 expected_score 必须为 None")
            if (
                isinstance(self.expected_score, bool)
                or not isinstance(self.expected_score, (int, float))
                or not math.isfinite(float(self.expected_score))
                or not (0.0 <= float(self.expected_score) <= 1.0)
            ):
                raise ValueError("expected_score 必须是 [0.0, 1.0] 之间的有限数字或 None")
            object.__setattr__(self, "expected_score", float(self.expected_score))

        cleaned_labels: dict[str, DimensionStatus] = {}
        for k, v in dict(self.dimension_labels).items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError("dimension_labels 的键必须是非空字符串")
            dim_status = v if isinstance(v, DimensionStatus) else DimensionStatus(v)
            cleaned_labels[k.strip()] = dim_status
        if status is EvaluationStatus.PASSED and any(
            st in (DimensionStatus.FAILED, DimensionStatus.UNDECIDABLE)
            for st in cleaned_labels.values()
        ):
            raise ValueError("expected_status 为 PASSED 时，dimension_labels 不能含 FAILED/UNDECIDABLE")
        object.__setattr__(self, "dimension_labels", cleaned_labels)
        object.__setattr__(self, "notes", (self.notes or "").strip())

        if self.supersedes_evaluation_id is not None:
            object.__setattr__(
                self,
                "supersedes_evaluation_id",
                validate_record_id(
                    self.supersedes_evaluation_id,
                    "supersedes_evaluation_id",
                ),
            )

    def to_evaluation_record(
        self,
        *,
        trace_id: str | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        config_hash: str | None = None,
    ) -> ReplyEvaluationRecord:
        """转换为标准 HUMAN 评测记录，可直接持久化至 EvaluationRecordStore 或构成更正链。"""
        ref = EvaluatorRef(
            evaluator_id=f"human:{self.annotator_id}",
            version=self.version,
            kind=EvaluatorKind.HUMAN,
        )
        note_text = self.notes or f"人工复核结论：{self.expected_status.value}"
        human_ev = EvidenceItem(
            kind="human_note",
            ref_id=f"annotator:{self.annotator_id}",
            summary=note_text,
        )

        dims: list[DimensionScore] = []
        for dim_name, dim_status in self.dimension_labels.items():
            if dim_status in (DimensionStatus.UNDECIDABLE, DimensionStatus.SKIPPED):
                dim_score = None
            elif dim_status is DimensionStatus.PASSED:
                dim_score = 1.0
            else:
                dim_score = 0.0
            dims.append(
                DimensionScore(
                    dimension=dim_name,
                    status=dim_status,
                    score=dim_score,
                    max_score=1.0,
                    reason=note_text,
                    evidence=(human_ev,),
                    evaluator=ref,
                )
            )

        needs_overall = not dims or (
            self.expected_status is EvaluationStatus.FAILED
            and not any(d.status is DimensionStatus.FAILED for d in dims)
        ) or (
            self.expected_status is EvaluationStatus.UNDECIDABLE
            and not any(d.status is DimensionStatus.UNDECIDABLE for d in dims)
        )
        if needs_overall:
            overall_dim_status = (
                DimensionStatus.PASSED
                if self.expected_status is EvaluationStatus.PASSED
                else DimensionStatus.FAILED
                if self.expected_status is EvaluationStatus.FAILED
                else DimensionStatus.UNDECIDABLE
            )
            overall_dim_score = (
                None
                if overall_dim_status is DimensionStatus.UNDECIDABLE
                else (
                    self.expected_score
                    if self.expected_score is not None
                    else (1.0 if overall_dim_status is DimensionStatus.PASSED else 0.0)
                )
            )
            dims.append(
                DimensionScore(
                    dimension="human_overall",
                    status=overall_dim_status,
                    score=overall_dim_score,
                    max_score=1.0,
                    reason=note_text,
                    evidence=(human_ev,),
                    evaluator=ref,
                )
            )

        return ReplyEvaluationRecord(
            reply_id=self.reply_id,
            run_id=self.run_id,
            session_id=self.session_id,
            status=self.expected_status,
            evaluator=ref,
            dimensions=tuple(dims),
            overall_score=(
                None
                if self.expected_status is EvaluationStatus.UNDECIDABLE
                else self.expected_score
            ),
            undecidable_reason=(
                note_text
                if self.expected_status is EvaluationStatus.UNDECIDABLE
                else ""
            ),
            summary=note_text,
            trace_id=trace_id,
            agent_id=agent_id,
            agent_version=agent_version,
            config_hash=config_hash,
            supersedes_evaluation_id=self.supersedes_evaluation_id,
            metadata={"annotator_id": self.annotator_id},
        )


@dataclass(frozen=True)
class CalibrationMismatch:
    """单条机器评测与人工标注的偏差明细。"""

    reply_id: str
    human_status: EvaluationStatus
    predicted_status: EvaluationStatus
    kind: str  # false_positive | false_negative | status_mismatch | evaluator_error
    human_score: float | None = None
    predicted_score: float | None = None
    note: str = ""

    def to_record(self) -> dict[str, Any]:
        return {
            "reply_id": self.reply_id,
            "human_status": self.human_status.value,
            "predicted_status": self.predicted_status.value,
            "kind": self.kind,
            "human_score": self.human_score,
            "predicted_score": self.predicted_score,
            "note": self.note,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """机器评测相对人工标注的校准报告（ERROR 样本单独统计，不污染一致率分母）。"""

    total_annotated: int
    matched_predictions: int
    evaluated_count: int
    error_count: int
    missing_predictions: int
    agreement_rate: float | None
    false_positives: int
    false_negatives: int
    score_mae: float | None
    dimension_agreement: dict[str, float]
    mismatches: tuple[CalibrationMismatch, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "total_annotated": self.total_annotated,
            "matched_predictions": self.matched_predictions,
            "evaluated_count": self.evaluated_count,
            "error_count": self.error_count,
            "missing_predictions": self.missing_predictions,
            "agreement_rate": self.agreement_rate,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "score_mae": self.score_mae,
            "dimension_agreement": dict(self.dimension_agreement),
            "mismatches": [m.to_record() for m in self.mismatches],
        }


def calibrate_against_human(
    predictions: Iterable[ReplyEvaluationRecord],
    annotations: Iterable[HumanAnnotation],
) -> CalibrationReport:
    """对比机器评测记录与人工标注真值，输出一致率、FP/FN、分维度一致率与 MAE。"""
    pred_by_reply: dict[str, ReplyEvaluationRecord] = {}
    for rec in predictions:
        prev = pred_by_reply.get(rec.reply_id)
        if prev is None or rec.created_at >= prev.created_at:
            pred_by_reply[rec.reply_id] = rec

    total_annotated = 0
    matched_predictions = 0
    evaluated_count = 0
    error_count = 0
    missing_predictions = 0
    exact_matches = 0
    false_positives = 0
    false_negatives = 0
    abs_errors: list[float] = []
    dim_stats: dict[str, list[int]] = {}
    mismatches: list[CalibrationMismatch] = []

    for ann in annotations:
        total_annotated += 1
        pred = pred_by_reply.get(ann.reply_id)
        if pred is None:
            missing_predictions += 1
            continue
        matched_predictions += 1

        if pred.status is EvaluationStatus.ERROR:
            error_count += 1
            mismatches.append(
                CalibrationMismatch(
                    reply_id=ann.reply_id,
                    human_status=ann.expected_status,
                    predicted_status=pred.status,
                    kind="evaluator_error",
                    human_score=ann.expected_score,
                    predicted_score=None,
                    note=pred.undecidable_reason,
                )
            )
            continue

        evaluated_count += 1
        if pred.status is ann.expected_status:
            exact_matches += 1
        else:
            if (
                ann.expected_status is EvaluationStatus.FAILED
                and pred.status is EvaluationStatus.PASSED
            ):
                false_positives += 1
                kind = "false_positive"
            elif (
                ann.expected_status is EvaluationStatus.PASSED
                and pred.status is EvaluationStatus.FAILED
            ):
                false_negatives += 1
                kind = "false_negative"
            else:
                kind = "status_mismatch"
            mismatches.append(
                CalibrationMismatch(
                    reply_id=ann.reply_id,
                    human_status=ann.expected_status,
                    predicted_status=pred.status,
                    kind=kind,
                    human_score=ann.expected_score,
                    predicted_score=pred.overall_score,
                    note=ann.notes or pred.summary,
                )
            )

        if ann.expected_score is not None and pred.overall_score is not None:
            abs_errors.append(abs(pred.overall_score - ann.expected_score))

        pred_dims = {d.dimension: d.status for d in pred.dimensions}
        for dim_name, expected_dim_status in ann.dimension_labels.items():
            if dim_name in pred_dims:
                hits, total = dim_stats.get(dim_name, [0, 0])
                if pred_dims[dim_name] is expected_dim_status:
                    hits += 1
                dim_stats[dim_name] = [hits, total + 1]

    agreement_rate = (
        round(exact_matches / evaluated_count, 4)
        if evaluated_count > 0
        else None
    )
    score_mae = (
        round(sum(abs_errors) / len(abs_errors), 4)
        if abs_errors
        else None
    )
    dimension_agreement = {
        name: round(hits / total, 4)
        for name, (hits, total) in sorted(dim_stats.items())
    }
    return CalibrationReport(
        total_annotated=total_annotated,
        matched_predictions=matched_predictions,
        evaluated_count=evaluated_count,
        error_count=error_count,
        missing_predictions=missing_predictions,
        agreement_rate=agreement_rate,
        false_positives=false_positives,
        false_negatives=false_negatives,
        score_mae=score_mae,
        dimension_agreement=dimension_agreement,
        mismatches=tuple(mismatches),
    )