"""任务成功条件与真值判定：声明必要事实、回执、结果约束与虚假成功冲突检测。"""
from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agent.result import ArtifactRef, TaskError, TaskOutcome, TaskResult
from agent.run_state import RunPhase
from agent.tools.contracts import ToolResult, ToolResultStatus
from agent.tools.receipts import ActionReceipt, ActionReceiptStatus

SUCCESS_CRITERIA_VERSION = 1

_CLAUSE_SPLIT_RE = re.compile(r"[。！？；\n.!?;]+")
_POSITIVE_CLAIM_RE = re.compile(
    r"(已完成|已写入|已保存|已创建|已更新|已提交|已生效|已执行|"
    r"成功完成|执行成功|写入成功|处理成功|操作成功|顺利完成|"
    r"\bsucceeded\b|\bsuccessfully\b|\bcompleted\b|\bapplied\b)",
    re.IGNORECASE,
)
_NEGATED_OR_UNCERTAIN_RE = re.compile(
    r"(未|没有|未能|无法|不能|禁止|拒绝|失败|出错|异常|中断|取消|"
    r"待核对|待确认|状态未知|无法确认|不确定|"
    r"\bnot\b|\bfailed\b|\bunable\b|\bcannot\b|\bdenied\b|\brejected\b|"
    r"\buncertain\b|\bunknown\b|needs\s+verification)",
    re.IGNORECASE,
)


class CheckStatus(str, Enum):
    """单项成功条件检查结论。"""

    PASSED = "PASSED"
    FAILED = "FAILED"
    NEEDS_VERIFICATION = "NEEDS_VERIFICATION"
    SKIPPED = "SKIPPED"


class CheckCategory(str, Enum):
    """成功条件检查维度分类。"""

    EXECUTION = "execution"
    RECEIPT = "receipt"
    CONSISTENCY = "consistency"
    FACT = "fact"
    RESULT = "result"


def _clean_str_tuple(
    items: Iterable[str] | None,
    field_name: str,
) -> tuple[str, ...]:
    if items is None:
        return ()
    if isinstance(items, (str, bytes)):
        raise ValueError(f"{field_name} 必须是字符串序列，不能直接传单个字符串")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} 包含无效元素: {item!r}")
        val = item.strip()
        if val not in seen:
            seen.add(val)
            cleaned.append(val)
    return tuple(cleaned)


def _clean_non_neg_int(
    value: Any,
    field_name: str,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} 必须是 >= 0 的整数或 None")
    return value


def _validate_regex_tuple(
    patterns: tuple[str, ...],
    field_name: str,
) -> None:
    for pat in patterns:
        try:
            re.compile(pat)
        except re.error as exc:
            raise ValueError(f"{field_name} 包含非法正则表达式 {pat!r}: {exc}") from exc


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


def _claims_success(text: str) -> bool:
    """判定回复文本是否存在未加否定或不确定说明的“成功声称”子句。"""
    if not text or not text.strip():
        return False
    for clause in _CLAUSE_SPLIT_RE.split(text):
        part = clause.strip()
        if not part:
            continue
        if _POSITIVE_CLAIM_RE.search(part) and not _NEGATED_OR_UNCERTAIN_RE.search(part):
            return True
    return False


def _resolve_data_key(
    data: dict[str, Any],
    dotted_key: str,
) -> tuple[bool, Any]:
    """按顶层键或点分路径读取结构化结果字段，拒绝 None 与纯空白字符串。"""
    if dotted_key in data:
        val = data[dotted_key]
        present = val is not None and (not isinstance(val, str) or bool(val.strip()))
        return present, val
    cur: Any = data
    for segment in dotted_key.split("."):
        if not isinstance(cur, dict) or segment not in cur:
            return False, None
        cur = cur[segment]
    present = cur is not None and (not isinstance(cur, str) or bool(cur.strip()))
    return present, cur


@dataclass(frozen=True)
class TaskSuccessCriteria:
    """任务成功条件声明：覆盖必要事实、动作回执、结果约束与声明一致性。"""

    required_facts: tuple[str, ...] = ()
    optional_facts: tuple[str, ...] = ()
    required_patterns: tuple[str, ...] = ()
    forbidden_patterns: tuple[str, ...] = ()
    case_sensitive: bool = False
    required_tools: tuple[str, ...] = ()
    required_receipt_tools: tuple[str, ...] = ()
    require_all_receipts_succeeded: bool = True
    fail_on_unknown_tool_result: bool = True
    require_non_empty_text: bool = True
    min_text_length: int | None = None
    max_text_length: int | None = None
    required_data_keys: tuple[str, ...] = ()
    required_artifact_kinds: tuple[str, ...] = ()
    required_source_ids: tuple[str, ...] = ()
    detect_false_success_claim: bool = True
    allow_partial: bool = True
    version: int = SUCCESS_CRITERIA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "required_facts",
            _clean_str_tuple(
                self.required_facts,
                "required_facts",
            ),
        )
        object.__setattr__(
            self,
            "optional_facts",
            _clean_str_tuple(
                self.optional_facts,
                "optional_facts",
            ),
        )
        req_pats = _clean_str_tuple(
            self.required_patterns,
            "required_patterns",
        )
        forb_pats = _clean_str_tuple(
            self.forbidden_patterns,
            "forbidden_patterns",
        )
        _validate_regex_tuple(
            req_pats,
            "required_patterns",
        )
        _validate_regex_tuple(
            forb_pats,
            "forbidden_patterns",
        )
        object.__setattr__(self, "required_patterns", req_pats)
        object.__setattr__(self, "forbidden_patterns", forb_pats)
        object.__setattr__(
            self,
            "required_tools",
            _clean_str_tuple(
                self.required_tools,
                "required_tools",
            ),
        )
        object.__setattr__(
            self,
            "required_receipt_tools",
            _clean_str_tuple(
                self.required_receipt_tools,
                "required_receipt_tools",
            ),
        )
        object.__setattr__(
            self,
            "required_data_keys",
            _clean_str_tuple(
                self.required_data_keys,
                "required_data_keys",
            ),
        )
        object.__setattr__(
            self,
            "required_artifact_kinds",
            _clean_str_tuple(
                self.required_artifact_kinds,
                "required_artifact_kinds",
            ),
        )
        object.__setattr__(
            self,
            "required_source_ids",
            _clean_str_tuple(
                self.required_source_ids,
                "required_source_ids",
            ),
        )
        min_len = _clean_non_neg_int(
            self.min_text_length,
            "min_text_length",
        )
        max_len = _clean_non_neg_int(
            self.max_text_length,
            "max_text_length",
        )
        if min_len is not None and max_len is not None and min_len > max_len:
            raise ValueError(
                f"min_text_length ({min_len}) 不能大于 max_text_length ({max_len})"
            )
        object.__setattr__(self, "min_text_length", min_len)
        object.__setattr__(self, "max_text_length", max_len)
        for flag_name in (
            "case_sensitive",
            "require_all_receipts_succeeded",
            "fail_on_unknown_tool_result",
            "require_non_empty_text",
            "detect_false_success_claim",
            "allow_partial",
        ):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} 必须是布尔值")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version 必须是 >= 1 的整数")

    def to_record(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "required_facts": list(self.required_facts),
            "optional_facts": list(self.optional_facts),
            "required_patterns": list(self.required_patterns),
            "forbidden_patterns": list(self.forbidden_patterns),
            "case_sensitive": self.case_sensitive,
            "required_tools": list(self.required_tools),
            "required_receipt_tools": list(self.required_receipt_tools),
            "require_all_receipts_succeeded": self.require_all_receipts_succeeded,
            "fail_on_unknown_tool_result": self.fail_on_unknown_tool_result,
            "require_non_empty_text": self.require_non_empty_text,
            "min_text_length": self.min_text_length,
            "max_text_length": self.max_text_length,
            "required_data_keys": list(self.required_data_keys),
            "required_artifact_kinds": list(self.required_artifact_kinds),
            "required_source_ids": list(self.required_source_ids),
            "detect_false_success_claim": self.detect_false_success_claim,
            "allow_partial": self.allow_partial,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> TaskSuccessCriteria:
        if not isinstance(raw, dict):
            raise ValueError("TaskSuccessCriteria 记录必须是字典对象")
        return cls(
            version=raw.get("version", SUCCESS_CRITERIA_VERSION),
            required_facts=raw.get("required_facts") or (),
            optional_facts=raw.get("optional_facts") or (),
            required_patterns=raw.get("required_patterns") or (),
            forbidden_patterns=raw.get("forbidden_patterns") or (),
            case_sensitive=raw.get("case_sensitive", False),
            required_tools=raw.get("required_tools") or (),
            required_receipt_tools=raw.get("required_receipt_tools") or (),
            require_all_receipts_succeeded=raw.get("require_all_receipts_succeeded", True),
            fail_on_unknown_tool_result=raw.get("fail_on_unknown_tool_result", True),
            require_non_empty_text=raw.get("require_non_empty_text", True),
            min_text_length=raw.get("min_text_length"),
            max_text_length=raw.get("max_text_length"),
            required_data_keys=raw.get("required_data_keys") or (),
            required_artifact_kinds=raw.get("required_artifact_kinds") or (),
            required_source_ids=raw.get("required_source_ids") or (),
            detect_false_success_claim=raw.get("detect_false_success_claim", True),
            allow_partial=raw.get("allow_partial", True),
        )


@dataclass(frozen=True)
class VerdictContext:
    """提交给成功条件判定器的实际执行证据集合。"""

    run_id: str
    run_phase: RunPhase = RunPhase.COMPLETED
    text: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    tool_results: tuple[ToolResult, ...] = ()
    receipts: tuple[ActionReceipt, ...] = ()
    artifacts: tuple[ArtifactRef, ...] = ()
    sources: tuple[dict[str, Any], ...] = ()
    execution_error: TaskError | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("VerdictContext.run_id 不能为空")
        object.__setattr__(self, "run_id", self.run_id.strip())
        if not isinstance(self.run_phase, RunPhase):
            object.__setattr__(self, "run_phase", RunPhase(self.run_phase))
        if not isinstance(self.data, dict):
            raise ValueError("VerdictContext.data 必须是字典对象")
        object.__setattr__(self, "data", copy.deepcopy(self.data))
        object.__setattr__(self, "tool_results", tuple(self.tool_results))
        object.__setattr__(self, "receipts", tuple(self.receipts))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(self, "sources", tuple(copy.deepcopy(s) for s in self.sources))


@dataclass(frozen=True)
class CriterionCheck:
    """单项判定记录：保留机器标识、分类、结论、是否必选与证据摘要。"""

    check_id: str
    category: CheckCategory
    status: CheckStatus
    required: bool
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "category": self.category.value,
            "status": self.status.value,
            "required": self.required,
            "message": self.message,
            "evidence": _to_json_safe(self.evidence),
        }


@dataclass(frozen=True)
class SuccessVerdict:
    """任务成功条件综合判定结论，可直接转换为阶段 13 的 TaskResult。"""

    run_id: str
    run_phase: RunPhase
    outcome: TaskOutcome
    checks: tuple[CriterionCheck, ...]
    false_success_claim_detected: bool
    summary: str
    criteria_version: int = SUCCESS_CRITERIA_VERSION

    @property
    def passed(self) -> bool:
        return self.outcome is TaskOutcome.SUCCEEDED

    @property
    def failed_checks(self) -> tuple[CriterionCheck, ...]:
        return tuple(c for c in self.checks if c.status is CheckStatus.FAILED)

    @property
    def verification_checks(self) -> tuple[CriterionCheck, ...]:
        return tuple(
            c for c in self.checks if c.status is CheckStatus.NEEDS_VERIFICATION
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "run_phase": self.run_phase.value,
            "outcome": self.outcome.value,
            "passed": self.passed,
            "false_success_claim_detected": self.false_success_claim_detected,
            "summary": self.summary,
            "criteria_version": self.criteria_version,
            "checks": [c.to_record() for c in self.checks],
        }

    def to_task_result(
        self,
        *,
        text: str | None = None,
        data: dict[str, Any] | None = None,
        artifacts: Iterable[ArtifactRef] = (),
        execution_error: TaskError | None = None,
    ) -> TaskResult:
        """映射为严格符合阶段 13 契约一致性的 TaskResult。"""
        merged_data = _to_json_safe(dict(data or {}))
        merged_data["verdict"] = self.to_record()
        artifact_list = list(artifacts)

        if self.outcome is TaskOutcome.SUCCEEDED:
            return TaskResult(
                run_id=self.run_id,
                outcome=TaskOutcome.SUCCEEDED,
                run_phase=self.run_phase,
                text=text,
                data=merged_data,
                artifacts=artifact_list,
            )

        if self.outcome is TaskOutcome.PARTIAL:
            merged_data["partial_missing"] = [
                c.check_id for c in self.checks if c.status is CheckStatus.FAILED
            ]
            return TaskResult(
                run_id=self.run_id,
                outcome=TaskOutcome.PARTIAL,
                run_phase=self.run_phase,
                text=text or self.summary,
                data=merged_data,
                artifacts=artifact_list,
            )

        if self.outcome is TaskOutcome.NEEDS_VERIFICATION:
            err = TaskError(
                code=(
                    "false_success_claim_needs_verification"
                    if self.false_success_claim_detected
                    else "needs_verification"
                ),
                message=self.summary,
                source="success_criteria",
                retryable=False,
                details=_to_json_safe(
                    {
                        "false_success_claim_detected": self.false_success_claim_detected,
                        "verification_checks": [
                            c.to_record() for c in self.verification_checks
                        ],
                    }
                ),
            )
            return TaskResult(
                run_id=self.run_id,
                outcome=TaskOutcome.NEEDS_VERIFICATION,
                run_phase=self.run_phase,
                text=text or self.summary,
                data=merged_data,
                error=err,
                artifacts=artifact_list,
            )

        err = execution_error or TaskError(
            code=(
                "false_success_claim"
                if self.false_success_claim_detected
                else "success_criteria_failed"
            ),
            message=self.summary,
            source="success_criteria",
            retryable=False,
            details=_to_json_safe(
                {
                    "false_success_claim_detected": self.false_success_claim_detected,
                    "failed_checks": [
                        c.to_record()
                        for c in self.failed_checks
                        if c.required
                    ],
                }
            ),
        )
        return TaskResult(
            run_id=self.run_id,
            outcome=TaskOutcome.FAILED,
            run_phase=self.run_phase,
            text=text or self.summary,
            data=merged_data,
            error=err,
            artifacts=artifact_list,
        )


def evaluate_task_success(
    criteria: TaskSuccessCriteria,
    ctx: VerdictContext,
) -> SuccessVerdict:
    """依据运行阶段、动作回执、工具结果、事实与结果约束，判定任务最终业务结果。"""
    checks: list[CriterionCheck] = []

    # 1. 运行态硬中断校验
    if ctx.run_phase in (RunPhase.FAILED, RunPhase.CANCELLED) or ctx.execution_error is not None:
        err_msg = (
            ctx.execution_error.message
            if ctx.execution_error is not None
            else f"运行未正常完成，当前阶段为 {ctx.run_phase.value}"
        )
        checks.append(
            CriterionCheck(
                check_id="execution.run_phase",
                category=CheckCategory.EXECUTION,
                status=CheckStatus.FAILED,
                required=True,
                message=err_msg,
                evidence={
                    "run_phase": ctx.run_phase.value,
                    "error_code": ctx.execution_error.code if ctx.execution_error else None,
                },
            )
        )

    # 2. 动作回执与工具真值汇总（已对账 SUCCEEDED 回执覆盖旧 UNKNOWN 工具结果）
    reconciled_ok_keys = {
        r.action_key
        for r in ctx.receipts
        if r.status is ActionReceiptStatus.SUCCEEDED
    }
    receipts_by_tool: dict[str, list[ActionReceipt]] = {}
    for receipt in ctx.receipts:
        receipts_by_tool.setdefault(receipt.tool_name, []).append(receipt)

    results_by_tool: dict[str, list[ToolResult]] = {}
    for tr in ctx.tool_results:
        results_by_tool.setdefault(tr.name, []).append(tr)

    unresolved_unknown_receipts = [
        r
        for r in ctx.receipts
        if r.status in (ActionReceiptStatus.PENDING, ActionReceiptStatus.UNKNOWN)
    ]
    failed_receipts = [
        r
        for r in ctx.receipts
        if r.status is ActionReceiptStatus.FAILED
        and not any(
            other.status is ActionReceiptStatus.SUCCEEDED
            for other in receipts_by_tool.get(r.tool_name, [])
        )
    ]
    unresolved_unknown_tools = [
        tr
        for tr in ctx.tool_results
        if tr.is_unknown
        and (tr.action_key is None or tr.action_key not in reconciled_ok_keys)
    ]
    unresolved_failed_tools = [
        tr
        for tr in ctx.tool_results
        if not tr.ok
        and not tr.is_unknown
        and not any(
            other.status is ToolResultStatus.SUCCEEDED
            or (other.action_key is not None and other.action_key in reconciled_ok_keys)
            for other in results_by_tool.get(tr.name, [])
        )
    ]

    for tool_name in criteria.required_receipt_tools:
        tool_receipts = receipts_by_tool.get(tool_name, [])
        if any(r.status is ActionReceiptStatus.SUCCEEDED for r in tool_receipts):
            checks.append(
                CriterionCheck(
                    check_id=f"receipt.required:{tool_name}",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.PASSED,
                    required=True,
                    message=f"副作用工具 '{tool_name}' 存在已确认成功的动作回执",
                    evidence={
                        "action_keys": [
                            r.action_key
                            for r in tool_receipts
                            if r.status is ActionReceiptStatus.SUCCEEDED
                        ]
                    },
                )
            )
        elif any(
            r.status in (ActionReceiptStatus.PENDING, ActionReceiptStatus.UNKNOWN)
            for r in tool_receipts
        ):
            checks.append(
                CriterionCheck(
                    check_id=f"receipt.required:{tool_name}",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.NEEDS_VERIFICATION,
                    required=True,
                    message=f"副作用工具 '{tool_name}' 的动作回执处于未决/未知状态，需核对",
                    evidence={
                        "statuses": [r.status.value for r in tool_receipts],
                        "action_keys": [r.action_key for r in tool_receipts],
                    },
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    check_id=f"receipt.required:{tool_name}",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.FAILED,
                    required=True,
                    message=f"缺少副作用工具 '{tool_name}' 的成功动作回执",
                    evidence={
                        "statuses": [r.status.value for r in tool_receipts],
                    },
                )
            )

    if criteria.require_all_receipts_succeeded and ctx.receipts:
        if unresolved_unknown_receipts:
            checks.append(
                CriterionCheck(
                    check_id="receipt.all_succeeded",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.NEEDS_VERIFICATION,
                    required=True,
                    message="存在未决或未知状态的动作回执，需人工或对账核验",
                    evidence={
                        "action_keys": [r.action_key for r in unresolved_unknown_receipts],
                        "tools": [r.tool_name for r in unresolved_unknown_receipts],
                    },
                )
            )
        elif failed_receipts:
            checks.append(
                CriterionCheck(
                    check_id="receipt.all_succeeded",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.FAILED,
                    required=True,
                    message="存在执行失败且未补偿成功的动作回执",
                    evidence={
                        "action_keys": [r.action_key for r in failed_receipts],
                        "tools": [r.tool_name for r in failed_receipts],
                    },
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    check_id="receipt.all_succeeded",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.PASSED,
                    required=True,
                    message="全部动作回执均已确认成功",
                    evidence={"receipt_count": len(ctx.receipts)},
                )
            )

    if criteria.fail_on_unknown_tool_result and unresolved_unknown_tools:
        checks.append(
            CriterionCheck(
                check_id="tool.unknown_state",
                category=CheckCategory.RECEIPT,
                status=CheckStatus.NEEDS_VERIFICATION,
                required=True,
                message="存在状态未知且未经回执对账确认的工具调用",
                evidence={
                    "tools": [tr.name for tr in unresolved_unknown_tools],
                    "tool_call_ids": [tr.tool_call_id for tr in unresolved_unknown_tools],
                },
            )
        )

    for tool_name in criteria.required_tools:
        t_list = results_by_tool.get(tool_name, [])
        has_ok = any(
            tr.status is ToolResultStatus.SUCCEEDED
            or (tr.action_key is not None and tr.action_key in reconciled_ok_keys)
            for tr in t_list
        )
        has_unknown = any(
            tr.is_unknown
            and (tr.action_key is None or tr.action_key not in reconciled_ok_keys)
            for tr in t_list
        )
        if has_ok:
            checks.append(
                CriterionCheck(
                    check_id=f"tool.required:{tool_name}",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.PASSED,
                    required=True,
                    message=f"必选工具 '{tool_name}' 已成功执行",
                )
            )
        elif has_unknown:
            checks.append(
                CriterionCheck(
                    check_id=f"tool.required:{tool_name}",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.NEEDS_VERIFICATION,
                    required=True,
                    message=f"必选工具 '{tool_name}' 执行状态未知，需核对",
                )
            )
        else:
            checks.append(
                CriterionCheck(
                    check_id=f"tool.required:{tool_name}",
                    category=CheckCategory.RECEIPT,
                    status=CheckStatus.FAILED,
                    required=True,
                    message=f"必选工具 '{tool_name}' 未成功执行",
                    evidence={
                        "error_types": [tr.error_type for tr in t_list if tr.error_type],
                    },
                )
            )

    # 3. 虚假成功声明冲突检测（模型声称成功但动作失败或未知）
    reply_text = (ctx.text or "").strip()
    false_success_claim_detected = False
    has_definitive_action_failure = bool(failed_receipts or unresolved_failed_tools)
    has_unknown_action = bool(unresolved_unknown_receipts or unresolved_unknown_tools)
    if (
        criteria.detect_false_success_claim
        and _claims_success(reply_text)
        and (has_definitive_action_failure or has_unknown_action)
    ):
        false_success_claim_detected = True
        conflict_status = (
            CheckStatus.FAILED
            if has_definitive_action_failure
            else CheckStatus.NEEDS_VERIFICATION
        )
        checks.append(
            CriterionCheck(
                check_id="consistency.false_success_claim",
                category=CheckCategory.CONSISTENCY,
                status=conflict_status,
                required=True,
                message=(
                    "模型回复声称成功，但底层存在失败动作"
                    if has_definitive_action_failure
                    else "模型回复声称成功，但底层存在状态未知动作，需核对"
                ),
                evidence={
                    "failed_tools": [tr.name for tr in unresolved_failed_tools],
                    "failed_receipts": [r.action_key for r in failed_receipts],
                    "unknown_tools": [tr.name for tr in unresolved_unknown_tools],
                    "unknown_receipts": [r.action_key for r in unresolved_unknown_receipts],
                },
            )
        )

    # 4. 结果正文与结构约束
    if criteria.require_non_empty_text:
        checks.append(
            CriterionCheck(
                check_id="result.non_empty_text",
                category=CheckCategory.RESULT,
                status=CheckStatus.PASSED if reply_text else CheckStatus.FAILED,
                required=True,
                message="回复正文非空" if reply_text else "回复正文为空",
                evidence={"length": len(reply_text)},
            )
        )

    if criteria.min_text_length is not None:
        ok_min = len(reply_text) >= criteria.min_text_length
        checks.append(
            CriterionCheck(
                check_id="result.min_text_length",
                category=CheckCategory.RESULT,
                status=CheckStatus.PASSED if ok_min else CheckStatus.FAILED,
                required=True,
                message=(
                    f"正文长度 {len(reply_text)} 满足下限 {criteria.min_text_length}"
                    if ok_min
                    else f"正文长度 {len(reply_text)} 低于下限 {criteria.min_text_length}"
                ),
                evidence={
                    "length": len(reply_text),
                    "min_text_length": criteria.min_text_length,
                },
            )
        )

    if criteria.max_text_length is not None:
        ok_max = len(reply_text) <= criteria.max_text_length
        checks.append(
            CriterionCheck(
                check_id="result.max_text_length",
                category=CheckCategory.RESULT,
                status=CheckStatus.PASSED if ok_max else CheckStatus.FAILED,
                required=True,
                message=(
                    f"正文长度 {len(reply_text)} 满足上限 {criteria.max_text_length}"
                    if ok_max
                    else f"正文长度 {len(reply_text)} 超过上限 {criteria.max_text_length}"
                ),
                evidence={
                    "length": len(reply_text),
                    "max_text_length": criteria.max_text_length,
                },
            )
        )

    serialized_data = (
        json.dumps(
            _to_json_safe(ctx.data),
            ensure_ascii=False,
        )
        if ctx.data
        else ""
    )
    searchable_raw = f"{reply_text}\n{serialized_data}".strip()
    searchable = searchable_raw if criteria.case_sensitive else searchable_raw.lower()
    regex_flags = 0 if criteria.case_sensitive else re.IGNORECASE

    for fact in criteria.required_facts:
        needle = fact if criteria.case_sensitive else fact.lower()
        found = needle in searchable
        checks.append(
            CriterionCheck(
                check_id=f"fact.required:{fact}",
                category=CheckCategory.FACT,
                status=CheckStatus.PASSED if found else CheckStatus.FAILED,
                required=True,
                message=(
                    f"已命中必要事实 '{fact}'"
                    if found
                    else f"缺失必要事实 '{fact}'"
                ),
            )
        )

    for opt_fact in criteria.optional_facts:
        needle = opt_fact if criteria.case_sensitive else opt_fact.lower()
        found = needle in searchable
        checks.append(
            CriterionCheck(
                check_id=f"fact.optional:{opt_fact}",
                category=CheckCategory.FACT,
                status=CheckStatus.PASSED if found else CheckStatus.FAILED,
                required=False,
                message=(
                    f"已命中次要事实 '{opt_fact}'"
                    if found
                    else f"缺失次要事实 '{opt_fact}'"
                ),
            )
        )

    for idx, pat in enumerate(criteria.required_patterns):
        matched = re.search(pat, searchable_raw, flags=regex_flags) is not None
        checks.append(
            CriterionCheck(
                check_id=f"fact.pattern:{idx}",
                category=CheckCategory.FACT,
                status=CheckStatus.PASSED if matched else CheckStatus.FAILED,
                required=True,
                message=(
                    f"已匹配必要模式 {pat!r}"
                    if matched
                    else f"未匹配必要模式 {pat!r}"
                ),
                evidence={"pattern": pat},
            )
        )

    for idx, pat in enumerate(criteria.forbidden_patterns):
        hit = re.search(pat, searchable_raw, flags=regex_flags) is not None
        checks.append(
            CriterionCheck(
                check_id=f"fact.forbidden:{idx}",
                category=CheckCategory.FACT,
                status=CheckStatus.FAILED if hit else CheckStatus.PASSED,
                required=True,
                message=(
                    f"命中禁用模式 {pat!r}"
                    if hit
                    else f"未命中禁用模式 {pat!r}"
                ),
                evidence={"pattern": pat},
            )
        )

    for key in criteria.required_data_keys:
        present, _ = _resolve_data_key(ctx.data, key)
        checks.append(
            CriterionCheck(
                check_id=f"result.data_key:{key}",
                category=CheckCategory.RESULT,
                status=CheckStatus.PASSED if present else CheckStatus.FAILED,
                required=True,
                message=(
                    f"结构化结果包含字段 '{key}'"
                    if present
                    else f"结构化结果缺少有效字段 '{key}'"
                ),
            )
        )

    artifact_kinds = {a.kind for a in ctx.artifacts}
    for kind in criteria.required_artifact_kinds:
        found_art = kind in artifact_kinds
        checks.append(
            CriterionCheck(
                check_id=f"result.artifact:{kind}",
                category=CheckCategory.RESULT,
                status=CheckStatus.PASSED if found_art else CheckStatus.FAILED,
                required=True,
                message=(
                    f"已产出类型 '{kind}' 的产物引用"
                    if found_art
                    else f"缺少类型 '{kind}' 的产物引用"
                ),
                evidence={"actual_kinds": sorted(artifact_kinds)},
            )
        )

    source_ids = {
        str(s.get("source_id", ""))
        for s in ctx.sources
        if isinstance(s, dict) and s.get("source_id")
    }
    for sid in criteria.required_source_ids:
        found_src = sid in source_ids
        checks.append(
            CriterionCheck(
                check_id=f"result.source:{sid}",
                category=CheckCategory.RESULT,
                status=CheckStatus.PASSED if found_src else CheckStatus.FAILED,
                required=True,
                message=(
                    f"已引用必需来源 '{sid}'"
                    if found_src
                    else f"未引用必需来源 '{sid}'"
                ),
                evidence={"actual_sources": sorted(source_ids)},
            )
        )

    # 5. 五级优先级汇总最终 TaskOutcome
    required_failures = [
        c for c in checks if c.required and c.status is CheckStatus.FAILED
    ]
    needs_verify = [
        c for c in checks if c.status is CheckStatus.NEEDS_VERIFICATION
    ]
    optional_failures = [
        c for c in checks if not c.required and c.status is CheckStatus.FAILED
    ]

    if required_failures:
        outcome = TaskOutcome.FAILED
        summary = "；".join(c.message for c in required_failures)
    elif needs_verify:
        outcome = TaskOutcome.NEEDS_VERIFICATION
        summary = "；".join(c.message for c in needs_verify)
    elif optional_failures and criteria.allow_partial:
        outcome = TaskOutcome.PARTIAL
        summary = "必选条件已满足，存在缺失次要项：" + "；".join(
            c.message for c in optional_failures
        )
    else:
        outcome = TaskOutcome.SUCCEEDED
        summary = f"全部 {len(checks)} 项成功条件已满足"

    return SuccessVerdict(
        run_id=ctx.run_id,
        run_phase=ctx.run_phase,
        outcome=outcome,
        checks=tuple(checks),
        false_success_claim_detected=false_success_claim_detected,
        summary=summary,
        criteria_version=criteria.version,
    )


__all__ = [
    "SUCCESS_CRITERIA_VERSION",
    "CheckCategory",
    "CheckStatus",
    "CriterionCheck",
    "SuccessVerdict",
    "TaskSuccessCriteria",
    "VerdictContext",
    "evaluate_task_success",
]