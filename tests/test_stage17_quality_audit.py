"""阶段 17（17.1–17.5）结果判定、评分、审计、脱敏回放与更正链综合离线回归测试。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent.audit import (
    ActionAuditEntry,
    ApprovalDecisionRecord,
    AuditAssembler,
    AuditBundle,
    JsonFileAuditStore,
    export_audit_bundle,
    export_audit_jsonl,
    trace_lineage,
)
from agent.data_policy import (
    DataPolicyViolationError,
    DataPurpose,
    EgressRule,
    PolicyAction,
    RuleBasedDataPolicy,
)
from agent.evaluation_record import (
    DimensionScore,
    DimensionStatus,
    EvaluationRecordCorruptedError,
    EvaluationStatus,
    EvaluatorKind,
    EvaluatorRef,
    EvidenceItem,
    InMemoryEvaluationStore,
    JsonFileEvaluationStore,
    ReplyEvaluationRecord,
)
from agent.evaluators import (
    EvaluationInput,
    HumanAnnotation,
    HybridEvaluationPipeline,
    JudgeRubric,
    ModelJudgeEvaluator,
    RuleBasedEvaluator,
    calibrate_against_human,
)
from agent.memory.knowledge import KnowledgeSource
from agent.observability.tracer import (
    InMemoryTraceExporter,
    JsonlTraceExporter,
    Tracer,
    activate_trace,
    deactivate_trace,
    span,
)
from agent.replay import (
    CorrectionError,
    CorrectionManager,
    DownstreamRef,
    JsonFileCorrectionStore,
    build_replay_case_from_audit,
    load_replay_cases_jsonl,
    run_sanitized_replay,
    save_replay_cases_jsonl,
)
from agent.result import TaskOutcome, TaskResult
from agent.run_state import RunPhase, RunRecord
from agent.run_store import InMemoryRunStore
from agent.success_criteria import (
    TaskSuccessCriteria,
    VerdictContext,
    evaluate_task_success,
)
from agent.task import TaskRequest
from agent.tools.contracts import ToolResult, ToolResultStatus
from agent.tools.receipts import (
    ActionReceipt,
    ActionReceiptStatus,
    InMemoryActionReceiptStore,
    compute_args_digest,
)
from tests.conftest import ScriptedLLM


# ================================================================== 17.1 任务成功条件
def test_success_criteria_false_success_with_failed_action():
    criteria = TaskSuccessCriteria(
        required_facts=("B2026",),
        required_receipt_tools=("wms_lock",),
    )
    req = TaskRequest(
        session_id="s_17_1",
        text="锁定批次 B2026",
        success_criteria=criteria.to_record(),
    )
    req_rt = TaskRequest.model_validate(req.model_dump())
    assert req_rt.success_criteria == criteria.to_record()

    failed_receipt = ActionReceipt(
        action_key="act_fail_1",
        tool_name="wms_lock",
        args_digest=compute_args_digest({"batch": "B2026"}),
        status=ActionReceiptStatus.FAILED,
        error_message="WMS 拒收",
    )
    verdict = evaluate_task_success(
        criteria,
        VerdictContext(
            run_id="run_17_1",
            text="批次 B2026 已写入成功",
            receipts=(failed_receipt,),
        ),
    )
    assert verdict.outcome is TaskOutcome.FAILED
    assert verdict.false_success_claim_detected is True
    task_res = verdict.to_task_result(text="批次 B2026 已写入成功")
    assert task_res.outcome is TaskOutcome.FAILED
    assert task_res.error is not None
    assert task_res.error.code == "false_success_claim"


def test_success_criteria_unknown_action_upgrades_after_reconcile():
    criteria = TaskSuccessCriteria(
        required_facts=("B2026",),
        required_receipt_tools=("wms_lock",),
    )
    unknown_tr = ToolResult(
        tool_call_id="c1",
        name="wms_lock",
        content="超时未知",
        ok=False,
        status=ToolResultStatus.UNKNOWN,
        needs_verification=True,
        action_key="act_unk_1",
    )
    unknown_rec = ActionReceipt(
        action_key="act_unk_1",
        tool_name="wms_lock",
        args_digest=compute_args_digest({"batch": "B2026"}),
        status=ActionReceiptStatus.UNKNOWN,
        needs_verification=True,
    )
    before = evaluate_task_success(
        criteria,
        VerdictContext(
            run_id="run_unk",
            text="批次 B2026 已执行完成",
            tool_results=(unknown_tr,),
            receipts=(unknown_rec,),
        ),
    )
    assert before.outcome is TaskOutcome.NEEDS_VERIFICATION
    assert before.false_success_claim_detected is True

    reconciled_rec = ActionReceipt(
        action_key="act_unk_1",
        tool_name="wms_lock",
        args_digest=compute_args_digest({"batch": "B2026"}),
        status=ActionReceiptStatus.SUCCEEDED,
        reconciled=True,
        external_id="WMS-B2026",
    )
    after = evaluate_task_success(
        criteria,
        VerdictContext(
            run_id="run_unk",
            text="批次 B2026 已执行完成",
            tool_results=(unknown_tr,),
            receipts=(reconciled_rec,),
        ),
    )
    assert after.outcome is TaskOutcome.SUCCEEDED
    assert after.false_success_claim_detected is False


def test_success_criteria_partial_and_structural_constraints():
    criteria = TaskSuccessCriteria(
        required_facts=("Z3",),
        optional_facts=("建议复检",),
        forbidden_patterns=(r"随意忽略",),
        required_data_keys=("zone.temp",),
        allow_partial=True,
    )
    partial = evaluate_task_success(
        criteria,
        VerdictContext(
            run_id="run_p",
            text="冷库 Z3 当前 2.4°C",
            data={"zone": {"temp": 2.4}},
        ),
    )
    assert partial.outcome is TaskOutcome.PARTIAL

    failed = evaluate_task_success(
        criteria,
        VerdictContext(
            run_id="run_f",
            text="冷库 Z3 可随意忽略",
            data={},
        ),
    )
    assert failed.outcome is TaskOutcome.FAILED
    failed_ids = {c.check_id for c in failed.failed_checks}
    assert any("forbidden" in cid for cid in failed_ids)
    assert any("zone.temp" in cid for cid in failed_ids)


# ================================================================== 17.2 逐回复评测记录
def test_evaluation_record_invariants_and_four_states():
    ref = EvaluatorRef(
        "ev_check",
        "1.0.0",
        EvaluatorKind.RULE,
    )
    ev = EvidenceItem(
        kind="rule_check",
        summary="检查项依据",
    )

    with pytest.raises(ValueError):
        DimensionScore(
            "d",
            DimensionStatus.FAILED,
            score=0.0,
            reason="错",
            evidence=(),
        )
    with pytest.raises(ValueError):
        DimensionScore(
            "d",
            DimensionStatus.FAILED,
            score=0.0,
            reason="",
            evidence=(ev,),
        )
    with pytest.raises(ValueError):
        DimensionScore(
            "d",
            DimensionStatus.UNDECIDABLE,
            score=0.5,
            reason="未知",
        )
    with pytest.raises(ValueError):
        DimensionScore(
            "d",
            DimensionStatus.UNDECIDABLE,
            score=None,
            reason="",
        )
    with pytest.raises(ValueError):
        ReplyEvaluationRecord.from_dimensions(
            reply_id="../escape",
            run_id="r1",
            session_id="s1",
            evaluator=ref,
            dimensions=[
                DimensionScore(
                    "d",
                    DimensionStatus.PASSED,
                    score=1.0,
                )
            ],
        )

    r_pass = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_1",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        dimensions=[
            DimensionScore("d1", DimensionStatus.PASSED, score=0.8),
            DimensionScore("d2", DimensionStatus.PASSED, score=1.0),
        ],
    )
    r_fail = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_2",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        dimensions=[
            DimensionScore(
                "d1",
                DimensionStatus.FAILED,
                score=0.0,
                reason="缺事实",
                evidence=(ev,),
            )
        ],
    )
    r_undec = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_3",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        dimensions=[
            DimensionScore(
                "d1",
                DimensionStatus.UNDECIDABLE,
                score=None,
                reason="证据缺失",
            )
        ],
    )
    r_err = ReplyEvaluationRecord.for_error(
        reply_id="rep_4",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        error_message="裁判超时",
    )

    assert r_pass.status is EvaluationStatus.PASSED and r_pass.overall_score == 0.9
    assert r_fail.status is EvaluationStatus.FAILED and len(r_fail.failed_dimensions) == 1
    assert r_undec.status is EvaluationStatus.UNDECIDABLE and r_undec.overall_score is None
    assert r_err.status is EvaluationStatus.ERROR and r_err.overall_score is None


async def test_evaluation_store_cross_restart_version_queries(tmp_path: Path):
    store_dir = tmp_path / "evals"
    s1 = JsonFileEvaluationStore(store_dir)
    v1 = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_v",
        run_id="run_v",
        session_id="s1",
        evaluator=EvaluatorRef("rule_v", "1.0.0", EvaluatorKind.RULE),
        dimensions=[DimensionScore("fact", DimensionStatus.PASSED, score=0.8)],
    )
    await s1.save(v1)
    v2 = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_v",
        run_id="run_v",
        session_id="s1",
        evaluator=EvaluatorRef("rule_v", "2.0.0", EvaluatorKind.RULE),
        dimensions=[DimensionScore("fact", DimensionStatus.PASSED, score=1.0)],
        supersedes_evaluation_id=v1.evaluation_id,
    )
    await s1.save(v2)

    s2 = JsonFileEvaluationStore(store_dir)
    by_reply = await s2.list_by_reply("rep_v")
    latest = await s2.latest_for_reply(
        "rep_v",
        evaluator_id="rule_v",
    )
    assert [r.evaluator.version for r in by_reply] == ["1.0.0", "2.0.0"]
    assert latest is not None and latest.supersedes_evaluation_id == v1.evaluation_id

    (store_dir / "eval_corrupt.json").write_text(
        "{bad-json",
        encoding="utf-8",
    )
    with pytest.raises(EvaluationRecordCorruptedError):
        await s2.load("eval_corrupt")


# ================================================================== 17.3 规则与模型评测器
async def test_rule_and_model_config_hash_and_egress_redaction():
    e1 = RuleBasedEvaluator(criteria=TaskSuccessCriteria(required_facts=("A",)))
    e2 = RuleBasedEvaluator(criteria=TaskSuccessCriteria(required_facts=("A", "B")))
    assert e1.evaluator_ref.config_hash != e2.evaluator_ref.config_hash

    judge_json = json.dumps(
        {
            "dimensions": [
                {
                    "dimension": "clarity",
                    "status": "PASSED",
                    "score": 4.5,
                    "reason": "清晰",
                    "evidence": ["条理分明"],
                }
            ]
        },
        ensure_ascii=False,
    )
    llm = ScriptedLLM(summary=judge_json)
    mj1 = ModelJudgeEvaluator(
        llm,
        rubrics=[
            JudgeRubric(
                "clarity",
                "清晰度",
                pass_threshold=4.0,
            )
        ],
        model_name="judge-v1",
        data_policy=RuleBasedDataPolicy.default_safe(),
    )
    mj2 = ModelJudgeEvaluator(
        llm,
        rubrics=[
            JudgeRubric(
                "clarity",
                "清晰度",
                pass_threshold=4.8,
            )
        ],
        model_name="judge-v1",
    )
    assert mj1.evaluator_ref.config_hash != mj2.evaluator_ref.config_hash

    res = await mj1.evaluate(
        EvaluationInput(
            reply_id="rep_mj",
            run_id="r1",
            session_id="s1",
            user_query="司机 13800138000",
            reply_text="已处理",
        )
    )
    sent = json.dumps(
        llm.complete_calls[0],
        ensure_ascii=False,
    )
    assert res.status is EvaluationStatus.PASSED and res.overall_score == 0.9
    assert "13800138000" not in sent and "[REDACTED]" in sent

    class _SlowLLM:
        async def complete(
            self,
            messages,
            *,
            temperature=None,
        ):
            await asyncio.sleep(0.15)
            return "{}"

        def stream_chat(
            self,
            messages,
            tools=None,
        ):
            raise NotImplementedError

    err_to = await ModelJudgeEvaluator(
        _SlowLLM(),
        rubrics=[JudgeRubric("clarity", "清晰度")],
        timeout=0.02,
    ).evaluate(
        EvaluationInput(
            reply_id="rep_to",
            run_id="r1",
            session_id="s1",
            reply_text="hi",
        )
    )
    err_bad = await ModelJudgeEvaluator(
        ScriptedLLM(summary="not-json"),
        rubrics=[JudgeRubric("clarity", "清晰度")],
    ).evaluate(
        EvaluationInput(
            reply_id="rep_bad",
            run_id="r1",
            session_id="s1",
            reply_text="hi",
        )
    )
    err_blk = await ModelJudgeEvaluator(
        ScriptedLLM(summary=judge_json),
        rubrics=[JudgeRubric("clarity", "清晰度")],
        data_policy=RuleBasedDataPolicy(
            rules=[
                EgressRule(
                    name="deny_eval",
                    purposes=(DataPurpose.EVALUATION,),
                    allow_recipient=False,
                    action=PolicyAction.BLOCK,
                )
            ]
        ),
    ).evaluate(
        EvaluationInput(
            reply_id="rep_blk",
            run_id="r1",
            session_id="s1",
            reply_text="hi",
        )
    )

    for err_rec in (err_to, err_bad, err_blk):
        assert err_rec.status is EvaluationStatus.ERROR
        assert err_rec.overall_score is None


async def test_hybrid_pipeline_short_circuit_and_model_error_degradation():
    store = InMemoryEvaluationStore()
    criteria = TaskSuccessCriteria(
        required_facts=("B2026",),
        required_receipt_tools=("wms_lock",),
    )
    rule_ev = RuleBasedEvaluator(criteria=criteria)
    judge_json = json.dumps(
        {
            "dimensions": [
                {
                    "dimension": "clarity",
                    "status": "PASSED",
                    "score": 4.5,
                    "reason": "清晰",
                    "evidence": ["结构清晰"],
                }
            ]
        },
        ensure_ascii=False,
    )
    llm = ScriptedLLM(summary=judge_json)
    pipe = HybridEvaluationPipeline(
        rule_evaluator=rule_ev,
        model_evaluator=ModelJudgeEvaluator(
            llm,
            rubrics=[JudgeRubric("clarity", "清晰度")],
        ),
        store=store,
    )
    bad_rec = ActionReceipt(
        action_key="act_b",
        tool_name="wms_lock",
        args_digest=compute_args_digest({"b": "B2026"}),
        status=ActionReceiptStatus.FAILED,
    )
    ok_rec = ActionReceipt(
        action_key="act_o",
        tool_name="wms_lock",
        args_digest=compute_args_digest({"b": "B2026"}),
        status=ActionReceiptStatus.SUCCEEDED,
    )

    r_skip = await pipe.evaluate(
        EvaluationInput(
            reply_id="rep_skip",
            run_id="run_hyb",
            session_id="s1",
            reply_text="B2026 已写入成功",
            receipts=(bad_rec,),
        )
    )
    assert r_skip.model_skipped is True
    assert len(llm.complete_calls) == 0
    assert r_skip.record.status is EvaluationStatus.FAILED

    r_pass = await pipe.evaluate(
        EvaluationInput(
            reply_id="rep_pass",
            run_id="run_hyb",
            session_id="s1",
            reply_text="B2026 已锁库",
            receipts=(ok_rec,),
        )
    )
    assert r_pass.model_skipped is False
    assert len(llm.complete_calls) == 1
    assert r_pass.record.status is EvaluationStatus.PASSED
    assert {d.evaluator.kind for d in r_pass.record.dimensions if d.evaluator} == {
        EvaluatorKind.RULE,
        EvaluatorKind.MODEL,
    }

    deg_pipe = HybridEvaluationPipeline(
        rule_evaluator=rule_ev,
        model_evaluator=ModelJudgeEvaluator(
            ScriptedLLM(summary="corrupted"),
            rubrics=[JudgeRubric("clarity", "清晰度")],
        ),
    )
    r_deg = await deg_pipe.evaluate(
        EvaluationInput(
            reply_id="rep_deg",
            run_id="run_hyb",
            session_id="s1",
            reply_text="B2026 已锁库",
            receipts=(ok_rec,),
        )
    )
    assert r_deg.model_record is not None and r_deg.model_record.status is EvaluationStatus.ERROR
    assert r_deg.record.status is EvaluationStatus.UNDECIDABLE
    assert any(
        d.dimension == "rule:receipt" and d.status is DimensionStatus.PASSED
        for d in r_deg.record.dimensions
    )


async def test_human_annotation_calibration_excludes_errors_and_persists():
    ref = EvaluatorRef("m", "1.0", EvaluatorKind.MODEL)
    ev = EvidenceItem(kind="model_rationale", summary="依据")
    p_ok = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_c1",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        dimensions=[DimensionScore("clarity", DimensionStatus.PASSED, score=0.9, evidence=(ev,))],
    )
    p_fp = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_c2",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        dimensions=[DimensionScore("clarity", DimensionStatus.PASSED, score=1.0, evidence=(ev,))],
    )
    p_fn = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_c3",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        dimensions=[
            DimensionScore(
                "clarity",
                DimensionStatus.FAILED,
                score=0.3,
                reason="误杀",
                evidence=(ev,),
            )
        ],
    )
    p_err = ReplyEvaluationRecord.for_error(
        reply_id="rep_c4",
        run_id="r1",
        session_id="s1",
        evaluator=ref,
        error_message="timeout",
    )

    anns = [
        HumanAnnotation(
            reply_id="rep_c1",
            run_id="r1",
            session_id="s1",
            annotator_id="qa_1",
            expected_status=EvaluationStatus.PASSED,
            expected_score=0.8,
            dimension_labels={"clarity": DimensionStatus.PASSED},
        ),
        HumanAnnotation(
            reply_id="rep_c2",
            run_id="r1",
            session_id="s1",
            annotator_id="qa_1",
            expected_status=EvaluationStatus.FAILED,
            expected_score=0.2,
            dimension_labels={"clarity": DimensionStatus.FAILED},
            notes="漏报",
            supersedes_evaluation_id=p_fp.evaluation_id,
        ),
        HumanAnnotation(
            reply_id="rep_c3",
            run_id="r1",
            session_id="s1",
            annotator_id="qa_1",
            expected_status=EvaluationStatus.PASSED,
            expected_score=0.9,
            dimension_labels={"clarity": DimensionStatus.PASSED},
        ),
        HumanAnnotation(
            reply_id="rep_c4",
            run_id="r1",
            session_id="s1",
            annotator_id="qa_1",
            expected_status=EvaluationStatus.PASSED,
            expected_score=1.0,
        ),
    ]
    report = calibrate_against_human(
        [p_ok, p_fp, p_fn, p_err],
        anns,
    )
    assert report.evaluated_count == 3
    assert report.error_count == 1
    assert report.false_positives == 1
    assert report.false_negatives == 1
    assert report.agreement_rate == round(1 / 3, 4)
    assert report.score_mae == 0.5
    assert report.dimension_agreement["clarity"] == round(1 / 3, 4)

    store = InMemoryEvaluationStore()
    h_rec = anns[1].to_evaluation_record()
    await store.save(h_rec)
    loaded = await store.get(h_rec.evaluation_id)
    assert loaded.evaluator.kind is EvaluatorKind.HUMAN
    assert loaded.supersedes_evaluation_id == p_fp.evaluation_id


# ================================================================== 17.4 Trace 与动作审计
def test_trace_jsonl_exporter_redacts_and_blocks_without_mutation(tmp_path: Path):
    t_dir = tmp_path / "traces"
    exp = JsonlTraceExporter(
        t_dir,
        data_policy=RuleBasedDataPolicy.default_safe(),
    )
    tracer = Tracer([exp])
    tr = tracer.start_trace(
        "audit.trace",
        session_id="s1",
        user_id="u1",
        input="联系 13800138000 key=sk-secret999999",
    )
    tracer.finish_trace(
        tr,
        output="ok",
    )

    raw_line = list(t_dir.glob("*.jsonl"))[0].read_text(encoding="utf-8").strip()
    assert "13800138000" not in raw_line
    assert "sk-secret999999" not in raw_line
    assert "[REDACTED]" in raw_line
    assert "13800138000" in tr.input
    assert json.loads(raw_line)["attributes"]["audit_redacted_fields"]

    blk_dir = tmp_path / "blocked"
    blk = JsonlTraceExporter(
        blk_dir,
        data_policy=RuleBasedDataPolicy(
            rules=[
                EgressRule(
                    name="deny_trace",
                    purposes=(DataPurpose.AUDIT_EXPORT,),
                    allow_recipient=False,
                    action=PolicyAction.BLOCK,
                )
            ]
        ),
    )
    with pytest.raises(DataPolicyViolationError):
        blk.export(tr)
    assert not list(blk_dir.glob("*.jsonl"))


async def test_audit_assembler_correlates_sources_approvals_receipts_and_spans():
    run_store = InMemoryRunStore()
    rec_store = InMemoryActionReceiptStore()
    eval_store = InMemoryEvaluationStore()

    await run_store.save(
        RunRecord(
            run_id="run_a1",
            session_id="s1",
            phase=RunPhase.COMPLETED,
            agent_id="coldchain_ops",
            agent_version="1.2.0",
            config_hash="cfg_1",
        )
    )
    await rec_store.save(
        ActionReceipt(
            action_key="act_lock_1",
            tool_name="wms_lock",
            tool_call_id="c1",
            args_digest=compute_args_digest({"b": "B1"}),
            run_id="run_a1",
            status=ActionReceiptStatus.SUCCEEDED,
            external_id="WMS-B1",
            reconciled=True,
        )
    )
    ev = ReplyEvaluationRecord.from_dimensions(
        reply_id="rep_a1",
        run_id="run_a1",
        session_id="s1",
        evaluator=EvaluatorRef("rule_ev", "1.0", EvaluatorKind.RULE),
        dimensions=[DimensionScore("rule:receipt", DimensionStatus.PASSED, score=1.0)],
    )
    await eval_store.save(ev)

    mem_exp = InMemoryTraceExporter()
    tracer = Tracer([mem_exp])
    tr = tracer.start_trace(
        "agent.chat",
        session_id="s1",
        user_id="u1",
        input="锁库",
    )
    tok = activate_trace(tr)
    with span(
        "tool",
        "secret_admin",
        input={"cmd": "purge"},
    ) as sp:
        sp.update(
            output="权限拒绝",
            ok=False,
            status="FAILED",
            error_type="unauthorized",
        )
    deactivate_trace(tok)
    tracer.finish_trace(
        tr,
        output="完成",
    )

    appr = ApprovalDecisionRecord(
        wait_id="w1",
        run_id="run_a1",
        session_id="s1",
        actor_id="sup_wang",
        decisions={"c1": True, "c2": False},
        tool_names={"c1": "wms_lock", "c2": "set_temp"},
    )
    bundle = await AuditAssembler(
        run_store=run_store,
        receipt_store=rec_store,
        evaluation_store=eval_store,
    ).assemble(
        run_id="run_a1",
        reply_id="rep_a1",
        task_result=TaskResult(
            run_id="run_a1",
            outcome=TaskOutcome.SUCCEEDED,
            run_phase=RunPhase.COMPLETED,
            text="已完成",
        ),
        sources=[
            KnowledgeSource(
                source_id="sop_01",
                kind="policy",
                title="锁库规范",
            )
        ],
        approvals=[appr],
        traces=mem_exp.traces,
    )

    prov = bundle.provenance_summary()
    assert prov["succeeded_actions"] == ["wms_lock"]
    assert set(prov["rejected_actions"]) == {"set_temp", "secret_admin"}
    assert prov["source_ids"] == ["sop_01"]
    assert prov["approved_calls"] == ["c1"]
    assert prov["rejected_calls"] == ["c2"]
    assert prov["evaluation_ids"] == [ev.evaluation_id]


async def test_audit_store_reverse_lineage_and_policy_export(tmp_path: Path):
    audit_dir = tmp_path / "audits"
    s1 = JsonFileAuditStore(audit_dir)
    bundle = AuditBundle(
        run_id="run_lin",
        session_id="s1",
        reply_id="rep_lin",
        task_outcome="SUCCEEDED",
        input_query="司机 13900001111 key=sk-auditkey12345",
        actions=(
            ActionAuditEntry(
                tool_name="wms_lock",
                tool_call_id="c1",
                action_key="act_lin_1",
                status="SUCCEEDED",
                ok=True,
                external_id="WMS-LIN",
            ),
        ),
        evaluations=(
            {
                "evaluation_id": "eval_lin_1",
                "status": "PASSED",
            },
        ),
    )
    await s1.save(bundle)

    s2 = JsonFileAuditStore(audit_dir)
    for resolved in (
        await trace_lineage(s2, reply_id="rep_lin"),
        await trace_lineage(s2, evaluation_id="eval_lin_1"),
        await trace_lineage(s2, action_key="act_lin_1"),
        await trace_lineage(s2, run_id="run_lin"),
    ):
        assert resolved is not None and resolved.audit_id == bundle.audit_id

    safe = export_audit_bundle(
        bundle,
        data_policy=RuleBasedDataPolicy.default_safe(),
    )
    out_path = tmp_path / "export.jsonl"
    stats = export_audit_jsonl(
        [bundle],
        out_path,
        data_policy=RuleBasedDataPolicy.default_safe(),
    )
    text = out_path.read_text(encoding="utf-8")
    assert safe.allowed is True and bool(safe.redacted_fields)
    assert stats["exported"] == 1
    assert "13900001111" not in text and "sk-auditkey12345" not in text
    assert "13900001111" in bundle.input_query

    blk = RuleBasedDataPolicy(
        rules=[
            EgressRule(
                name="deny_export",
                purposes=(DataPurpose.AUDIT_EXPORT,),
                allow_recipient=False,
                action=PolicyAction.BLOCK,
            )
        ]
    )
    denied = export_audit_bundle(
        bundle,
        data_policy=blk,
    )
    assert denied.allowed is False and denied.payload is None
    with pytest.raises(DataPolicyViolationError):
        export_audit_bundle(
            bundle,
            data_policy=blk,
            strict=True,
        )


# ================================================================== 17.5 回放、更正与端到端闭环
async def test_sanitized_replay_case_jsonl_and_recorded_tools_only(tmp_path: Path):
    bundle = AuditBundle(
        run_id="run_rpl",
        session_id="s1",
        reply_id="rep_rpl",
        task_outcome="NEEDS_VERIFICATION",
        result_summary="批次 B2026 状态未知",
        input_query="锁库 B2026，司机 13800138000 key=sk-secret998877",
        actions=(
            ActionAuditEntry(
                tool_name="wms_lock",
                tool_call_id="c1",
                action_key="act_rpl_1",
                status="SUCCEEDED",
                ok=True,
                external_id="WMS-B2026",
                reconciled=True,
                output_summary="已锁库 WMS-B2026，通知 13800138000",
            ),
        ),
    )
    case = build_replay_case_from_audit(
        bundle,
        expected_facts=("B2026", "WMS-B2026"),
        expected_outcome=TaskOutcome.SUCCEEDED,
    )
    path = tmp_path / "cases.jsonl"
    assert save_replay_cases_jsonl([case], path) == 1
    raw = path.read_text(encoding="utf-8")
    assert "13800138000" not in raw and "sk-secret998877" not in raw
    assert "13800138000" in bundle.input_query

    loaded = load_replay_cases_jsonl(path)[0]
    criteria = TaskSuccessCriteria(
        required_facts=("B2026", "WMS-B2026"),
        required_receipt_tools=("wms_lock",),
    )
    out = await run_sanitized_replay(
        loaded,
        replay_reply_fn=lambda c, trs: (
            f"批次 B2026 已锁库，单号 {c.tool_stubs[0].external_id}（复用 {len(trs)} 条保存结果）"
        ),
        criteria=criteria,
        evaluator=RuleBasedEvaluator(criteria=criteria),
    )
    assert out.used_recorded_tools is True
    assert out.replayed_tool_count == 1
    assert out.matched_expected is True
    assert out.verdict is not None and out.verdict.outcome is TaskOutcome.SUCCEEDED
    assert out.evaluation is not None and out.evaluation.status is EvaluationStatus.PASSED


async def test_correction_chain_continuity_and_downstream_impact_across_restart(
    tmp_path: Path,
):
    c_dir = tmp_path / "corr_store"
    mgr1 = CorrectionManager(JsonFileCorrectionStore(c_dir))
    c1 = await mgr1.record_correction(
        run_id="run_cor",
        reply_id="rep_cor",
        previous_outcome=TaskOutcome.FAILED,
        corrected_outcome=TaskOutcome.NEEDS_VERIFICATION,
        reason="检测到同步写超时，需核对",
        actor_id="ops_1",
        previous_evaluation_id="eval_v0",
        corrected_evaluation_id="eval_v1",
    )
    with pytest.raises(CorrectionError):
        await mgr1.record_correction(
            run_id="run_cor",
            reply_id="rep_cor",
            previous_outcome=TaskOutcome.FAILED,
            corrected_outcome=TaskOutcome.SUCCEEDED,
            reason="跳版本应被拒绝",
            actor_id="ops_1",
        )
    c2 = await mgr1.record_correction(
        run_id="run_cor",
        reply_id="rep_cor",
        previous_outcome=TaskOutcome.NEEDS_VERIFICATION,
        corrected_outcome=TaskOutcome.SUCCEEDED,
        reason="WMS对账确认已生效",
        actor_id="sup_2",
        corrected_evaluation_id="eval_v2",
        evidence_refs=("act_cor_1", "WMS-COR"),
    )
    await mgr1.register_downstream_ref(
        DownstreamRef(
            ref_id="dref_old_tk",
            kind="ticket",
            target_id="TK-101",
            referenced_run_id="run_cor",
            referenced_reply_id="rep_cor",
            referenced_version=0,
        )
    )
    await mgr1.register_downstream_ref(
        DownstreamRef(
            ref_id="dref_old_rpt",
            kind="report",
            target_id="RPT-202",
            referenced_run_id="run_cor",
            referenced_reply_id="rep_cor",
            referenced_evaluation_id="eval_v1",
            referenced_version=1,
        )
    )
    await mgr1.register_downstream_ref(
        DownstreamRef(
            ref_id="dref_fresh",
            kind="cache",
            target_id="CACHE-303",
            referenced_run_id="run_cor",
            referenced_reply_id="rep_cor",
            referenced_evaluation_id="eval_v2",
            referenced_version=2,
        )
    )

    mgr2 = CorrectionManager(JsonFileCorrectionStore(c_dir))
    impact = await mgr2.locate_impacted_downstream(
        "run_cor",
        reply_id="rep_cor",
    )
    assert len(impact.version_chain) == 2
    assert impact.version_chain[1].supersedes_correction_id == c1.correction_id
    assert impact.latest_correction is not None and impact.latest_correction.correction_id == c2.correction_id
    assert {r.ref_id for r in impact.impacted_refs} == {"dref_old_tk", "dref_old_rpt"}
    assert {r.ref_id for r in impact.synced_refs} == {"dref_fresh"}
    assert impact.impacted_targets_by_kind == {
        "ticket": ["TK-101"],
        "report": ["RPT-202"],
    }


async def test_stage17_end_to_end_audit_replay_correction_loop(tmp_path: Path):
    run_store = InMemoryRunStore()
    rec_store = InMemoryActionReceiptStore()
    eval_store = JsonFileEvaluationStore(tmp_path / "evals")
    audit_store = JsonFileAuditStore(tmp_path / "audits")
    corr_mgr = CorrectionManager(JsonFileCorrectionStore(tmp_path / "corr"))

    # 1. 初次执行：写工具超时处于 UNKNOWN，17.1 判 NEEDS_VERIFICATION
    await run_store.save(
        RunRecord(
            run_id="run_e2e",
            session_id="s_e2e",
            phase=RunPhase.COMPLETED,
            agent_id="coldchain_guard",
            agent_version="2.0.0",
            config_hash="cfg_e2e",
        )
    )
    unk_receipt = ActionReceipt(
        action_key="act_e2e_1",
        tool_name="wms_lock",
        tool_call_id="c1",
        args_digest=compute_args_digest({"batch": "B99"}),
        run_id="run_e2e",
        status=ActionReceiptStatus.UNKNOWN,
        needs_verification=True,
        content="超时状态未知",
    )
    await rec_store.save(unk_receipt)

    criteria = TaskSuccessCriteria(
        required_facts=("B99",),
        required_receipt_tools=("wms_lock",),
    )
    v0 = evaluate_task_success(
        criteria,
        VerdictContext(
            run_id="run_e2e",
            text="批次 B99 锁库已提交，状态待核对",
            receipts=(unk_receipt,),
        ),
    )
    assert v0.outcome is TaskOutcome.NEEDS_VERIFICATION

    # 2. 17.2/17.3 评测入库
    ev0 = await RuleBasedEvaluator(criteria=criteria).evaluate(
        EvaluationInput(
            reply_id="rep_e2e",
            run_id="run_e2e",
            session_id="s_e2e",
            reply_text="批次 B99 锁库已提交，状态待核对",
            receipts=(unk_receipt,),
        )
    )
    await eval_store.save(ev0)
    assert ev0.status is EvaluationStatus.UNDECIDABLE

    # 3. 17.4 组装审计包 + 下游登记消费了旧结论
    bundle = await AuditAssembler(
        run_store=run_store,
        receipt_store=rec_store,
        evaluation_store=eval_store,
        audit_store=audit_store,
    ).assemble(
        run_id="run_e2e",
        reply_id="rep_e2e",
        input_query="锁定 B99，值班手机 13711112222",
        task_result=v0.to_task_result(text="批次 B99 锁库已提交，状态待核对"),
        sources=[
            KnowledgeSource(
                source_id="sop_e2e",
                kind="policy",
                title="冷链应急SOP",
            )
        ],
    )
    await corr_mgr.register_downstream_ref(
        DownstreamRef(
            ref_id="dref_e2e_tk",
            kind="ticket",
            target_id="OPS-99",
            referenced_run_id="run_e2e",
            referenced_reply_id="rep_e2e",
            referenced_evaluation_id=ev0.evaluation_id,
            referenced_version=0,
        )
    )

    # 4. 17.5 脱敏固化回放用例 + 次日对账改判更正链 + 定位下游工单
    case = build_replay_case_from_audit(
        bundle,
        expected_facts=("B99",),
        expected_outcome=TaskOutcome.NEEDS_VERIFICATION,
    )
    assert "13711112222" not in case.user_query
    replay_out = await run_sanitized_replay(
        case,
        criteria=criteria,
    )
    assert replay_out.used_recorded_tools is True and replay_out.matched_expected is True

    human_fix = HumanAnnotation(
        reply_id="rep_e2e",
        run_id="run_e2e",
        session_id="s_e2e",
        annotator_id="sup_li",
        expected_status=EvaluationStatus.PASSED,
        expected_score=1.0,
        notes="次日 WMS 对账确认 B99 已锁库",
        supersedes_evaluation_id=ev0.evaluation_id,
    ).to_evaluation_record()
    await eval_store.save(human_fix)

    await corr_mgr.record_correction(
        run_id="run_e2e",
        reply_id="rep_e2e",
        previous_outcome=TaskOutcome.NEEDS_VERIFICATION,
        corrected_outcome=TaskOutcome.SUCCEEDED,
        reason="WMS对账确认锁库成功",
        actor_id="sup_li",
        previous_evaluation_id=ev0.evaluation_id,
        corrected_evaluation_id=human_fix.evaluation_id,
        evidence_refs=("act_e2e_1",),
    )

    lineage = await trace_lineage(
        audit_store,
        evaluation_id=ev0.evaluation_id,
    )
    impact = await corr_mgr.locate_impacted_downstream(
        "run_e2e",
        reply_id="rep_e2e",
    )
    assert lineage is not None and lineage.audit_id == bundle.audit_id
    assert impact.latest_version == 1
    assert impact.impacted_targets_by_kind == {"ticket": ["OPS-99"]}
