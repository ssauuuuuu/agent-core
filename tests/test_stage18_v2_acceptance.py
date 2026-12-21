"""阶段 18.5 V2.0 综合验收测试套：覆盖《V2.0 综合验收矩阵》全部六类通用形态、扩展点与跨入口协同。"""
from __future__ import annotations

import asyncio
import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from agent import (
    AgentClient,
    AgentSpec,
    RunPhase,
    TaskOutcome,
    TaskRequest,
)
from agent.audit import (
    ApprovalDecisionRecord,
    AuditAssembler,
    JsonFileAuditStore,
    trace_lineage,
)
from agent.config import Config
from agent.evaluation_record import (
    DimensionScore,
    DimensionStatus,
    EvaluationStatus,
    EvaluatorKind,
    EvaluatorRef,
    EvidenceItem,
    InMemoryEvaluationStore,
    JsonFileEvaluationStore,
    ReplyEvaluationRecord,
)
from agent.evaluators import EvaluationInput, RuleBasedEvaluator
from agent.execution_policy import RetryPolicy, TransientToolError
from agent.factory import build_agent, build_agent_from_spec
from agent.hooks import BaseExtension, HookContext, HookDecision, HookStage
from agent.memory import InMemorySessionStore, JsonFileSessionStore
from agent.observability.tracer import InMemoryTraceExporter
from agent.run_store import InMemoryRunStore, JsonFileRunStore
from agent.run_wait import WaitMismatchError, WaitRecord
from agent.success_criteria import TaskSuccessCriteria
from agent.tools import (
    ActionReceiptStatus,
    JsonFileActionReceiptStore,
    RiskLevel,
    RuleBasedToolPolicy,
    ToolContext,
    ToolRegistry,
    build_action_key,
)
from app.main import create_app
from main import handle_command
from tests.conftest import ScriptedLLM, tool_call


class _SensorReading(BaseModel):
    zone: str
    temp_c: float
    status: str


class _SharedHookTracker(BaseExtension):
    """跨两个 Agent 复用的共享生命周期扩展点。"""

    name = "v2_acceptance_tracker"
    priority = 10

    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    async def before_task(self, ctx: HookContext) -> HookDecision:
        self.records.append((ctx.agent_id or "default", HookStage.BEFORE_TASK.value))
        return HookDecision.allow()

    async def after_task(self, ctx: HookContext) -> HookDecision:
        self.records.append((ctx.agent_id or "default", HookStage.AFTER_TASK.value))
        return HookDecision.allow()


class _AltCustomEvaluator:
    """可替换的自定义评测器，验证评测器按 ReplyEvaluator 契约热替换。"""

    def __init__(self, version: str = "2.0.0") -> None:
        self._ref = EvaluatorRef(
            evaluator_id="alt_custom_eval",
            version=version,
            kind=EvaluatorKind.RULE,
            config_hash="cfg_alt_v2",
        )

    @property
    def evaluator_ref(self) -> EvaluatorRef:
        return self._ref

    async def evaluate(self, item: EvaluationInput) -> ReplyEvaluationRecord:
        ok = bool(item.reply_text.strip())
        dim = DimensionScore(
            dimension="non_empty",
            status=DimensionStatus.PASSED if ok else DimensionStatus.FAILED,
            score=1.0 if ok else 0.0,
            reason="回复非空" if ok else "回复为空",
            evidence=(EvidenceItem(kind="rule_check", summary="长度检查"),),
            evaluator=self._ref,
        )
        return ReplyEvaluationRecord.from_dimensions(
            reply_id=item.reply_id,
            run_id=item.run_id,
            session_id=item.session_id,
            evaluator=self._ref,
            dimensions=(dim,),
            trace_id=item.trace_id,
            agent_id=item.agent_id,
            agent_version=item.agent_version,
            config_hash=item.config_hash,
        )


# ================================================================== 形态 1：纯模型回答
@pytest.mark.asyncio
async def test_v2_form1_pure_model_answer(tmp_path: Path):
    """形态 1：独立运行、明确 TaskResult 与可关联的持久化评测记录。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    llm = ScriptedLLM(
        [
            "冷链冷冻库标准温控区间为 -18℃ 以下。",
            "普通常温存放即可。",
        ]
    )
    eval_store = JsonFileEvaluationStore(tmp_path / "evaluations")
    evaluator = RuleBasedEvaluator(
        criteria=TaskSuccessCriteria(required_facts=("-18℃",)),
    )
    client = AgentClient.from_config(
        cfg,
        llm=llm,
        evaluator=evaluator,
        evaluation_store=eval_store,
    )

    h1 = await client.submit(
        TaskRequest(
            session_id="s_form1",
            text="冷冻库标准温度是多少？",
        )
    )
    h2 = await client.submit(
        TaskRequest(
            session_id="s_form1",
            text="再回答一次冷冻库温度？",
        )
    )

    assert h1.run_id != h2.run_id
    v1 = await h1.status()
    v2 = await h2.status()
    assert v1.phase is RunPhase.COMPLETED and v2.phase is RunPhase.COMPLETED
    assert v1.result is not None and v1.result.outcome is TaskOutcome.SUCCEEDED
    assert v2.result is not None and v2.result.outcome is TaskOutcome.SUCCEEDED

    evals1 = await eval_store.list_by_run(h1.run_id)
    evals2 = await eval_store.list_by_run(h2.run_id)
    assert len(evals1) == 1 and evals1[0].status is EvaluationStatus.PASSED
    assert evals1[0].overall_score == 1.0
    assert evals1[0].reply_id == v1.reply_id
    assert len(evals2) == 1 and evals2[0].status is EvaluationStatus.FAILED
    assert any(d.status is DimensionStatus.FAILED for d in evals2[0].dimensions)


# ================================================================== 形态 2：只读工具任务
@pytest.mark.asyncio
async def test_v2_form2_readonly_tool_validation_retry_and_trace(tmp_path: Path):
    """形态 2：工具入参/出参校验、临时故障有限重试恢复，且 Trace 可完整追溯。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    reg = ToolRegistry()
    attempts = {"count": 0}

    @reg.tool(
        risk_level=RiskLevel.READ_ONLY,
        output_model=_SensorReading,
    )
    async def read_cold_sensor(
        zone: str,
        ctx: ToolContext,
    ) -> dict[str, Any]:
        """读取冷库实时传感器温度。"""
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TransientToolError("传感器网关短暂 503 抖动")
        return {
            "zone": zone,
            "temp_c": -19.5,
            "status": "normal",
        }

    trace_exporter = InMemoryTraceExporter()
    llm = ScriptedLLM(
        [
            # 第 1 步故意缺参触发入参校验自愈
            [tool_call("read_cold_sensor", {}, "tc_bad")],
            # 第 2 步修正参数，首次抛 TransientToolError 后由 RetryPolicy 自动重试成功
            [tool_call("read_cold_sensor", {"zone": "B2"}, "tc_ok")],
            "B2 冷库传感器实测 -19.5℃，状态正常。",
        ]
    )
    agent = build_agent(
        cfg,
        llm=llm,
        registry=reg,
        exporters=[trace_exporter],
        retry_policy=RetryPolicy(
            max_retries=2,
            base_delay=0.005,
            read_only_only=True,
        ),
    )
    client = AgentClient(agent)

    handle = await client.submit(
        TaskRequest(
            session_id="s_form2",
            text="查 B2 冷库实时温度",
        )
    )
    view = await handle.status()

    assert view.phase is RunPhase.COMPLETED
    assert view.result is not None and view.result.outcome is TaskOutcome.SUCCEEDED
    assert "-19.5℃" in view.result.text
    assert attempts["count"] == 2
    assert len(view.trace_ids) == 1
    assert len(trace_exporter.traces) >= 1
    matched_trace = next(
        t for t in trace_exporter.traces if t.trace_id == view.trace_ids[0]
    )
    tool_spans = [s for s in matched_trace.to_dict()["spans"] if s["kind"] == "tool"]
    assert any(
        s["name"] == "read_cold_sensor" and s["status"] == "ok"
        for s in tool_spans
    )


# ================================================================== 形态 3：补充输入后继续
@pytest.mark.asyncio
async def test_v2_form3_user_input_wait_resume_same_run_and_reuse_steps(tmp_path: Path):
    """形态 3：等待与恢复关联同一 run_id，跨重启保留并复用已完成步骤不重复执行。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    reg = ToolRegistry()
    step1_calls = {"count": 0}

    @reg.tool(risk_level=RiskLevel.READ_ONLY)
    async def fetch_zone_meta(
        zone: str,
        ctx: ToolContext,
    ) -> str:
        """读取冷库基础档案。"""
        step1_calls["count"] += 1
        return json.dumps({"zone": zone, "limit_c": -18.0})

    # 进程 1：执行第 1 步工具并把该运行挂起等待补输入
    ag1 = build_agent(
        cfg,
        llm=ScriptedLLM(
            [
                [tool_call("fetch_zone_meta", {"zone": "C1"}, "tc_meta")],
                "已获取 C1 档案，请补充现场实测温度。",
            ]
        ),
        registry=reg,
    )
    sdk1 = AgentClient(ag1)
    h1 = await sdk1.submit(
        TaskRequest(
            session_id="s_form3",
            text="核查 C1 冷库档案",
        )
    )
    assert step1_calls["count"] == 1

    # 模拟该 run 进入等待补输入（保持同一 run_id 与已有 checkpoint）
    rec = await ag1.run_store.get(h1.run_id)
    rec.phase = RunPhase.RUNNING
    rec.finished_at = None
    rec.result = None
    rec.checkpoint = {"step": 2, "completed_tools": ["fetch_zone_meta"]}
    await ag1.run_store.save(rec)
    await ag1.run_wait.suspend(
        h1.run_id,
        WaitRecord.for_user_input(
            "请补充现场温度计读数",
            required_fields=["temp_c"],
        ),
    )

    # 进程 2（模拟重启）：全新 Agent 与 AgentClient 读取同一持久化 run_id
    ag2 = build_agent(
        cfg,
        llm=ScriptedLLM(["已结合 C1 档案与补录温度 -19.2℃，判定合格。"]),
        registry=reg,
    )
    sdk2 = AgentClient(ag2)
    restarted_handle = await sdk2.get_handle(h1.run_id)
    assert (await restarted_handle.status()).phase is RunPhase.WAITING

    # 缺必填字段应明确拒绝，不破坏等待态
    with pytest.raises(WaitMismatchError):
        await restarted_handle.resume(input_data={})

    resumed = await restarted_handle.resume(input_data={"temp_c": -19.2})
    final_view = await resumed.status()
    assert final_view.run_id == h1.run_id
    assert final_view.phase is RunPhase.COMPLETED
    assert final_view.result is not None and final_view.result.outcome is TaskOutcome.SUCCEEDED
    assert step1_calls["count"] == 1  # 已完成步骤未重复调用
    assert len(final_view.trace_ids) >= 2


# ================================================================== 形态 4：审批后模拟写入
@pytest.mark.asyncio
async def test_v2_form4_approval_simulated_write_auth_audit_and_idempotency(
    tmp_path: Path,
):
    """形态 4：审批恢复权限一致、批准与拒绝均可审计，且重复执行保持一次可见写入。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
        api_keys=["v2-secret"],
    )
    reg = ToolRegistry()
    visible_writes: list[dict[str, Any]] = []

    @reg.tool(
        risk_level=RiskLevel.HIGH_RISK,
        supports_idempotency=True,
    )
    async def apply_cold_setpoint(
        zone: str,
        target_c: float,
        ctx: ToolContext,
    ) -> str:
        """模拟写入冷库目标设定温度。"""
        entry = {"zone": zone, "target_c": target_c, "actor": ctx.user_id}
        visible_writes.append(entry)
        return json.dumps({"applied": True, "seq": len(visible_writes), **entry})

    policy = RuleBasedToolPolicy(
        required_permissions_by_tool={"apply_cold_setpoint": {"warehouse:write"}},
    )
    receipt_store = JsonFileActionReceiptStore(tmp_path / "receipts")
    audit_store = JsonFileAuditStore(tmp_path / "audits")

    # 4A：恢复时权限被撤销 -> 与首次授权一致拒绝执行
    ag_rev = build_agent(
        cfg,
        llm=ScriptedLLM(
            [
                [tool_call("apply_cold_setpoint", {"zone": "A1", "target_c": -18}, "tc_rev")],
                "权限已被撤销，未执行写入。",
            ]
        ),
        registry=reg,
        policy=policy,
        receipt_store=receipt_store,
    )
    app_rev = create_app(agent=ag_rev, config=cfg, client=AgentClient(ag_rev))
    h_ok = {"X-API-Key": "v2-secret", "X-User-Id": "op_a", "X-Permissions": "warehouse:write"}
    h_no = {"X-API-Key": "v2-secret", "X-User-Id": "op_a", "X-Permissions": ""}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_rev), base_url="http://test") as c:
        r_sub = await c.post("/v2/runs", json={"session_id": "s_rev", "text": "调 A1 到 -18"}, headers=h_ok)
        rid_rev = r_sub.json()["run_id"]
        assert r_sub.json()["phase"] == "WAITING"
        r_res = await c.post(f"/v2/runs/{rid_rev}/resume", json={"approve": True}, headers=h_no)
        assert r_res.status_code == 200
        assert len(visible_writes) == 0

    # 4B：拒绝审批可审计
    ag_rej = build_agent(
        cfg,
        llm=ScriptedLLM(
            [
                [tool_call("apply_cold_setpoint", {"zone": "A1", "target_c": -25}, "tc_rej")],
                "已按拒绝决定取消调温。",
            ]
        ),
        registry=reg,
        policy=policy,
        receipt_store=receipt_store,
    )
    sdk_rej = AgentClient(ag_rej)
    ctx_ok = ToolContext(user_id="op_a", permissions=frozenset({"warehouse:write"}))
    h_rej = await sdk_rej.submit(
        TaskRequest(session_id="s_rej", text="把 A1 降到 -25"),
        tool_ctx=ctx_ok,
    )
    w_rej = (await h_rej.status()).wait
    assert w_rej is not None
    await h_rej.resume(approve=False, tool_ctx=ctx_ok)
    assert len(visible_writes) == 0

    assembler_rej = AuditAssembler(
        run_store=ag_rej.run_store,
        receipt_store=receipt_store,
        audit_store=audit_store,
    )
    bundle_rej = await assembler_rej.assemble(
        run_id=h_rej.run_id,
        session_id="s_rej",
        approvals=[
            ApprovalDecisionRecord(
                wait_id=w_rej.wait_id,
                run_id=h_rej.run_id,
                session_id="s_rej",
                actor_id="supervisor_1",
                decisions={"tc_rej": False},
                reason="温度过低风险",
                tool_names={"tc_rej": "apply_cold_setpoint"},
            )
        ],
    )
    assert any(
        a.status == "REJECTED" and a.approval_decision is False
        for a in bundle_rej.actions
    )

    # 4C：批准后执行一次可见写入 + 重复请求复用回执保持 1 次写入 + 审计可反向溯源
    ag_app = build_agent(
        cfg,
        llm=ScriptedLLM(
            [
                [tool_call("apply_cold_setpoint", {"zone": "A1", "target_c": -18}, "tc_app")],
                "A1 已调整至 -18℃。",
            ]
        ),
        registry=reg,
        policy=policy,
        receipt_store=receipt_store,
    )
    sdk_app = AgentClient(ag_app)
    h_app = await sdk_app.submit(
        TaskRequest(session_id="s_app", text="将 A1 设为 -18"),
        tool_ctx=ctx_ok,
    )
    w_app = (await h_app.status()).wait
    assert w_app is not None
    await h_app.resume(approve=True, tool_ctx=ctx_ok)
    assert len(visible_writes) == 1

    # 模拟重复投递同一审批动作（即便换了新 tool_call_id，仍命中同一 action_key 防重回执）
    dup_ctx = ToolContext(
        session_id="s_app",
        user_id="op_a",
        run_id=h_app.run_id,
        permissions=frozenset({"warehouse:write"}),
    )
    dup_results = await ag_app.executor.execute_batch(
        [tool_call("apply_cold_setpoint", {"zone": "A1", "target_c": -18}, "tc_app_dup_retry")],
        dup_ctx,
    )
    assert len(dup_results) == 1
    assert dup_results[0].ok is True and dup_results[0].replayed is True
    assert len(visible_writes) == 1  # 仍保持唯一一次可见写入

    receipts = await receipt_store.list_by_run(h_app.run_id)
    assert len(receipts) == 1 and receipts[0].status is ActionReceiptStatus.SUCCEEDED
    expected_key = build_action_key(
        run_id=h_app.run_id,
        session_id="s_app",
        tool_name="apply_cold_setpoint",
        arguments={"zone": "A1", "target_c": -18.0},
    )
    assert receipts[0].action_key == expected_key
    assert dup_results[0].action_key == expected_key

    assembler_app = AuditAssembler(
        run_store=ag_app.run_store,
        receipt_store=receipt_store,
        audit_store=audit_store,
    )
    bundle_app = await assembler_app.assemble(
        run_id=h_app.run_id,
        session_id="s_app",
        approvals=[
            ApprovalDecisionRecord(
                wait_id=w_app.wait_id,
                run_id=h_app.run_id,
                session_id="s_app",
                actor_id="supervisor_1",
                decisions={"tc_app": True},
                tool_names={"tc_app": "apply_cold_setpoint"},
            )
        ],
    )
    found = await trace_lineage(
        audit_store,
        action_key=expected_key,
    )
    assert found is not None and found.audit_id == bundle_app.audit_id
    assert any(
        a.action_key == expected_key and a.approval_decision is True
        for a in found.actions
    )


# ================================================================== 形态 5：外部异步结果
@pytest.mark.asyncio
async def test_v2_form5_external_signal_query_deadline_and_cancel(tmp_path: Path):
    """形态 5：外部信号按标识恢复、支持状态查询、超期截止与等待/执行中取消。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    reg = ToolRegistry()
    bg_entered = asyncio.Event()

    @reg.tool(risk_level=RiskLevel.READ_ONLY)
    async def slow_check(
        tag: str,
        ctx: ToolContext,
    ) -> str:
        """模拟慢外部查询。"""
        if tag == "bg":
            bg_entered.set()
        await asyncio.sleep(0.5)
        return "done"

    llm = ScriptedLLM(
        [
            "收到外部冷链检测放行回执，批次已放行。",
            [tool_call("slow_check", {"tag": "dl"}, "tc_slow_dl")],
            [tool_call("slow_check", {"tag": "bg"}, "tc_slow_cancel")],
        ]
    )
    ag = build_agent(cfg, llm=llm, registry=reg)
    sdk = AgentClient(ag)
    app = create_app(agent=ag, config=cfg, client=sdk)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        # 5A：外部信号挂起 -> 状态查询 -> 错 key 拒收 409 -> 正确 key 恢复 COMPLETED
        rec_sig = await ag.run_lifecycle.create_run(
            session_id="s_form5",
            run_id="run_ext_sig",
        )
        await ag.run_lifecycle.start(rec_sig.run_id)
        await ag.run_wait.suspend(
            rec_sig.run_id,
            WaitRecord.for_external_signal(
                "erp_release_99",
                prompt="等待 ERP 质检放行回执",
            ),
        )
        g_wait = await c.get("/v2/runs/run_ext_sig")
        assert g_wait.status_code == 200 and g_wait.json()["phase"] == "WAITING"

        bad_sig = await c.post(
            "/v2/runs/run_ext_sig/signal",
            json={"signal_key": "wrong_key", "signal_data": {}},
        )
        assert bad_sig.status_code == 409

        ok_sig = await c.post(
            "/v2/runs/run_ext_sig/signal",
            json={"signal_key": "erp_release_99", "signal_data": {"released": True}},
        )
        assert ok_sig.status_code == 200 and ok_sig.json()["phase"] == "COMPLETED"

        # 5B：等待态取消 -> CANCELLED
        rec_w_cancel = await ag.run_lifecycle.create_run(
            session_id="s_form5",
            run_id="run_ext_cancel",
        )
        await ag.run_lifecycle.start(rec_w_cancel.run_id)
        await ag.run_wait.suspend(
            rec_w_cancel.run_id,
            WaitRecord.for_external_signal("wms_ack_01"),
        )
        c_wait = await c.post(
            "/v2/runs/run_ext_cancel/cancel",
            json={"reason": "erp_timeout_cancelled"},
        )
        assert c_wait.status_code == 200 and c_wait.json()["phase"] == "CANCELLED"

    # 5C：截止时间触发 deadline_exceeded
    h_dl = await sdk.submit(
        TaskRequest(session_id="s_form5_dl", text="执行慢查"),
        deadline_at=time.time() + 0.05,
    )
    v_dl = await h_dl.status()
    assert v_dl.phase is RunPhase.FAILED
    assert v_dl.result is not None and v_dl.result.error is not None
    assert "deadline" in v_dl.result.error.code

    # 5D：后台执行中取消 -> CANCELLED
    h_bg = await sdk.submit(
        TaskRequest(session_id="s_form5_bg", text="后台慢查"),
        background=True,
    )
    await asyncio.wait_for(
        bg_entered.wait(),
        timeout=2.0,
    )
    v_bg_cancelled = await h_bg.cancel(reason="operator_abort")
    assert v_bg_cancelled.phase is RunPhase.CANCELLED


# ================================================================== 形态 6：第二个 Agent 与替换组件
@pytest.mark.asyncio
async def test_v2_form6_second_agent_and_swappable_components(tmp_path: Path):
    """形态 6：双 Agent 共用执行内核与扩展点，且模型、工具、存储与评测器均按契约可替换。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    shared_hook = _SharedHookTracker()

    # 两个不同 AgentSpec 声明
    spec_inspector = AgentSpec(
        agent_id="cold_inspector",
        version="1.0.0",
        system_prompt="你是只读冷链巡检助手。",
        max_risk_level=RiskLevel.READ_ONLY,
    )
    spec_operator = AgentSpec(
        agent_id="cold_operator",
        version="2.1.0",
        system_prompt="你是冷链调度运维助手。",
        max_risk_level=RiskLevel.WRITE,
    )

    # 替换组合 A：内存存储 + 只读工具 + 规则评测器 + ScriptedLLM A
    reg_a = ToolRegistry()

    @reg_a.tool(risk_level=RiskLevel.READ_ONLY)
    async def ping_sensor(ctx: ToolContext) -> str:
        """检查传感器心跳。"""
        return "alive"

    ev_store_a = InMemoryEvaluationStore()
    eval_a = RuleBasedEvaluator(
        criteria=TaskSuccessCriteria(required_facts=("正常",)),
    )
    client_a = AgentClient.from_spec(
        cfg,
        spec_inspector,
        llm=ScriptedLLM([[tool_call("ping_sensor", {}, "p1")], "巡检正常。"]),
        registry=reg_a,
        store=InMemorySessionStore(),
        run_store=InMemoryRunStore(),
        hooks=[shared_hook],
        evaluator=eval_a,
        evaluation_store=ev_store_a,
    )

    # 替换组合 B：本地文件存储 + 写入工具 + 自定义评测器 v2 + ScriptedLLM B
    reg_b = ToolRegistry()

    @reg_b.tool(risk_level=RiskLevel.WRITE)
    async def log_shift_note(note: str, ctx: ToolContext) -> str:
        """写入交班记录。"""
        return f"logged:{note}"

    ev_store_b = JsonFileEvaluationStore(tmp_path / "eval_b")
    eval_b = _AltCustomEvaluator(version="2.0.0")
    client_b = AgentClient.from_spec(
        cfg,
        spec_operator,
        llm=ScriptedLLM([[tool_call("log_shift_note", {"note": "夜班交接"}, "n1")], "已完成夜班交接记录。"]),
        registry=reg_b,
        store=JsonFileSessionStore(tmp_path / "sess_b"),
        run_store=JsonFileRunStore(tmp_path / "runs_b"),
        hooks=[shared_hook],
        evaluator=eval_b,
        evaluation_store=ev_store_b,
    )

    ha = await client_a.submit(TaskRequest(session_id="sa", text="检查心跳"))
    hb = await client_b.submit(TaskRequest(session_id="sb", text="记录交班"))
    va = await ha.status()
    vb = await hb.status()

    # 共享内核且各自保存独立配置版本与不同评测器来源
    assert va.agent_id == "cold_inspector" and va.agent_version == "1.0.0"
    assert vb.agent_id == "cold_operator" and vb.agent_version == "2.1.0"
    assert va.config_hash != vb.config_hash
    assert va.result is not None and va.result.outcome is TaskOutcome.SUCCEEDED
    assert vb.result is not None and vb.result.outcome is TaskOutcome.SUCCEEDED
    assert va.evaluations[0]["evaluator"]["evaluator_id"] == "rule_evaluator"
    assert vb.evaluations[0]["evaluator"]["evaluator_id"] == "alt_custom_eval"
    # 同一共享扩展点被两个 Agent 复用触发
    assert ("cold_inspector", "before_task") in shared_hook.records
    assert ("cold_inspector", "after_task") in shared_hook.records
    assert ("cold_operator", "before_task") in shared_hook.records
    assert ("cold_operator", "after_task") in shared_hook.records


# ================================================================== 跨入口协同：HTTP + CLI
@pytest.mark.asyncio
async def test_v2_cross_entry_http_and_cli_shared_run_state(tmp_path: Path):
    """跨入口验收：HTTP 提交挂起运行 -> CLI 查询并审批恢复 -> HTTP 读取最终结果与评分。"""
    cfg = Config(
        api_key="k",
        base_url="http://test",
        model="m",
        data_dir=tmp_path,
    )
    llm = ScriptedLLM(
        [
            [tool_call("write_workspace_file", {"filename": "v2_done.md", "content": "V2.0 PASS"}, "cw_v2")],
            "已写入 v2_done.md，内容为 V2.0 PASS。",
        ]
    )
    ev_store = JsonFileEvaluationStore(tmp_path / "evaluations")
    evaluator = RuleBasedEvaluator(
        criteria=TaskSuccessCriteria(required_facts=("V2.0 PASS",)),
    )
    ag = build_agent(cfg, llm=llm)
    sdk = AgentClient(
        ag,
        evaluator=evaluator,
        evaluation_store=ev_store,
    )
    app = create_app(agent=ag, config=cfg, client=sdk)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        sub = await c.post(
            "/v2/runs",
            json={"session_id": "s_cross", "text": "写入验收文件"},
        )
        assert sub.status_code == 200
        run_id = sub.json()["run_id"]
        assert sub.json()["phase"] == "WAITING"

        # CLI 查询并审批恢复同一 run_id
        cli_buf = io.StringIO()
        with redirect_stdout(cli_buf):
            await handle_command("/runs", sdk, "s_cross", cfg.traces_dir)
            await handle_command(f"/approve {run_id} y", sdk, "s_cross", cfg.traces_dir)
        assert "wait=APPROVAL" in cli_buf.getvalue()

        # HTTP 读取最终结构化结果与评测分
        res = await c.get(f"/v2/runs/{run_id}/result")
        assert res.status_code == 200 and res.json()["outcome"] == "SUCCEEDED"
        view = (await c.get(f"/v2/runs/{run_id}")).json()
        assert view["phase"] == "COMPLETED"
        assert len(view["evaluations"]) == 1
        assert view["evaluations"][0]["status"] == "PASSED"
        assert (cfg.workspace_dir / "v2_done.md").read_text(encoding="utf-8") == "V2.0 PASS"
