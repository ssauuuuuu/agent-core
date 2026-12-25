"""阶段 21（21.1–21.4）长任务规划、待办检查点与技能包渐进加载综合离线回归测试。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent.engine.core import Agent
from agent.engine.events import DONE, PLAN_UPDATED
from agent.execution_policy import RunBudget
from agent.memory import InMemorySessionStore, MemoryManager
from agent.memory.window import ContextWindowBuilder
from agent.planning import (
    Plan,
    PlanEvidenceRequiredError,
    PlanExecutor,
    PlannerStep,
    TodoEvidence,
    TodoItem,
    TodoStatus,
    ToolTodoRunner,
    load_plan_from_checkpoint,
    save_plan_to_checkpoint,
)
from agent.result import TaskOutcome
from agent.run_store import InMemoryRunStore, JsonFileRunStore
from agent.skills import (
    ProgressiveSkillManager,
    SkillCatalog,
    SkillPack,
    SkillVersionConflictError,
)
from agent.tools import (
    ActionReceiptStatus,
    JsonFileActionReceiptStore,
    RiskLevel,
    ToolContext,
    ToolErrorCategory,
    ToolExecutor,
    ToolRegistry,
)
from agent.workflow import Workflow, WorkflowRunner
from tests.conftest import ScriptedLLM, tool_call


async def test_plan_evidence_gate_and_checkpoint_roundtrip(tmp_path: Path):
    plan = Plan(
        goal="多步核验任务",
        require_evidence_for_done=True,
        items=[
            TodoItem(todo_id="t1", title="采集数据", tool_name="collect"),
            TodoItem(todo_id="t2", title="输出报告", depends_on=("t1",)),
        ],
    )
    with pytest.raises(PlanEvidenceRequiredError):
        plan.mark_status("t1", TodoStatus.DONE)

    plan.mark_status(
        "t1",
        TodoStatus.DONE,
        evidence=[TodoEvidence(kind="tool_result", ref_id="tc_1", summary="ok")],
        output_summary="已采集",
    )
    assert plan.next_runnable() is not None and plan.next_runnable().todo_id == "t2"

    run_store = JsonFileRunStore(tmp_path / "runs")
    from agent.run_state import RunRecord

    rec = RunRecord(run_id="run_chk", session_id="s_chk")
    save_plan_to_checkpoint(rec, plan)
    await run_store.save(rec)
    loaded = load_plan_from_checkpoint(await run_store.load("run_chk"))  # type: ignore[arg-type]
    assert loaded is not None and loaded.get("t1").status is TodoStatus.DONE  # type: ignore[union-attr]


async def test_ten_step_long_task_replan_approval_restart_and_no_double_write(
    tmp_path: Path,
):
    """V2.5 验收矩阵第 3 项：10+ 步长任务持久化、遇错受限重规划、审批挂起跨重启续跑跳过已完成项不双写。"""
    executed_steps: list[str] = []
    write_counter = {"count": 0}
    reg = ToolRegistry()

    @reg.tool(risk_level=RiskLevel.READ_ONLY)
    def step_check(idx: int) -> str:
        """执行第 idx 步检查。"""
        executed_steps.append(f"check_{idx}")
        return f"ok_{idx}"

    @reg.tool(risk_level=RiskLevel.READ_ONLY)
    def faulty_step() -> str:
        """模拟第 6 步远端故障。"""
        executed_steps.append("faulty_step")
        raise RuntimeError("remote_step_failed")

    @reg.tool(risk_level=RiskLevel.READ_ONLY)
    def fallback_step() -> str:
        """替代步骤。"""
        executed_steps.append("fallback_step")
        return "fallback_ok"

    @reg.tool(risk_level=RiskLevel.HIGH_RISK)
    def commit_payout(order_id: str) -> str:
        """高危写入赔付。"""
        write_counter["count"] += 1
        executed_steps.append(f"commit_{order_id}")
        return f"paid_{order_id}"

    class _LongPlanGen:
        def __init__(self) -> None:
            self.created = 0
            self.replanned = 0

        def create_plan(self, goal: str, context: dict[str, Any]) -> Plan:
            self.created += 1
            items: list[TodoItem] = []
            # 11 步长任务：step_1..step_5 → step_6(失败触发重规划) → step_7..step_9 → step_10(高危挂起) → step_11
            for i in range(1, 6):
                deps = (f"s{i-1}",) if i > 1 else ()
                items.append(
                    TodoItem(todo_id=f"s{i}", title=f"检查项{i}", tool_name="step_check", tool_args={"idx": i}, depends_on=deps)
                )
            items.append(TodoItem(todo_id="s6", title="故障核验", tool_name="faulty_step", depends_on=("s5",)))
            for i in range(7, 10):
                items.append(
                    TodoItem(todo_id=f"s{i}", title=f"检查项{i}", tool_name="step_check", tool_args={"idx": i}, depends_on=(f"s{i-1}",))
                )
            items.append(TodoItem(todo_id="s10", title="高危下发赔付", tool_name="commit_payout", tool_args={"order_id": "ORD-10"}, depends_on=("s9",)))
            items.append(TodoItem(todo_id="s11", title="最终归档", tool_name="step_check", tool_args={"idx": 11}, depends_on=("s10",)))
            return Plan(goal=goal, items=items)

        def replan(self, plan: Plan, failed_item: TodoItem, error_message: str, observations: dict[str, Any]):
            self.replanned += 1
            return [
                TodoItem(todo_id="s6_alt", title="替代核验", tool_name="fallback_step", depends_on=("s5",)),
                TodoItem(todo_id="s7", title="检查项7", tool_name="step_check", tool_args={"idx": 7}, depends_on=("s6_alt",)),
                TodoItem(todo_id="s8", title="检查项8", tool_name="step_check", tool_args={"idx": 8}, depends_on=("s7",)),
                TodoItem(todo_id="s9", title="检查项9", tool_name="step_check", tool_args={"idx": 9}, depends_on=("s8",)),
                TodoItem(todo_id="s10", title="高危下发赔付", tool_name="commit_payout", tool_args={"order_id": "ORD-10"}, depends_on=("s9",)),
                TodoItem(todo_id="s11", title="最终归档", tool_name="step_check", tool_args={"idx": 11}, depends_on=("s10",)),
            ]

    run_dir = tmp_path / "runs"
    receipt_dir = tmp_path / "receipts"
    emitted_events: list[str] = []
    gen = _LongPlanGen()
    executor = ToolExecutor(reg, receipt_store=JsonFileActionReceiptStore(receipt_dir))

    pexec = PlanExecutor(
        gen,
        ToolTodoRunner(executor),
        run_store=JsonFileRunStore(run_dir),
        direct_handler=lambda g, c: f"direct:{g}",
        max_replans=2,
        on_event=lambda ev: emitted_events.append(ev.type),
    )

    # 轻任务直通：0 次规划调用
    quick = await pexec.execute("你好")
    assert quick.bypassed_planning is True and quick.planning_calls == 0 and gen.created == 0

    # 长任务执行：前 5 步完成 → s6 失败触发重规划 v2 → s6_alt/s7/s8/s9 完成 → s10 审批挂起
    paused = await pexec.execute("请分步执行 11 步冷链理赔核查并下发高危赔付", session_id="s_long")
    assert paused.wait_record is not None
    assert paused.plan is not None and paused.plan.version == 2
    assert paused.replan_count == 1
    assert write_counter["count"] == 0
    assert PLAN_UPDATED in emitted_events
    assert executed_steps == [
        "check_1", "check_2", "check_3", "check_4", "check_5",
        "faulty_step", "fallback_step",
        "check_7", "check_8", "check_9",
    ]

    # 模拟进程重启：全新 PlanExecutor 读取磁盘 RunStore 恢复，跳过已完成 9 步，仅执行 s10 & s11！
    pexec_restarted = PlanExecutor(
        _LongPlanGen(),
        ToolTodoRunner(ToolExecutor(reg, receipt_store=JsonFileActionReceiptStore(receipt_dir))),
        run_store=JsonFileRunStore(run_dir),
    )
    done_res = await pexec_restarted.resume(paused.run_id, approved=True)
    assert done_res.task_result.outcome is TaskOutcome.SUCCEEDED
    assert write_counter["count"] == 1
    assert executed_steps == [
        "check_1", "check_2", "check_3", "check_4", "check_5",
        "faulty_step", "fallback_step",
        "check_7", "check_8", "check_9",
        "commit_ORD-10", "check_11",
    ]

    # 审计检查点包含计划版本演进历史与全部证据
    saved_run = await JsonFileRunStore(run_dir).load(paused.run_id)
    assert saved_run is not None
    final_plan = load_plan_from_checkpoint(saved_run)
    assert final_plan is not None and final_plan.version == 2 and len(final_plan.revisions) == 1
    assert final_plan.get("s10") is not None and any(
        ev.kind == "action_receipt" for ev in final_plan.get("s10").evidence  # type: ignore[union-attr]
    )
    receipts = await JsonFileActionReceiptStore(receipt_dir).list_by_run(paused.run_id)
    assert len(receipts) == 1 and receipts[0].status is ActionReceiptStatus.SUCCEEDED


async def test_replan_limit_budget_enforcement_and_workflow_planner_step():
    reg = ToolRegistry()

    @reg.tool(risk_level=RiskLevel.READ_ONLY)
    def always_fail() -> str:
        """必定失败的工具。"""
        raise RuntimeError("boom")

    class _AlwaysFailGen:
        def __init__(self) -> None:
            self.n = 0

        def create_plan(self, goal: str, context: dict[str, Any]) -> Plan:
            return Plan(goal=goal, items=[TodoItem(todo_id="f0", title="失败", tool_name="always_fail")])

        def replan(self, plan: Plan, failed_item: TodoItem, error_message: str, observations: dict[str, Any]):
            self.n += 1
            return [TodoItem(todo_id=f"f{self.n}", title=f"重试{self.n}", tool_name="always_fail")]

    pexec = PlanExecutor(
        _AlwaysFailGen(),
        ToolTodoRunner(ToolExecutor(reg)),
        max_replans=2,
        default_budget=RunBudget(max_tool_calls=10),
    )
    res = await pexec.execute("分步排查必定失败的流程")
    assert res.task_result.outcome is TaskOutcome.FAILED
    assert res.task_result.error is not None and res.task_result.error.code == "replan_limit_exceeded"
    assert res.replan_count == 2

    # 嵌入 WorkflowRunner
    wf = Workflow(workflow_id="wf_p", steps=[PlannerStep("planner", pexec)])
    wf_res = await WorkflowRunner().run(wf, session_id="s_wf", inputs={"goal": "问候"})
    assert wf_res.outcome is TaskOutcome.SUCCEEDED
    assert wf_res.outputs["planner"]["bypassed_planning"] is True


async def test_twenty_plus_skill_packs_progressive_loading_switching_and_audit():
    catalog = SkillCatalog()
    reg = ToolRegistry()

    for idx in range(1, 25):
        sid = f"skill_{idx:02d}"
        tname = f"skill_tool_{idx:02d}"
        catalog.register(
            SkillPack(
                skill_id=sid,
                version="1.0",
                summary=f"领域技能 {idx} 简短摘要",
                instructions=f"FULL_GUIDE_{idx:02d}：严格按 SOP-{idx:02d} 执行。",
                tool_names=frozenset({tname}),
                keywords=frozenset({f"k{idx}", sid}),
            )
        )

        def _make(name: str):
            def _fn() -> str:
                """技能工具。"""
                return f"executed:{name}"
            return _fn

        reg.add(_make(tname), name=tname, risk_level=RiskLevel.READ_ONLY)

    # 版本冲突防篡改
    with pytest.raises(SkillVersionConflictError):
        catalog.register(
            SkillPack(skill_id="skill_01", version="1.0", summary="x", instructions="y")
        )

    manager = ProgressiveSkillManager(catalog)
    manager.register_activate_tool(reg)
    executor = ToolExecutor(reg, policy=manager.as_tool_policy())

    # 未激活工具双门禁拒绝
    r_unauth = await executor.execute_one(tool_call("skill_tool_03", {}))
    assert r_unauth.error is not None and r_unauth.error.category is ToolErrorCategory.UNAUTHORIZED

    # 多技能按需依次激活（skill_03 → skill_18）
    llm = ScriptedLLM(
        [
            [tool_call("activate_skill", {"skill_id": "skill_03"}, call_id="c1")],
            [tool_call("skill_tool_03", {}, call_id="c2")],
            [tool_call("activate_skill", {"skill_id": "skill_18"}, call_id="c3")],
            [tool_call("skill_tool_18", {}, call_id="c4")],
            "已按 skill_03 与 skill_18 完成全部操作。",
        ]
    )
    run_store = InMemoryRunStore()
    agent = Agent(
        llm=llm,
        memory=MemoryManager(store=InMemorySessionStore(), window=ContextWindowBuilder()),
        executor=executor,
        system_prompt="你是多技能编排助手",
        run_store=run_store,
        hooks=[manager.as_hook_extension(executor=executor)],
    )
    events = [ev async for ev in agent.chat_stream("s_multi_skill", "先做 skill_03 再做 skill_18")]
    assert any(e.type == DONE for e in events)

    # Turn 1：只有 24 条摘要，零详细指令，仅 activate_skill 工具可见
    sys1 = llm.requests[0]["messages"][0]["content"]
    tools1 = [t["function"]["name"] for t in llm.requests[0]["tools"]]
    assert "skill_03@1.0" in sys1 and "skill_24@1.0" in sys1
    assert "FULL_GUIDE_03" not in sys1 and "FULL_GUIDE_18" not in sys1
    assert tools1 == ["activate_skill"]

    # Turn 2：激活 skill_03 后仅暴露 skill_tool_03 与 FULL_GUIDE_03
    sys2 = llm.requests[1]["messages"][0]["content"]
    tools2 = {t["function"]["name"] for t in llm.requests[1]["tools"]}
    assert "FULL_GUIDE_03" in sys2 and "FULL_GUIDE_18" not in sys2
    assert tools2 == {"activate_skill", "skill_tool_03"}

    # Turn 4：激活 skill_18 后暴露 skill_tool_18，其余 22 个技能仍未进入上下文
    sys4 = llm.requests[3]["messages"][0]["content"]
    tools4 = {t["function"]["name"] for t in llm.requests[3]["tools"]}
    assert "FULL_GUIDE_18" in sys4 and "FULL_GUIDE_19" not in sys4
    assert tools4 == {"activate_skill", "skill_tool_03", "skill_tool_18"}

    # 运行记录持久化激活技能版本清单
    runs = await run_store.list_by_session("s_multi_skill")
    manager.record_into_run(runs[0])
    refs = runs[0].checkpoint["activated_skills"]
    assert [r["skill_id"] for r in refs] == ["skill_03", "skill_18"]
    assert all(r["config_hash"].startswith("cfg_") for r in refs)
