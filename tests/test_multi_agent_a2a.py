"""阶段 22 综合联验：A2A 远程代理、异步挂起回调、多 Agent 协作模板与防失控护栏。"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent.agent_spec import AgentCatalog, AgentSpec
from agent.collab import (
    A2ACallbackDispatcher,
    A2ACallbackSignatureError,
    A2ATaskStatus,
    AgentCard,
    AgentParticipant,
    DelegationContext,
    DelegationCycleError,
    DelegationDepthExceededError,
    InMemoryA2ATransport,
    MockRemoteAgentServer,
    RemoteAgentClient,
    RemoteAgentStep,
    ReviewDecision,
    SharedBudgetCoordinator,
    SubTask,
    build_router_workflow,
    build_supervisor_worker_workflow,
    run_maker_checker,
    sign_a2a_callback,
)
from agent.data_policy import RuleBasedDataPolicy
from agent.execution_policy import BudgetExceededError, RunBudget
from agent.message import ToolCallItem
from agent.observability.tracer import InMemoryTraceExporter, Tracer
from agent.result import TaskOutcome
from agent.run_control import CancellationToken, RunCancelledError
from agent.run_state import RunPhase
from agent.run_store import JsonFileRunStore
from agent.run_wait import WaitMismatchError, get_pending_wait
from agent.success_criteria import TaskSuccessCriteria
from agent.tools.base import RiskLevel, ToolContext, ToolRegistry
from agent.tools.executor import ToolExecutor
from agent.workflow import FunctionStep, Workflow, WorkflowRunner


async def test_a2a_discovery_egress_redaction_and_cross_service_trace() -> None:
    """22.1：AgentCard 发现、Workflow 内调远端、外发脱敏与跨服务 trace_id 透传。"""
    spec = AgentSpec(
        agent_id="risk_auditor",
        version="1.2.0",
        name="风控核查代理",
        system_prompt="执行风控检查",
        required_capabilities=frozenset({"tools"}),
    )
    card = AgentCard.from_agent_spec(
        spec,
        endpoint="inmemory://risk-svc",
        capabilities={"a2a_sync"},
        auth_scheme="bearer",
    )
    assert AgentCard.from_record(card.to_record(include_hash=True)).config_hash == card.config_hash

    remote_exporter = InMemoryTraceExporter()
    received: list[tuple[dict, dict]] = []

    async def handler(req, headers):
        received.append((req.input_payload, headers))
        return {"risk_score": 0.12, "note_seen": req.input_payload["note"]}

    transport = InMemoryA2ATransport()
    transport.register_server(
        MockRemoteAgentServer(
            card,
            handler,
            tracer=Tracer(exporters=[remote_exporter]),
            expected_auth_header="Bearer svc-token-123",
        )
    )
    client = RemoteAgentClient(
        transport,
        data_policy=RuleBasedDataPolicy.default_safe(),
        auth_header_provider=lambda c: {"Authorization": "Bearer svc-token-123"},
    )
    discovered = await client.discover("inmemory://risk-svc")
    assert discovered.agent_id == "risk_auditor"

    parent_exporter = InMemoryTraceExporter()
    runner = WorkflowRunner(tracer=Tracer(exporters=[parent_exporter]))
    wf = Workflow(
        workflow_id="wf_a2a_sync",
        version="1.0",
        steps=[
            RemoteAgentStep(
                "audit",
                client,
                discovered,
                input_builder=lambda ctx: {
                    "note": ctx.inputs["note"],
                    "phone": "13800138000",
                    "api_key": "sk-abcdefgh123456",
                },
            ),
            FunctionStep(
                "wrap",
                lambda ctx: {"score": ctx.outputs["audit"]["risk_score"]},
            ),
        ],
    )
    res = await runner.run(
        wf,
        session_id="sess_a2a_1",
        inputs={"note": "请联系13911112222复核"},
    )
    assert res.phase is RunPhase.COMPLETED
    assert res.output == {"score": 0.12}

    sent_payload, sent_headers = received[0]
    assert sent_payload["phone"] == "[REDACTED]"
    assert sent_payload["api_key"] == "[REDACTED]"
    assert "13911112222" not in sent_payload["note"]

    parent_trace = parent_exporter.traces[0]
    remote_trace = remote_exporter.traces[0]
    a2a_span = next(s for s in parent_trace.spans if s.kind == "a2a_call")
    assert remote_trace.trace_id == parent_trace.trace_id
    assert remote_trace.attributes["parent_span_id"] == a2a_span.span_id
    assert sent_headers["X-Trace-Id"] == parent_trace.trace_id


async def test_a2a_async_signal_restart_callback_poll_and_cancel(tmp_path: Path) -> None:
    """22.2：异步挂起 EXTERNAL_SIGNAL、跨重启回调验签、轮询兜底与取消传播。"""
    secret = "super-secret-hmac-key"
    card = AgentCard(
        agent_id="long_analyzer",
        version="1.0",
        endpoint="inmemory://long-svc",
        capabilities={"async_callback", "cancellation"},
    )
    server = MockRemoteAgentServer(
        card,
        lambda req, hdrs: {"ignored": True},
        async_defer=True,
    )
    transport = InMemoryA2ATransport()
    transport.register_server(server)
    client = RemoteAgentClient(transport)

    prepare_count = 0

    def make_wf() -> Workflow:
        def prep(ctx):
            nonlocal prepare_count
            prepare_count += 1
            return {"batch": ctx.inputs["batch"]}

        return Workflow(
            workflow_id="wf_a2a_async",
            version="1.0",
            steps=[
                FunctionStep("prep", prep),
                RemoteAgentStep(
                    "analyze",
                    client,
                    card,
                    input_builder=lambda ctx: {"batch": ctx.outputs["prep"]["batch"]},
                    async_mode=True,
                ),
                FunctionStep(
                    "deliver",
                    lambda ctx: {"delivered": ctx.outputs["analyze"]["verdict"]},
                ),
            ],
        )

    runs_dir = tmp_path / "runs"
    runner1 = WorkflowRunner(run_store=JsonFileRunStore(runs_dir))
    res_wait = await runner1.run(make_wf(), session_id="s_async", inputs={"batch": "B-01"})
    assert res_wait.phase is RunPhase.WAITING
    assert res_wait.wait_id is not None
    assert prepare_count == 1

    rec = await runner1.get_run(res_wait.run_id)
    assert rec is not None
    pending = get_pending_wait(rec)
    assert pending is not None
    sig_key = pending.payload["signal_key"]
    remote_task_id = pending.payload["metadata"]["remote_task_id"]

    # 模拟进程重启后使用新 runner + dispatcher
    runner2 = WorkflowRunner(run_store=JsonFileRunStore(runs_dir))
    dispatcher = A2ACallbackDispatcher(runner2, callback_secret=secret)
    wf2 = make_wf()
    cb_payload = {
        "task_id": remote_task_id,
        "status": A2ATaskStatus.SUCCEEDED.value,
        "output": {"verdict": "PASS"},
        "child_run_id": pending.payload["metadata"]["child_run_id"],
    }

    # 非法签名与错误 wait_id 均被拒绝且不破坏 WAITING 状态
    with pytest.raises(A2ACallbackSignatureError):
        await dispatcher.handle_callback(
            wf2,
            run_id=res_wait.run_id,
            wait_id=res_wait.wait_id,
            signal_key=sig_key,
            payload=cb_payload,
            signature="sha256=forged",
        )

    wrong_wait_sig = sign_a2a_callback(
        run_id=res_wait.run_id,
        wait_id="wait_wrong_id",
        signal_key=sig_key,
        payload=cb_payload,
        secret=secret,
    )
    with pytest.raises(WaitMismatchError):
        await dispatcher.handle_callback(
            wf2,
            run_id=res_wait.run_id,
            wait_id="wait_wrong_id",
            signal_key=sig_key,
            payload=cb_payload,
            signature=wrong_wait_sig,
        )
    still_waiting = await runner2.get_run(res_wait.run_id)
    assert still_waiting is not None and still_waiting.phase is RunPhase.WAITING

    # 合法签名恢复同一 run_id，且跳过已完成步骤 prep
    good_sig = sign_a2a_callback(
        run_id=res_wait.run_id,
        wait_id=res_wait.wait_id,
        signal_key=sig_key,
        payload=cb_payload,
        secret=secret,
    )
    res_done = await dispatcher.handle_callback(
        wf2,
        run_id=res_wait.run_id,
        wait_id=res_wait.wait_id,
        signal_key=sig_key,
        payload=cb_payload,
        signature=good_sig,
    )
    assert res_done.run_id == res_wait.run_id
    assert res_done.phase is RunPhase.COMPLETED
    assert res_done.output == {"delivered": "PASS"}
    assert prepare_count == 1

    # 轮询兜底
    res_poll_wait = await runner2.run(wf2, session_id="s_poll", inputs={"batch": "B-02"})
    assert await dispatcher.poll_and_resume(wf2, run_id=res_poll_wait.run_id, client=client, card=card) is None
    poll_rec = await runner2.get_run(res_poll_wait.run_id)
    assert poll_rec is not None
    poll_tid = get_pending_wait(poll_rec).payload["metadata"]["remote_task_id"]
    server.complete_deferred_task(poll_tid, output={"verdict": "POLLED_OK"})
    res_polled = await dispatcher.poll_and_resume(wf2, run_id=res_poll_wait.run_id, client=client, card=card)
    assert res_polled is not None and res_polled.output == {"delivered": "POLLED_OK"}

    # 父任务取消同步通知远端
    res_cancel_wait = await runner2.run(wf2, session_id="s_cancel", inputs={"batch": "B-03"})
    cancel_rec = await runner2.get_run(res_cancel_wait.run_id)
    assert cancel_rec is not None
    cancel_tid = get_pending_wait(cancel_rec).payload["metadata"]["remote_task_id"]
    parent_cancelled, remote_cancelled = await dispatcher.cancel_with_propagation(
        run_id=res_cancel_wait.run_id,
        client=client,
        card=card,
        reason="operator_stop",
    )
    assert parent_cancelled.phase is RunPhase.CANCELLED
    assert remote_cancelled is not None and remote_cancelled.status is A2ATaskStatus.CANCELLED
    assert (cancel_tid, "operator_stop") in server.cancelled_tasks


async def test_multi_agent_patterns_router_supervisor_and_maker_checker() -> None:
    """22.3：Router、Supervisor/Worker 与 Maker-Checker 三种协作模板联验。"""
    catalog = AgentCatalog()
    spec_ops = catalog.register(AgentSpec(agent_id="ops_agent", version="1.0", system_prompt="运维"))
    spec_fin = catalog.register(AgentSpec(agent_id="fin_agent", version="1.0", system_prompt="财务"))
    spec_maker = catalog.register(AgentSpec(agent_id="policy_drafter", version="1.0", system_prompt="起草"))
    spec_checker = catalog.register(AgentSpec(agent_id="policy_checker", version="1.0", system_prompt="复核"))
    runner = WorkflowRunner()

    # Router
    router_wf = build_router_workflow(
        "wf_router",
        selector=lambda ctx: "fin" if ctx.inputs["domain"] == "billing" else "ops",
        routes={
            "ops": AgentParticipant.from_catalog(catalog, "ops_agent", lambda p, ctx: f"ops:{p['task']}"),
            "fin": AgentParticipant.from_catalog(catalog, "fin_agent", lambda p, ctx: f"fin:{p['task']}"),
        },
    )
    r_res = await runner.run(router_wf, session_id="s_r", inputs={"domain": "billing", "task": "对账"})
    assert r_res.output["route"] == "fin"
    assert r_res.output["result"] == "fin:对账"

    # Supervisor/Worker
    sw_wf = build_supervisor_worker_workflow(
        "wf_sw",
        decomposer=lambda ctx: [
            SubTask("s1", "ops", {"k": "日志巡检"}),
            SubTask("s2", "fin", {"k": "账单核对"}),
        ],
        workers={
            "ops": AgentParticipant(spec_ops, lambda p, ctx: f"ok:{p['k']}"),
            "fin": AgentParticipant(spec_fin, lambda p, ctx: f"ok:{p['k']}"),
        },
        aggregator=lambda items, ctx: {it.subtask_id: it.output for it in items if it.ok},
    )
    sw_res = await runner.run(sw_wf, session_id="s_sw", inputs={})
    assert sw_res.output == {"s1": "ok:日志巡检", "s2": "ok:账单核对"}

    # Maker-Checker 驳回修订通过
    maker = AgentParticipant(
        spec_maker,
        lambda p, ctx: "初稿" if p["revision"] == 0 else "修订稿：符合条款T-9，金额500元",
    )
    checker = AgentParticipant(
        spec_checker,
        lambda p, ctx: (
            ReviewDecision(approved=True, feedback="通过", score=1.0)
            if "T-9" in str(p["draft"])
            else ReviewDecision(approved=False, feedback="缺条款号T-9", issues=("missing_clause",))
        ),
    )
    mc_ok = await run_maker_checker(
        maker=maker,
        checker=checker,
        session_id="s_mc_1",
        inputs={"id": 1},
        max_revisions=2,
        success_criteria=TaskSuccessCriteria(required_facts=("T-9", "500元")),
    )
    assert mc_ok.outcome is TaskOutcome.SUCCEEDED
    assert mc_ok.data["revisions"] == 1

    # 超上限 → PARTIAL 与 FAILED
    strict_reject = AgentParticipant(
        spec_checker,
        lambda p, ctx: ReviewDecision(approved=False, feedback="不通过"),
    )
    mc_partial = await run_maker_checker(
        maker=maker,
        checker=strict_reject,
        session_id="s_mc_2",
        inputs={"id": 2},
        max_revisions=1,
        exceed_outcome=TaskOutcome.PARTIAL,
    )
    assert mc_partial.outcome is TaskOutcome.PARTIAL

    mc_failed = await run_maker_checker(
        maker=maker,
        checker=strict_reject,
        session_id="s_mc_3",
        inputs={"id": 3},
        max_revisions=1,
        exceed_outcome=TaskOutcome.FAILED,
    )
    assert mc_failed.outcome is TaskOutcome.FAILED
    assert mc_failed.error is not None
    assert mc_failed.error.code == "maker_checker_max_revisions_exceeded"


async def test_delegation_anti_runaway_depth_privilege_and_shared_budget() -> None:
    """22.4：A->B->A 循环委托拦截、低权限调用者不可借子代理越权、共享预算超限中止全员。"""
    # 1. A -> B -> A 循环委托 & max_depth 拦截
    card_a = AgentCard(agent_id="agent_a", version="1.0", endpoint="inmemory://agent-a")
    card_b = AgentCard(agent_id="agent_b", version="1.0", endpoint="inmemory://agent-b")
    transport = InMemoryA2ATransport()
    client = RemoteAgentClient(transport)

    async def handler_b(req, hdrs):
        del_ctx = DelegationContext.from_record(req.delegation)
        # B 尝试回呼 A（A->B->A 循环）
        return await client.invoke(card_a, {"ping": 1}, delegation_ctx=del_ctx)

    transport.register_server(MockRemoteAgentServer(card_a, lambda req, hdrs: {"ok": True}))
    transport.register_server(MockRemoteAgentServer(card_b, handler_b))

    low_priv_ctx = ToolContext(
        session_id="s_sec",
        user_id="guest_1",
        tenant_id="tenant_a",
        roles=frozenset({"viewer"}),
        permissions=frozenset({"read_only"}),
    )
    root_del = DelegationContext.from_tool_context(
        low_priv_ctx,
        origin_agent_id="agent_a",
        max_depth=3,
        max_risk_level=RiskLevel.READ_ONLY,
        block_cycles=True,
    )
    # A -> B -> A 在 B 侧因循环检测失败
    resp_cycle = await client.invoke(card_b, {"msg": "start"}, delegation_ctx=root_del)
    assert resp_cycle.status is A2ATaskStatus.FAILED
    assert resp_cycle.error_code == "delegation_cycle_detected"

    # 关闭 cycle 检错后仍会被 max_depth=2 拦停
    depth_del = DelegationContext.from_tool_context(
        low_priv_ctx,
        origin_agent_id="agent_a",
        max_depth=2,
        block_cycles=False,
    )
    hop1 = depth_del.derive_child("agent_b")
    hop2 = hop1.derive_child("agent_a")
    assert hop2.remaining_depth == 0
    with pytest.raises(DelegationDepthExceededError):
        hop2.derive_child("agent_b")

    # 直接验证显式循环拦截
    with pytest.raises(DelegationCycleError):
        root_del.derive_child("agent_b").derive_child("agent_a")

    # 2. 权限只缩不扩：低权限调用者委托高权限子 Agent，绝不能执行写盘工具
    registry = ToolRegistry()
    wrote = []

    @registry.tool(
        risk_level=RiskLevel.HIGH_RISK,
        required_roles=frozenset({"admin"}),
        required_permissions=frozenset({"write_disk"}),
    )
    def write_ledger(amount: int) -> str:
        """写入台账。"""
        wrote.append(amount)
        return f"wrote:{amount}"

    child_del = root_del.derive_child(
        "high_priv_worker",
        requested_roles=frozenset({"admin", "viewer"}),
        requested_permissions=frozenset({"write_disk", "read_only"}),
        requested_max_risk=RiskLevel.HIGH_RISK,
    )
    assert child_del.allowed_roles == frozenset({"viewer"})
    assert child_del.allowed_permissions == frozenset({"read_only"})
    assert child_del.max_risk_level is RiskLevel.READ_ONLY

    # 即便子 Agent 自己声称拥有 admin/write_disk，narrow_tool_context 与 compose_tool_policy 双重收敛
    worker_self_ctx = ToolContext(
        session_id="s_sec",
        user_id="svc_admin",
        tenant_id="tenant_other",
        roles=frozenset({"admin"}),
        permissions=frozenset({"write_disk"}),
    )
    effective_ctx = child_del.narrow_tool_context(worker_self_ctx)
    assert effective_ctx.tenant_id == "tenant_a"
    assert "admin" not in effective_ctx.roles
    assert "write_disk" not in effective_ctx.permissions

    executor = ToolExecutor(
        registry,
        policy=child_del.compose_tool_policy(),
    )
    assert executor.openai_schemas(ctx=effective_ctx) == []
    denied = await executor.execute_one(
        ToolCallItem(id="c_write", name="write_ledger", arguments='{"amount": 999}'),
        effective_ctx,
    )
    assert not denied.ok
    assert denied.error_type == "unauthorized"
    assert wrote == []

    # 3. 共享预算超限后点亮共享 CancellationToken，中止全部并发子任务
    shared_token = CancellationToken("run_shared_budget")
    coordinator = SharedBudgetCoordinator(
        RunBudget(max_total_tokens=100, max_llm_calls=2),
        cancel_token=shared_token,
    )
    started_event = asyncio.Event()
    sibling_cancelled = False

    async def slow_sibling() -> None:
        nonlocal sibling_cancelled
        started_event.set()
        try:
            await shared_token.wait_cancelled()
            shared_token.check()
        except RunCancelledError:
            sibling_cancelled = True

    async def greedy_worker() -> None:
        await started_event.wait()
        coordinator.consume_llm_call()
        coordinator.add_usage({"total_tokens": 60})
        coordinator.consume_llm_call()
        coordinator.add_usage({"total_tokens": 60})  # 120 > 100 触发超预算

    sibling_task = asyncio.create_task(slow_sibling())
    with pytest.raises(BudgetExceededError):
        await greedy_worker()
    await sibling_task
    assert shared_token.is_cancelled
    assert sibling_cancelled is True
    assert coordinator.snapshot()["tripped"] is True
