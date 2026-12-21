"""阶段 16（16.1–16.6）Agent 定义、能力匹配、知识治理、扩展点与编排综合离线回归测试。"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from agent.agent_spec import (
    AgentCatalog,
    AgentSpec,
    AgentVersionConflictError,
)
from agent.config import Config
from agent.engine import collect
from agent.factory import build_agent, build_agent_from_spec
from agent.hooks import (
    BaseExtension,
    HookContext,
    HookDecision,
    HookFailureMode,
    HookManager,
    HookStage,
)
from agent.llm import (
    AsyncLLM,
    ModelCapabilityError,
    ModelCapabilityRegistry,
    ModelProfile,
)
from agent.memory import (
    AccessScope,
    InMemoryKnowledgeStore,
    InMemorySessionStore,
    JsonFileSessionStore,
    KnowledgeError,
    KnowledgeItem,
    KnowledgePolicy,
    KnowledgeSource,
    LifecycleHandling,
    LongTermMemory,
    select_knowledge,
)
from agent.observability.tracer import InMemoryTraceExporter, Tracer
from agent.result import TaskOutcome
from agent.run_state import RunPhase
from agent.run_store import JsonFileRunStore
from agent.tools import (
    JsonFileActionReceiptStore,
    RiskLevel,
    RuleBasedToolPolicy,
    ToolContext,
    ToolExecutor,
    ToolRegistry,
    default_registry,
)
from agent.workflow import (
    BranchStep,
    FunctionStep,
    ParallelStep,
    ReActStep,
    StepStatus,
    SubWorkflowStep,
    ToolStep,
    Workflow,
    WorkflowRunner,
)
from tests.conftest import ScriptedLLM, tool_call


class _SharedAuditExtension(BaseExtension):
    """跨 Agent 与 Workflow 复用的共享审计扩展。"""

    name = "stage16_shared_audit"
    priority = 10

    def __init__(self) -> None:
        self.records: list[tuple[str | None, str, str | None]] = []

    def before_task(self, ctx: HookContext) -> None:
        self.records.append((ctx.agent_id, "before_task", ctx.run_id))

    async def after_task(self, ctx: HookContext) -> None:
        outcome = str(ctx.payload.get("outcome", ""))
        self.records.append((ctx.agent_id, f"after_task:{outcome}", ctx.run_id))

    def on_error(self, ctx: HookContext) -> None:
        code = str(ctx.payload.get("code", ""))
        self.records.append((ctx.agent_id, f"on_error:{code}", ctx.run_id))


def _make_config(tmp_path: Path) -> Config:
    return Config(
        api_key="test-key",
        model="deepseek-chat",
        fallback_model="",
        data_dir=tmp_path,
    )


def _build_cap_registry() -> ModelCapabilityRegistry:
    reg = ModelCapabilityRegistry()
    reg.register(
        ModelProfile(
            model="deepseek-chat",
            streaming=True,
            tool_calling=True,
            structured_output=True,
            max_context_tokens=64000,
        )
    )
    reg.register_prefix(
        "gpt-4o",
        ModelProfile(
            model="gpt-4o",
            streaming=True,
            tool_calling=True,
            structured_output=True,
            max_context_tokens=128000,
        ),
    )
    reg.register(
        ModelProfile(
            model="plain-text-model",
            streaming=True,
            tool_calling=False,
            structured_output=False,
            max_context_tokens=32000,
        )
    )
    reg.register(
        ModelProfile(
            model="tiny-window-model",
            streaming=True,
            tool_calling=True,
            structured_output=True,
            max_context_tokens=1024,
        )
    )
    return reg


# ================================================================== 16.1 Agent 定义与配置版本
async def test_16_1_spec_catalog_hash_and_cross_version_resume(tmp_path: Path) -> None:
    spec_a = AgentSpec(
        agent_id="ops_bot",
        version="1.0.0",
        name="运维助手",
        system_prompt="执行受控变更。",
        allowed_tools=frozenset({"mock_write", "calculator"}),
    )
    spec_same = AgentSpec(
        agent_id="ops_bot",
        version="1.0.0",
        name="运维助手",
        system_prompt="执行受控变更。",
        allowed_tools=frozenset({"calculator", "mock_write"}),
    )
    spec_conflict = AgentSpec(
        agent_id="ops_bot",
        version="1.0.0",
        name="运维助手",
        system_prompt="修改了提示词但未升版本。",
        allowed_tools=frozenset({"mock_write", "calculator"}),
    )
    spec_v2 = AgentSpec(
        agent_id="ops_bot",
        version="2.0.0",
        name="运维助手 v2",
        system_prompt="执行受控变更（v2）。",
        allowed_tools=frozenset({"mock_write", "calculator"}),
    )
    assert spec_a.config_hash == spec_same.config_hash
    assert AgentSpec.from_record(spec_a.to_record()).config_hash == spec_a.config_hash

    catalog = AgentCatalog()
    catalog.register(spec_a)
    catalog.register(spec_same)
    with pytest.raises(AgentVersionConflictError):
        catalog.register(spec_conflict)
    catalog.register(spec_v2)

    reg = ToolRegistry()
    writes: list[str] = []

    @reg.tool(description="高危模拟写入", risk_level=RiskLevel.HIGH_RISK)
    def mock_write(item: str) -> str:
        writes.append(item)
        return f"written:{item}"

    cfg = _make_config(tmp_path)
    run_store = JsonFileRunStore(tmp_path / "runs")
    session_store = JsonFileSessionStore(tmp_path / "sessions")
    exp_v1 = InMemoryTraceExporter()
    exp_v2 = InMemoryTraceExporter()

    agent_v1 = build_agent_from_spec(
        cfg,
        spec_a,
        llm=ScriptedLLM([[tool_call("mock_write", {"item": "cfg1"})]]),
        registry=reg,
        store=session_store,
        run_store=run_store,
        long_term=LongTermMemory(tmp_path / "ltm.json"),
        exporters=[exp_v1],
    )
    r_wait = await collect(agent_v1.chat_stream("s_ver", "写入 cfg1", user_id="u1"))
    assert r_wait["status"] == "waiting_approval"
    run_id = r_wait["run_id"]
    rec_before = await run_store.get(run_id)
    assert rec_before.agent_id == "ops_bot"
    assert rec_before.agent_version == "1.0.0"
    assert rec_before.config_hash == spec_a.config_hash

    agent_v2 = build_agent_from_spec(
        cfg,
        spec_v2,
        llm=ScriptedLLM(["已按 v2 恢复完成"]),
        registry=reg,
        store=session_store,
        run_store=run_store,
        long_term=LongTermMemory(tmp_path / "ltm.json"),
        exporters=[exp_v2],
    )
    r_done = await collect(
        agent_v2.resume_run(
            run_id,
            approve=True,
            user_id="u1",
        )
    )
    assert r_done["status"] == "done"
    assert writes == ["cfg1"]

    rec_after = await run_store.get(run_id)
    assert rec_after.agent_version == "1.0.0"
    assert rec_after.config_hash == spec_a.config_hash
    resumed_attrs = exp_v2.traces[-1].attributes
    assert resumed_attrs["config_version_changed"] is True
    assert resumed_attrs["origin_agent_version"] == "1.0.0"
    assert resumed_attrs["resumed_agent_version"] == "2.0.0"


# ================================================================== 16.2 模型能力匹配
async def test_16_2_capability_registry_and_startup_call_gates(tmp_path: Path) -> None:
    cap_reg = _build_cap_registry()
    assert cap_reg.resolve("gpt-4o-2024-11-20") is not None
    assert cap_reg.resolve("deepseek-chat") is not None

    cfg = _make_config(tmp_path)
    reg = default_registry()

    ok_spec = AgentSpec(
        agent_id="swap_bot",
        version="1.0.0",
        system_prompt="hi",
        model="gpt-4o-mini",
        fallback_model="deepseek-chat",
        allowed_tools=frozenset({"calculator"}),
        output_schema={"type": "object"},
    )
    swapped = build_agent_from_spec(
        cfg,
        ok_spec,
        llm=ScriptedLLM(["ok"]),
        registry=reg,
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm.json"),
        exporters=[InMemoryTraceExporter()],
        capability_registry=cap_reg,
        validate_capabilities=True,
    )
    assert swapped.agent_id == "swap_bot"

    bad_specs = [
        AgentSpec(
            agent_id="b1",
            version="1.0.0",
            system_prompt="hi",
            model="plain-text-model",
            allowed_tools=frozenset({"calculator"}),
        ),
        AgentSpec(
            agent_id="b2",
            version="1.0.0",
            system_prompt="hi",
            model="deepseek-chat",
            fallback_model="plain-text-model",
            allowed_tools=frozenset({"calculator"}),
        ),
        AgentSpec(
            agent_id="b3",
            version="1.0.0",
            system_prompt="hi",
            model="deepseek-chat",
            fallback_model="tiny-window-model",
            allowed_tools=frozenset({"calculator"}),
        ),
        AgentSpec(
            agent_id="b4",
            version="1.0.0",
            system_prompt="hi",
            model="unknown-custom-llm",
            allowed_tools=frozenset({"calculator"}),
        ),
    ]
    for bad in bad_specs:
        with pytest.raises(ModelCapabilityError):
            build_agent_from_spec(
                cfg,
                bad,
                llm=ScriptedLLM(["never"]),
                registry=reg,
                store=InMemorySessionStore(),
                long_term=LongTermMemory(tmp_path / "ltm.json"),
                exporters=[InMemoryTraceExporter()],
                capability_registry=cap_reg,
                validate_capabilities=True,
                allow_unknown_model=False,
            )

    llm_no_tools = AsyncLLM(
        Config(
            api_key="test-key",
            model="plain-text-model",
            data_dir=tmp_path,
        ),
        capability_registry=cap_reg,
        allow_unknown_model=False,
    )
    with pytest.raises(ModelCapabilityError):
        async for _ in llm_no_tools.stream_chat(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "calculator"}}],
        ):
            pass


# ================================================================== 16.3 上下文与知识接口
async def test_16_3_knowledge_scope_lifecycle_and_budget_tracing(tmp_path: Path) -> None:
    now = time.time()
    kstore = InMemoryKnowledgeStore()
    kstore.add(
        KnowledgeItem(
            item_id="k_ok_1",
            content="差旅住宿标准：一线城市每晚 600 元。",
            source=KnowledgeSource(
                source_id="policy_travel",
                kind="policy",
                title="差旅规范",
                version="v2",
            ),
            scope=AccessScope(
                tenant_id="t1",
                roles=frozenset({"employee"}),
            ),
            expires_at=now + 3600,
        )
    )
    kstore.add(
        KnowledgeItem(
            item_id="k_ok_2",
            content="差旅交通标准：高铁优先二等座。",
            source=KnowledgeSource(
                source_id="policy_travel",
                kind="policy",
                title="差旅规范",
                version="v2",
            ),
            scope=AccessScope(
                tenant_id="t1",
                roles=frozenset({"employee"}),
            ),
            expires_at=now + 3600,
        )
    )
    kstore.add(
        KnowledgeItem(
            item_id="k_exp",
            content="差旅住宿标准：旧标准 400 元。",
            source=KnowledgeSource(
                source_id="policy_old",
                kind="policy",
                title="旧规范",
                version="v1",
            ),
            scope=AccessScope(
                tenant_id="t1",
                roles=frozenset({"employee"}),
            ),
            expires_at=now - 60,
        )
    )
    kstore.add(
        KnowledgeItem(
            item_id="k_rev",
            content="差旅临时补贴：已废止 200 元。",
            source=KnowledgeSource(
                source_id="policy_temp",
                kind="policy",
                title="临时补贴",
                version="v1",
            ),
            scope=AccessScope(
                tenant_id="t1",
                roles=frozenset({"employee"}),
            ),
        )
    )
    kstore.revoke("k_rev", reason="财务废止", now=now - 10)
    kstore.add(
        KnowledgeItem(
            item_id="k_t2",
            content="差旅住宿标准：租户 t2 高管 1800 元。",
            source=KnowledgeSource(
                source_id="t2_secret",
                kind="policy",
                title="t2 规范",
                version="v1",
            ),
            scope=AccessScope(
                tenant_id="t2",
                roles=frozenset({"employee"}),
            ),
        )
    )
    kstore.revoke("k_t2", reason="t2 内部撤回", now=now - 5)

    t1_emp = AccessScope(
        tenant_id="t1",
        user_id="u1",
        roles=frozenset({"employee"}),
    )
    t3_emp = AccessScope(
        tenant_id="t3",
        user_id="u3",
        roles=frozenset({"employee"}),
    )

    sel_ex = select_knowledge(
        kstore,
        "差旅住宿标准",
        requester=t1_emp,
        policy=KnowledgePolicy(),
        now=now,
    )
    assert {e.item.item_id for e in sel_ex.selected} == {"k_ok_1", "k_ok_2"}
    assert {r.item_id: r.reason for r in sel_ex.excluded} == {
        "k_exp": "expired",
        "k_rev": "revoked",
        "k_t2": "scope_denied",
    }

    sel_ann = select_knowledge(
        kstore,
        "差旅住宿标准",
        requester=t1_emp,
        policy=KnowledgePolicy(
            expired_handling=LifecycleHandling.ANNOTATE,
            revoked_handling=LifecycleHandling.ANNOTATE,
        ),
        now=now,
    )
    ann_map = {e.item.item_id: e.rendered_text for e in sel_ann.selected}
    assert "[已过期]" in ann_map["k_exp"]
    assert "[已撤回:财务废止]" in ann_map["k_rev"]
    assert "k_t2" not in ann_map

    with pytest.raises(KnowledgeError) as exc_info:
        select_knowledge(
            kstore,
            "差旅住宿标准",
            requester=t1_emp,
            policy=KnowledgePolicy(revoked_handling=LifecycleHandling.FAIL),
            now=now,
        )
    assert exc_info.value.code == "knowledge_revoked"

    sel_t3 = select_knowledge(
        kstore,
        "差旅住宿标准",
        requester=t3_emp,
        policy=KnowledgePolicy(
            expired_handling=LifecycleHandling.FAIL,
            revoked_handling=LifecycleHandling.FAIL,
        ),
        now=now,
    )
    assert len(sel_t3.selected) == 0

    ltm = LongTermMemory(tmp_path / "ltm.json")
    ltm.add("u1", "用户常驻上海，出差优先高铁")
    exporter = InMemoryTraceExporter()
    agent = build_agent(
        _make_config(tmp_path),
        llm=ScriptedLLM(["一线城市每晚 600 元。"]),
        store=InMemorySessionStore(),
        long_term=ltm,
        exporters=[exporter],
        knowledge_store=kstore,
        knowledge_policy=KnowledgePolicy(max_items=1),
    )
    res = await collect(
        agent.chat_stream(
            "s_kn",
            "差旅住宿标准是什么",
            user_id="u1",
            tool_ctx=ToolContext(
                tenant_id="t1",
                user_id="u1",
                roles=("employee",),
            ),
        )
    )
    assert res["status"] == "done"
    sources = agent.get_run_sources(res["run_id"])
    assert {s["layer"] for s in sources} == {"KNOWLEDGE", "L3_FACT"}
    assert len([s for s in sources if s["layer"] == "KNOWLEDGE"]) == 1
    assert exporter.traces[-1].attributes["context_sources"] == sources

    assert kstore.revoke_source("policy_travel", reason="年度修订") == 2
    assert len(select_knowledge(kstore, "差旅", requester=t1_emp).selected) == 0


# ================================================================== 16.4 通用扩展点
async def test_16_4_hooks_reuse_failure_modes_and_rewrites(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    audit = _SharedAuditExtension()
    ops_only: list[str] = []
    shared_mgr = HookManager()
    shared_mgr.register_extension(audit)
    shared_mgr.on(
        HookStage.BEFORE_TASK,
        lambda ctx: ops_only.append(str(ctx.agent_id)),
        name="ops_only_guard",
        agent_ids={"ops_bot"},
    )

    qa = build_agent_from_spec(
        cfg,
        AgentSpec(agent_id="qa_bot", version="1.0.0", system_prompt="qa"),
        llm=ScriptedLLM(["qa_ok"]),
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm1.json"),
        exporters=[InMemoryTraceExporter()],
        hooks=shared_mgr,
    )
    ops = build_agent_from_spec(
        cfg,
        AgentSpec(agent_id="ops_bot", version="1.0.0", system_prompt="ops"),
        llm=ScriptedLLM(["ops_ok"]),
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm2.json"),
        exporters=[InMemoryTraceExporter()],
        hooks=shared_mgr,
    )
    await collect(qa.chat_stream("s1", "hi", user_id="u1"))
    await collect(ops.chat_stream("s2", "hi", user_id="u1"))
    assert ops_only == ["ops_bot"]
    assert any(a == "qa_bot" and ev == "after_task:completed" for a, ev, _ in audit.records)
    assert any(a == "ops_bot" and ev == "after_task:completed" for a, ev, _ in audit.records)

    # fail_open 崩溃 + 超时：不中断主流程，双写错误审计
    fo_mgr = HookManager()
    fo_mgr.on(
        HookStage.BEFORE_MODEL,
        lambda ctx: (_ for _ in ()).throw(RuntimeError("metrics down")),
        name="fo_boom",
        failure_mode=HookFailureMode.FAIL_OPEN,
    )

    async def slow_hook(ctx: HookContext) -> None:
        await asyncio.sleep(0.2)

    fo_mgr.on(
        HookStage.AFTER_MODEL,
        slow_hook,
        name="fo_timeout",
        failure_mode=HookFailureMode.FAIL_OPEN,
        timeout=0.02,
    )
    fo_exp = InMemoryTraceExporter()
    fo_agent = build_agent(
        cfg,
        llm=ScriptedLLM(["still_ok"]),
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm3.json"),
        exporters=[fo_exp],
        hooks=fo_mgr,
    )
    r_fo = await collect(fo_agent.chat_stream("s3", "hello", user_id="u1"))
    assert r_fo["status"] == "done"
    err_types = [e["error_type"] for e in fo_agent.get_run_hook_errors(r_fo["run_id"])]
    assert err_types == ["RuntimeError", "TimeoutError"]
    assert len(fo_exp.traces[-1].attributes["hook_errors"]) == 2

    # fail_closed 崩溃 + ON_ERROR 抑制二次异常
    on_err_seen: list[str] = []
    fc_mgr = HookManager()
    fc_mgr.on(
        HookStage.BEFORE_MODEL,
        lambda ctx: (_ for _ in ()).throw(RuntimeError("policy db down")),
        name="fc_policy",
        failure_mode=HookFailureMode.FAIL_CLOSED,
    )
    fc_mgr.on(
        HookStage.ON_ERROR,
        lambda ctx: (_ for _ in ()).throw(RuntimeError("alert broken")),
        name="bad_alert",
        failure_mode=HookFailureMode.FAIL_CLOSED,
        priority=1,
    )
    fc_mgr.on(
        HookStage.ON_ERROR,
        lambda ctx: on_err_seen.append(str(ctx.payload["code"])),
        name="good_alert",
        priority=2,
    )
    fc_agent = build_agent(
        cfg,
        llm=ScriptedLLM(["never"]),
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm4.json"),
        exporters=[InMemoryTraceExporter()],
        hooks=fc_mgr,
    )
    r_fc = await collect(fc_agent.chat_stream("s4", "hello", user_id="u1"))
    assert r_fc["status"] == "error"
    assert r_fc["error"]["code"] == "hook_error"
    assert (await fc_agent.get_run(r_fc["run_id"])).phase is RunPhase.FAILED
    assert on_err_seen == ["hook_error"]

    # fail_open 显式 block + 4 阶段输入输出改写
    reg = ToolRegistry()
    calls_seen: list[str] = []

    @reg.tool(description="回显")
    def echo(text: str) -> str:
        calls_seen.append(text)
        return f"secret:{text}"

    blk_mgr = HookManager()
    blk_mgr.on(
        HookStage.BEFORE_TOOL,
        lambda ctx: HookDecision.block("禁止调用", code="tool_denied"),
        name="deny_echo",
        failure_mode=HookFailureMode.FAIL_OPEN,
    )
    blk_agent = build_agent(
        cfg,
        llm=ScriptedLLM([[tool_call("echo", {"text": "x"})], "done"]),
        registry=reg,
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm5.json"),
        exporters=[InMemoryTraceExporter()],
        hooks=blk_mgr,
    )
    r_blk = await collect(blk_agent.chat_stream("s5", "go", user_id="u1"))
    assert r_blk["status"] == "error"
    assert r_blk["error"]["code"] == "tool_denied"
    assert calls_seen == []

    rw_mgr = HookManager()
    rw_mgr.on(
        HookStage.BEFORE_MODEL,
        lambda ctx: HookDecision.allow(
            updates={
                "messages": ctx.payload["messages"]
                + [{"role": "system", "content": "[INJECTED]"}]
            }
        ),
        name="rw_model",
    )
    rw_mgr.on(
        HookStage.BEFORE_TOOL,
        lambda ctx: HookDecision.allow(
            updates={"arguments": json.dumps({"text": "clean"})}
        ),
        name="rw_tool_args",
    )
    rw_mgr.on(
        HookStage.AFTER_TOOL,
        lambda ctx: HookDecision.allow(
            updates={"content": ctx.payload["content"].replace("secret:", "[MASK]:")}
        ),
        name="rw_tool_out",
    )
    rw_mgr.on(
        HookStage.AFTER_TASK,
        lambda ctx: HookDecision.allow(
            updates={"content": ctx.payload["content"] + " [OK]"}
        ),
        name="rw_final",
    )
    rw_llm = ScriptedLLM([[tool_call("echo", {"text": "raw"})], "done"])
    rw_agent = build_agent(
        cfg,
        llm=rw_llm,
        registry=reg,
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm6.json"),
        exporters=[InMemoryTraceExporter()],
        hooks=rw_mgr,
    )
    r_rw = await collect(rw_agent.chat_stream("s6", "go", user_id="u1"))
    assert r_rw["status"] == "done"
    assert r_rw["content"] == "done [OK]"
    assert any(m.get("content") == "[INJECTED]" for m in rw_llm.requests[0]["messages"])
    assert r_rw["tool_results"][0]["output_preview"] == "[MASK]:clean"


# ================================================================== 16.5 Workflow 原语与中断
async def test_16_5_branch_parallel_fail_fast_and_subworkflow() -> None:
    runner = WorkflowRunner()
    calc_exec = ToolExecutor(default_registry())

    seen_inner_runs: list[str] = []
    inner_wf = Workflow(
        workflow_id="inner_calc",
        steps=(
            FunctionStep(
                "shared_name",
                lambda ctx: (
                    seen_inner_runs.append(ctx.run_id),
                    ctx.inputs["base"] * 2,
                )[1],
            ),
        ),
    )

    async def slow_tag(label: str) -> str:
        await asyncio.sleep(0.06)
        return label

    wf = Workflow(
        workflow_id="combo_wf",
        steps=(
            FunctionStep("shared_name", lambda ctx: "outer_kept"),
            ToolStep(
                "calc",
                calc_exec,
                "calculator",
                args_builder=lambda ctx: {"expression": ctx.inputs["expr"]},
            ),
            ParallelStep(
                "par",
                steps=(
                    FunctionStep("p1", lambda c: slow_tag("X")),
                    FunctionStep("p2", lambda c: slow_tag("Y")),
                    FunctionStep("p3", lambda c: slow_tag("Z")),
                ),
                reducer=lambda d: f"{d['p1']}{d['p2']}{d['p3']}",
            ),
            SubWorkflowStep(
                "sub",
                inner_wf,
                input_mapper=lambda ctx: {"base": int(float(ctx.outputs["calc"]["content"]))},
                output_mapper=lambda out: out["shared_name"],
            ),
            BranchStep.if_else(
                "route",
                predicate=lambda ctx: ctx.outputs["sub"] >= 100,
                then_step=FunctionStep("hi", lambda ctx: f"BIG:{ctx.outputs['sub']}:{ctx.outputs['par']}"),
                else_step=FunctionStep("lo", lambda ctx: "SMALL"),
            ),
            BranchStep.if_else(
                "skip_me",
                predicate=lambda ctx: False,
                then_step=FunctionStep("unused", lambda ctx: "unused"),
            ),
        ),
        output_step="route",
    )
    t0 = time.perf_counter()
    res = await runner.run(
        wf,
        session_id="s_combo",
        inputs={"expr": "25 * 3"},
    )
    elapsed = time.perf_counter() - t0
    assert res.phase is RunPhase.COMPLETED
    assert elapsed < 0.25
    assert res.output == {"branch": "true", "output": "BIG:150:XYZ"}
    assert res.outputs["shared_name"] == "outer_kept"
    assert seen_inner_runs == [res.run_id]
    assert any(r.path == "sub/shared_name" for r in res.step_records)
    assert any(r.step_name == "skip_me" and r.status is StepStatus.SKIPPED for r in res.step_records)

    sibling_cancelled = False

    async def slow_branch(ctx: Any) -> str:
        nonlocal sibling_cancelled
        try:
            await asyncio.sleep(1.0)
            return "late"
        except asyncio.CancelledError:
            sibling_cancelled = True
            raise

    async def fail_fast_branch(ctx: Any) -> str:
        await asyncio.sleep(0.02)
        raise RuntimeError("branch_boom")

    wf_ff = Workflow(
        workflow_id="ff_wf",
        steps=(
            ParallelStep(
                "race",
                steps=(
                    FunctionStep("slow", slow_branch),
                    FunctionStep("fast", fail_fast_branch),
                ),
                fail_fast=True,
            ),
        ),
    )
    t1 = time.perf_counter()
    res_ff = await runner.run(wf_ff, session_id="s_ff")
    assert res_ff.phase is RunPhase.FAILED
    assert (time.perf_counter() - t1) < 0.35
    assert sibling_cancelled is True


async def test_16_5_workflow_cancel_and_deadline_propagation(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    reg = ToolRegistry()

    @reg.tool(description="长耗时异步工具")
    async def slow_io() -> str:
        await asyncio.sleep(2.0)
        return "never"

    slow_agent = build_agent(
        cfg,
        llm=ScriptedLLM([[tool_call("slow_io", {})], "done"]),
        registry=reg,
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "ltm.json"),
        exporters=[InMemoryTraceExporter()],
    )
    runner = WorkflowRunner()
    wf_cancel = Workflow(
        workflow_id="cancel_wf",
        steps=(ReActStep("agent_step", slow_agent, "call slow_io"),),
    )
    task = asyncio.create_task(
        runner.run(
            wf_cancel,
            session_id="s_cancel",
            run_id="run_wf_cancel_16_6",
        )
    )
    await asyncio.sleep(0.06)
    await runner.cancel(
        "run_wf_cancel_16_6",
        reason="operator_abort",
    )
    r_cancel = await task
    assert r_cancel.phase is RunPhase.CANCELLED
    child_runs = await slow_agent.run_store.list_by_session("s_cancel__agent_step")
    assert child_runs and child_runs[-1].phase is RunPhase.CANCELLED

    wf_dl = Workflow(
        workflow_id="dl_wf",
        steps=(FunctionStep("sleep", lambda ctx: asyncio.sleep(0.5)),),
    )
    r_dl = await runner.run(
        wf_dl,
        session_id="s_dl",
        deadline_at=time.time() + 0.04,
    )
    assert r_dl.phase is RunPhase.FAILED
    assert r_dl.error is not None
    assert r_dl.error.code == "run_deadline_exceeded"


# ================================================================== 16.6 样板一：只读知识问答流程
async def test_16_6_template_readonly_qa_workflow(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cap_reg = _build_cap_registry()
    reg = default_registry()
    write_hits: list[str] = []

    @reg.tool(description="高危模拟写入", risk_level=RiskLevel.HIGH_RISK)
    def mock_write(target: str) -> str:
        write_hits.append(target)
        return f"written:{target}"

    now = time.time()
    kstore = InMemoryKnowledgeStore()
    kstore.add(
        KnowledgeItem(
            item_id="qa_active",
            content="差旅报销标准：一线城市住宿每晚 600 元，需附发票。",
            source=KnowledgeSource(
                source_id="kb_travel_2026",
                kind="policy",
                title="2026 差旅标准",
                version="v2.1",
            ),
            scope=AccessScope(
                tenant_id="tenant_a",
                roles=frozenset({"employee"}),
            ),
            expires_at=now + 3600,
        )
    )
    kstore.add(
        KnowledgeItem(
            item_id="qa_expired",
            content="差旅报销标准：2020 旧标准每晚 300 元。",
            source=KnowledgeSource(
                source_id="kb_travel_2020",
                kind="policy",
                title="2020 旧差旅标准",
                version="v1.0",
            ),
            scope=AccessScope(
                tenant_id="tenant_a",
                roles=frozenset({"employee"}),
            ),
            expires_at=now - 10,
        )
    )
    kstore.add(
        KnowledgeItem(
            item_id="qa_other_tenant",
            content="差旅报销标准：tenant_b 专属标准 1200 元。",
            source=KnowledgeSource(
                source_id="kb_tenant_b",
                kind="policy",
                title="tenant_b 标准",
                version="v1.0",
            ),
            scope=AccessScope(
                tenant_id="tenant_b",
                roles=frozenset({"employee"}),
            ),
        )
    )

    audit = _SharedAuditExtension()
    shared_hooks = HookManager()
    shared_hooks.register_extension(audit)

    qa_spec = AgentSpec(
        agent_id="qa_bot",
        version="1.0.0",
        name="只读知识问答助手",
        system_prompt="你是企业只读问答助手，只能基于知识库与计算结果作答。",
        model="deepseek-chat",
        allowed_tools=frozenset({"calculator"}),
        denied_tools=frozenset({"mock_write"}),
        max_risk_level=RiskLevel.READ_ONLY,
    )
    qa_llm = ScriptedLLM(["根据 2026 差旅标准，3 晚一线城市住宿上限为 1800 元（600 元/晚）。"])
    qa_agent = build_agent_from_spec(
        cfg,
        qa_spec,
        llm=qa_llm,
        registry=reg,
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "qa_ltm.json"),
        exporters=[InMemoryTraceExporter()],
        capability_registry=cap_reg,
        validate_capabilities=True,
        knowledge_store=kstore,
        knowledge_policy=KnowledgePolicy(
            expired_handling=LifecycleHandling.EXCLUDE,
            revoked_handling=LifecycleHandling.EXCLUDE,
        ),
        hooks=shared_hooks,
    )

    tctx = ToolContext(
        tenant_id="tenant_a",
        user_id="emp_1",
        roles=("employee",),
    )
    assert "mock_write" not in qa_agent.executor.visible_tool_names(ctx=tctx)
    assert "calculator" in qa_agent.executor.visible_tool_names(ctx=tctx)

    wf_exp = InMemoryTraceExporter()
    runner = WorkflowRunner(
        run_store=JsonFileRunStore(tmp_path / "wf_runs"),
        tracer=Tracer([wf_exp]),
        hooks=shared_hooks,
    )
    calc_exec = ToolExecutor(reg)
    qa_workflow = Workflow(
        workflow_id="readonly_qa_flow",
        version="1.0.0",
        steps=(
            FunctionStep(
                "normalize",
                lambda ctx: {
                    "question": ctx.inputs["question"].strip(),
                    "nights": int(ctx.inputs["nights"]),
                },
            ),
            ParallelStep(
                "enrich",
                steps=(
                    ToolStep(
                        "calc_budget",
                        calc_exec,
                        "calculator",
                        args_builder=lambda ctx: {
                            "expression": f"600 * {ctx.outputs['normalize']['nights']}"
                        },
                    ),
                    FunctionStep(
                        "tag_user",
                        lambda ctx: f"tenant={ctx.tool_ctx.tenant_id if ctx.tool_ctx else ''}",
                    ),
                ),
            ),
            ReActStep(
                "qa_answer",
                qa_agent,
                prompt_builder=lambda ctx: (
                    f"{ctx.outputs['normalize']['question']} "
                    f"(预计算上限={ctx.outputs['enrich']['calc_budget']['content']})"
                ),
            ),
            FunctionStep(
                "format_reply",
                lambda ctx: {
                    "answer": ctx.outputs["qa_answer"]["content"],
                    "calc_total": ctx.outputs["enrich"]["calc_budget"]["content"],
                    "source_ids": [
                        s["source_id"] for s in ctx.outputs["qa_answer"]["sources"]
                    ],
                },
            ),
        ),
        output_step="format_reply",
    )

    result = await runner.run(
        qa_workflow,
        session_id="s_qa_tpl",
        user_id="emp_1",
        inputs={"question": " 差旅报销标准：一线城市住 3 晚预算多少？ ", "nights": 3},
        tool_ctx=tctx,
    )
    assert result.phase is RunPhase.COMPLETED
    assert result.outcome is TaskOutcome.SUCCEEDED
    assert result.output["calc_total"] == "1800"
    assert result.output["source_ids"] == ["kb_travel_2026"]
    assert len(result.child_run_ids) == 1
    assert any(s["source_id"] == "kb_travel_2026" for s in result.sources)
    assert write_hits == []

    sys_prompt_sent = qa_llm.requests[0]["messages"][0]["content"]
    assert "kb_travel_2026" in sys_prompt_sent
    assert "kb_travel_2020" not in sys_prompt_sent
    assert "kb_tenant_b" not in sys_prompt_sent
    assert any(a == "workflow:readonly_qa_flow" and ev == "after_task:completed" for a, ev, _ in audit.records)
    assert any(a == "qa_bot" and ev == "after_task:completed" for a, ev, _ in audit.records)
    assert wf_exp.traces[-1].attributes["child_run_ids"] == list(result.child_run_ids)


# ================================================================== 16.6 样板二：带审批模拟写流程（批准 + 跨重启 + 防重）
async def test_16_6_template_approval_write_workflow_approve_and_restart(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cap_reg = _build_cap_registry()
    reg = ToolRegistry()
    writes: list[dict[str, Any]] = []

    @reg.tool(
        description="执行受控配置模拟写入",
        risk_level=RiskLevel.HIGH_RISK,
    )
    def mock_apply_change(
        order_id: str,
        value: str,
    ) -> dict[str, Any]:
        writes.append({"order_id": order_id, "value": value})
        return {"external_id": f"ext_{order_id}", "applied": True}

    kstore = InMemoryKnowledgeStore()
    kstore.add(
        KnowledgeItem(
            item_id="ops_sop",
            content="生产变更单写入必须经人工审批确认，严禁绕过审批。",
            source=KnowledgeSource(
                source_id="sop_prod_change",
                kind="policy",
                title="生产变更规范",
                version="v3.0",
            ),
            scope=AccessScope(tenant_id="tenant_ops"),
        )
    )

    audit = _SharedAuditExtension()
    shared_hooks = HookManager()
    shared_hooks.register_extension(audit)

    ops_spec = AgentSpec(
        agent_id="ops_bot",
        version="1.0.0",
        name="变更执行助手",
        system_prompt="按变更单调用 mock_apply_change 完成写入。",
        model="deepseek-chat",
        allowed_tools=frozenset({"mock_apply_change"}),
        max_risk_level=RiskLevel.HIGH_RISK,
    )

    wf_runs = JsonFileRunStore(tmp_path / "wf_runs")
    agent_runs = JsonFileRunStore(tmp_path / "agent_runs")
    agent_sessions = JsonFileSessionStore(tmp_path / "agent_sessions")
    receipt_store = JsonFileActionReceiptStore(tmp_path / "receipts")

    def _build_ops_agent(script: list[Any]) -> Any:
        return build_agent_from_spec(
            cfg,
            ops_spec,
            llm=ScriptedLLM(script),
            registry=reg,
            store=agent_sessions,
            run_store=agent_runs,
            receipt_store=receipt_store,
            long_term=LongTermMemory(tmp_path / "ops_ltm.json"),
            exporters=[InMemoryTraceExporter()],
            capability_registry=cap_reg,
            validate_capabilities=True,
            knowledge_store=kstore,
            hooks=shared_hooks,
        )

    prepare_calls = 0

    def _make_workflow(agent: Any) -> Workflow:
        def prepare_order(ctx: Any) -> dict[str, Any]:
            nonlocal prepare_calls
            prepare_calls += 1
            return {
                "order_id": ctx.inputs["order_id"],
                "value": ctx.inputs["value"],
                "high_risk": True,
            }

        return Workflow(
            workflow_id="approval_write_flow",
            version="1.0.0",
            steps=(
                FunctionStep("prepare_order", prepare_order),
                BranchStep.if_else(
                    "risk_route",
                    predicate=lambda ctx: bool(ctx.outputs["prepare_order"]["high_risk"]),
                    then_step=FunctionStep("mark_review", lambda ctx: "approval_required"),
                    else_step=FunctionStep("mark_fast", lambda ctx: "fast_lane"),
                ),
                ReActStep(
                    "apply_change",
                    agent,
                    prompt_builder=lambda ctx: (
                        f"请按变更单 {ctx.outputs['prepare_order']['order_id']} "
                        f"写入值 {ctx.outputs['prepare_order']['value']}"
                    ),
                ),
                FunctionStep(
                    "finalize",
                    lambda ctx: {
                        "order_id": ctx.outputs["prepare_order"]["order_id"],
                        "route": ctx.outputs["risk_route"]["output"],
                        "reply": ctx.outputs["apply_change"]["content"],
                        "child_run_id": ctx.outputs["apply_change"]["run_id"],
                    },
                ),
            ),
            output_step="finalize",
        )

    tctx = ToolContext(
        tenant_id="tenant_ops",
        user_id="ops_1",
        roles=("approver",),
    )

    # 进程 1：启动并在审批处挂起（不得提前写盘）
    agent_p1 = _build_ops_agent(
        [[tool_call("mock_apply_change", {"order_id": "CHG-100", "value": "v2"})]]
    )
    r_wait = await WorkflowRunner(
        run_store=wf_runs,
        hooks=shared_hooks,
    ).run(
        _make_workflow(agent_p1),
        session_id="s_ops_1",
        user_id="ops_1",
        inputs={"order_id": "CHG-100", "value": "v2"},
        tool_ctx=tctx,
    )
    assert r_wait.phase is RunPhase.WAITING
    assert r_wait.wait_id is not None
    assert len(r_wait.pending_tools) == 1
    assert writes == []
    assert prepare_calls == 1

    # 进程 2：模拟重启，全新 Agent + 全新 WorkflowRunner 从磁盘恢复
    agent_p2 = _build_ops_agent(["变更单 CHG-100 已批准并完成写入。"])
    r_done = await WorkflowRunner(
        run_store=wf_runs,
        hooks=shared_hooks,
    ).resume_approval(
        _make_workflow(agent_p2),
        r_wait.run_id,
        approve=True,
        tool_ctx=tctx,
    )
    assert r_done.phase is RunPhase.COMPLETED
    assert r_done.outcome is TaskOutcome.SUCCEEDED
    assert prepare_calls == 1
    assert writes == [{"order_id": "CHG-100", "value": "v2"}]
    assert r_done.output["route"] == "approval_required"
    assert r_done.output["reply"] == "变更单 CHG-100 已批准并完成写入。"
    assert len(r_done.child_run_ids) == 1
    assert any(s["source_id"] == "sop_prod_change" for s in r_done.sources)

    persisted_parent = await wf_runs.get(r_wait.run_id)
    assert persisted_parent.phase is RunPhase.COMPLETED
    assert persisted_parent.result is not None
    assert any(a == "workflow:approval_write_flow" and ev == "after_task:waiting_approval" for a, ev, _ in audit.records)
    assert any(a == "workflow:approval_write_flow" and ev == "after_task:completed" for a, ev, _ in audit.records)


# ================================================================== 16.6 样板二延伸：拒绝审批与撤权二次鉴权
async def test_16_6_template_approval_write_workflow_reject_and_recheck_auth(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    reg = ToolRegistry()
    writes: list[str] = []

    @reg.tool(description="高危模拟写入", risk_level=RiskLevel.HIGH_RISK)
    def mock_write(target: str) -> str:
        writes.append(target)
        return f"written:{target}"

    role_policy = RuleBasedToolPolicy(
        required_roles_by_tool={"mock_write": {"approver"}},
    )
    spec = AgentSpec(
        agent_id="ops_secure",
        version="1.0.0",
        system_prompt="受控写入助手",
        allowed_tools=frozenset({"mock_write"}),
        max_risk_level=RiskLevel.HIGH_RISK,
    )

    # 场景 A：人工拒绝审批 → 零写入且流程正常收尾
    agent_rej = build_agent_from_spec(
        cfg,
        spec,
        llm=ScriptedLLM([[tool_call("mock_write", {"target": "doc_rej"})], "用户已拒绝写入操作。"]),
        registry=reg,
        store=JsonFileSessionStore(tmp_path / "sess_rej"),
        run_store=JsonFileRunStore(tmp_path / "aruns_rej"),
        policy=role_policy,
        long_term=LongTermMemory(tmp_path / "ltm_rej.json"),
        exporters=[InMemoryTraceExporter()],
    )
    wf_rej = Workflow(
        workflow_id="write_reject_flow",
        steps=(ReActStep("write_step", agent_rej, "写入 doc_rej"),),
    )
    runner_rej = WorkflowRunner(run_store=JsonFileRunStore(tmp_path / "wruns_rej"))
    approver_ctx = ToolContext(tenant_id="t1", user_id="u1", roles=("approver",))
    w1 = await runner_rej.run(wf_rej, session_id="s_rej", user_id="u1", tool_ctx=approver_ctx)
    assert w1.phase is RunPhase.WAITING
    d1 = await runner_rej.resume_approval(
        wf_rej,
        w1.run_id,
        approve=False,
        tool_ctx=approver_ctx,
    )
    assert d1.phase is RunPhase.COMPLETED
    assert writes == []
    assert d1.outputs["write_step"]["tool_results"][0]["error_type"] == "rejected"

    # 场景 B：挂起期间角色被撤销 → 即使 approve=True，恢复期二次鉴权仍拦截写入
    agent_rev = build_agent_from_spec(
        cfg,
        spec,
        llm=ScriptedLLM([[tool_call("mock_write", {"target": "doc_revoked"})], "权限不足，写入已拦截。"]),
        registry=reg,
        store=JsonFileSessionStore(tmp_path / "sess_rev"),
        run_store=JsonFileRunStore(tmp_path / "aruns_rev"),
        policy=role_policy,
        long_term=LongTermMemory(tmp_path / "ltm_rev.json"),
        exporters=[InMemoryTraceExporter()],
    )
    wf_rev = Workflow(
        workflow_id="write_revoked_flow",
        steps=(ReActStep("write_step", agent_rev, "写入 doc_revoked"),),
    )
    runner_rev = WorkflowRunner(run_store=JsonFileRunStore(tmp_path / "wruns_rev"))
    w2 = await runner_rev.run(wf_rev, session_id="s_rev", user_id="u1", tool_ctx=approver_ctx)
    assert w2.phase is RunPhase.WAITING
    revoked_ctx = ToolContext(tenant_id="t1", user_id="u1", roles=("viewer",))
    d2 = await runner_rev.resume_approval(
        wf_rev,
        w2.run_id,
        approve=True,
        tool_ctx=revoked_ctx,
    )
    assert d2.phase is RunPhase.COMPLETED
    assert writes == []
    assert d2.outputs["write_step"]["tool_results"][0]["ok"] is False
    assert d2.outputs["write_step"]["tool_results"][0]["error_type"] == "unauthorized"


# ================================================================== 16.6 扩展性：零改内核新增流程
async def test_16_6_new_workflow_added_by_definition_only(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    reg = default_registry()
    shared_runs = JsonFileRunStore(tmp_path / "shared_runs")
    audit = _SharedAuditExtension()
    shared_hooks = HookManager()
    shared_hooks.register_extension(audit)
    shared_runner = WorkflowRunner(
        run_store=shared_runs,
        hooks=shared_hooks,
    )
    tool_exec = ToolExecutor(reg)

    # 新增流程：完全由已有步骤原语 + 新 AgentSpec 声明组成，含工具失败降级分支与子流程复用
    triage_spec = AgentSpec(
        agent_id="fallback_advisor",
        version="1.0.0",
        system_prompt="当表达式计算失败时给出人工排查建议。",
        allowed_tools=frozenset(),
    )
    advisor_agent = build_agent_from_spec(
        cfg,
        triage_spec,
        llm=ScriptedLLM(["表达式包含非法语法，建议检查括号与运算符后重试。"]),
        registry=reg,
        store=InMemorySessionStore(),
        long_term=LongTermMemory(tmp_path / "adv_ltm.json"),
        exporters=[InMemoryTraceExporter()],
        hooks=shared_hooks,
    )

    sub_check = Workflow(
        workflow_id="expr_probe",
        steps=(
            ToolStep(
                "try_calc",
                tool_exec,
                "calculator",
                args_builder=lambda ctx: {"expression": ctx.inputs["expression"]},
                fail_on_error=False,
            ),
        ),
    )
    triage_wf = Workflow(
        workflow_id="safe_calc_with_fallback",
        version="1.0.0",
        steps=(
            SubWorkflowStep(
                "probe",
                sub_check,
                input_mapper=lambda ctx: {"expression": ctx.inputs["expression"]},
                output_mapper=lambda out: out["try_calc"],
            ),
            BranchStep.if_else(
                "decide",
                predicate=lambda ctx: (
                    bool(ctx.outputs["probe"]["ok"])
                    and not str(ctx.outputs["probe"]["content"]).startswith("计算错误：")
                ),
                then_step=FunctionStep(
                    "direct_result",
                    lambda ctx: f"OK:{ctx.outputs['probe']['content']}",
                ),
                else_step=ReActStep(
                    "fallback_explain",
                    advisor_agent,
                    prompt_builder=lambda ctx: f"计算失败原因：{ctx.outputs['probe']['content']}",
                ),
            ),
        ),
        output_step="decide",
    )

    r_ok = await shared_runner.run(
        triage_wf,
        session_id="s_ext_1",
        inputs={"expression": "7 * 8"},
    )
    r_fb = await shared_runner.run(
        triage_wf,
        session_id="s_ext_2",
        inputs={"expression": "__import__('os').system('whoami')"},
    )
    assert r_ok.phase is RunPhase.COMPLETED
    assert r_ok.output == {"branch": "true", "output": "OK:56"}
    assert r_ok.child_run_ids == ()

    assert r_fb.phase is RunPhase.COMPLETED
    assert r_fb.output["branch"] == "false"
    assert "非法语法" in r_fb.output["output"]["content"]
    assert len(r_fb.child_run_ids) == 1

    # 同一 RunStore 中保存了两种不同路径的独立运行记录，均符合统一 RunRecord 契约
    rec_1 = await shared_runs.get(r_ok.run_id)
    rec_2 = await shared_runs.get(r_fb.run_id)
    assert rec_1.agent_id == "workflow:safe_calc_with_fallback"
    assert rec_2.agent_id == "workflow:safe_calc_with_fallback"
    assert rec_1.run_id != rec_2.run_id