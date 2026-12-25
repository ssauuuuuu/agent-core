"""阶段 23 综合联验：定时巡检、并发策略、Webhook 防风暴与验签、脱敏审批外推恢复与 DLQ 重放。"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.client import AgentClient
from agent.engine.core import Agent
from agent.execution_policy import RunBudget
from agent.memory.manager import MemoryManager
from agent.memory.store import InMemorySessionStore
from agent.memory.window import ContextWindowBuilder
from agent.run_state import RunPhase
from agent.run_store import InMemoryRunStore
from agent.run_wait import WaitKind, WaitRecord
from agent.task import TaskRequest
from agent.tools.base import RiskLevel, ToolRegistry
from agent.tools.executor import ToolExecutor
from agent.tools.policy import RuleBasedToolPolicy
from agent.triggers import (
    AgentClientTriggerExecutor,
    ApprovalNotificationDispatcher,
    ConcurrencyPolicy,
    DeadLetterManager,
    DeadLetterStatus,
    InMemoryNotificationChannel,
    JsonFileDeadLetterStore,
    ScheduleKind,
    ServiceAccountContext,
    TriggerFireStatus,
    TriggerScheduler,
    TriggerSpec,
    TriggerValidationError,
    WebhookAuthMode,
    WebhookNotificationChannel,
    WebhookTriggerRouter,
    WebhookTriggerSpec,
    compute_webhook_signature,
    next_cron_timestamp,
)
from app.main import create_app
from tests.conftest import ScriptedLLM, tool_call


def _make_agent(
    responses: list,
    registry: ToolRegistry | None = None,
    policy: RuleBasedToolPolicy | None = None,
) -> Agent:
    return Agent(
        llm=ScriptedLLM(responses),
        executor=ToolExecutor(registry or ToolRegistry(), policy=policy),
        memory=MemoryManager(
            store=InMemorySessionStore(),
            window=ContextWindowBuilder(),
        ),
        run_store=InMemoryRunStore(),
        system_prompt="你是无人值守巡检助手",
    )


async def test_scheduler_cron_interval_concurrency_and_least_privilege() -> None:
    """23.1：Cron/Interval/One-shot 调度、防漂移、三种并发策略、强预算护栏与最小权限拦截。"""
    # Cron 步进
    base = dt.datetime(2026, 12, 24, 8, 7, tzinfo=dt.timezone.utc).timestamp()
    nxt = next_cron_timestamp("*/10 * * * *", base)
    assert dt.datetime.fromtimestamp(nxt, tz=dt.timezone.utc).minute == 10

    svc = ServiceAccountContext(
        service_account_id="patrol_ro",
        tenant_id="ops",
        roles=frozenset({"viewer"}),
        permissions=frozenset({"metrics:read"}),
    )

    class _FakeExec:
        def __init__(self) -> None:
            self.active: set[str] = set()
            self.cancelled: list[str] = []
            self.dispatched: list[tuple[str, TaskRequest]] = []
            self._n = 0

        async def start_run(self, request, *, tool_ctx, budget, deadline_at, spec) -> str:
            self._n += 1
            rid = f"run_{self._n}"
            self.active.add(rid)
            self.dispatched.append((rid, request))
            return rid

        async def is_run_active(self, run_id: str) -> bool:
            return run_id in self.active

        async def cancel_run(self, run_id: str, *, reason: str = "") -> None:
            self.active.discard(run_id)
            self.cancelled.append(run_id)

    base_ts = time.time()
    now = [base_ts]
    fe = _FakeExec()
    sched = TriggerScheduler(fe, clock=lambda: now[0])

    # 未配预算或超时的无人值守触发器拒绝注册
    with pytest.raises(TriggerValidationError):
        sched.register(
            TriggerSpec(
                trigger_id="no_budget",
                schedule_kind=ScheduleKind.INTERVAL,
                interval_seconds=30,
                prompt="巡检",
                service_account=svc,
                deadline_seconds=20,
            )
        )
    with pytest.raises(TriggerValidationError):
        sched.register(
            TriggerSpec(
                trigger_id="no_deadline",
                schedule_kind=ScheduleKind.INTERVAL,
                interval_seconds=30,
                prompt="巡检",
                service_account=svc,
                budget=RunBudget(max_total_tokens=1000),
            )
        )

    budget = RunBudget(max_total_tokens=1000, max_tool_calls=3)
    sched.register(
        TriggerSpec(
            trigger_id="patrol_skip",
            schedule_kind=ScheduleKind.INTERVAL,
            interval_seconds=60,
            prompt="skip",
            service_account=svc,
            concurrency_policy=ConcurrencyPolicy.SKIP,
            budget=budget,
            deadline_seconds=30,
        )
    )
    sched.register(
        TriggerSpec(
            trigger_id="patrol_queue",
            schedule_kind=ScheduleKind.INTERVAL,
            interval_seconds=60,
            prompt="queue",
            service_account=svc,
            concurrency_policy=ConcurrencyPolicy.QUEUE,
            budget=budget,
            deadline_seconds=30,
        )
    )
    sched.register(
        TriggerSpec(
            trigger_id="patrol_cancel",
            schedule_kind=ScheduleKind.INTERVAL,
            interval_seconds=60,
            prompt="cancel",
            service_account=svc,
            concurrency_policy=ConcurrencyPolicy.CANCEL_PREVIOUS,
            budget=budget,
            deadline_seconds=30,
        )
    )
    sched.register(
        TriggerSpec(
            trigger_id="patrol_once",
            schedule_kind=ScheduleKind.ONE_SHOT,
            run_at=base_ts + 60.0,
            prompt="once",
            service_account=svc,
            budget=budget,
            deadline_seconds=30,
        )
    )

    now[0] = base_ts + 68.0  # 故意迟到 8s 验证防漂移
    r1 = await sched.tick()
    assert len(r1) == 4
    assert sched.get_next_fire_at("patrol_skip") == base_ts + 120.0
    assert sched.get_next_fire_at("patrol_once") is None

    now[0] = base_ts + 120.0
    r2 = {r.trigger_id: r for r in await sched.tick()}
    assert r2["patrol_skip"].status is TriggerFireStatus.SKIPPED
    assert r2["patrol_queue"].status is TriggerFireStatus.QUEUED
    assert r2["patrol_cancel"].status is TriggerFireStatus.DISPATCHED
    assert len(fe.cancelled) == 1

    # 上一轮结束后自动消化排队项
    q_first = next(r.run_id for r in r1 if r.trigger_id == "patrol_queue")
    fe.active.discard(q_first)
    now[0] = base_ts + 125.0
    r3 = await sched.tick()
    assert len(r3) == 1 and r3[0].trigger_id == "patrol_queue" and r3[0].status is TriggerFireStatus.DISPATCHED

    # 真实 AgentClient + 服务账号越权工具调用被双门禁拦停
    reg = ToolRegistry()
    called = []

    @reg.tool(risk_level=RiskLevel.HIGH_RISK, required_roles=frozenset({"admin"}))
    def purge_database(target: str) -> str:
        """高危删库。"""
        called.append(target)
        return "purged"

    ag = _make_agent(
        [
            [tool_call("purge_database", {"target": "prod"}, call_id="c1")],
            "无权执行删库，已停止。",
        ],
        registry=reg,
        policy=RuleBasedToolPolicy(max_risk_level=RiskLevel.READ_ONLY),
    )
    sdk = AgentClient(ag)
    real_exec = AgentClientTriggerExecutor(sdk)
    sched_real = TriggerScheduler(real_exec, clock=lambda: now[0])
    sched_real.register(
        TriggerSpec(
            trigger_id="real_patrol",
            schedule_kind=ScheduleKind.ONE_SHOT,
            run_at=base_ts + 130.0,
            prompt="执行巡检",
            service_account=svc,
            budget=budget,
            deadline_seconds=30,
        )
    )
    now[0] = base_ts + 130.0
    recs_real = await sched_real.tick()
    assert recs_real[0].status is TriggerFireStatus.DISPATCHED
    assert called == []


async def test_webhook_auth_storm_dedup_and_external_signal_wakeup() -> None:
    """23.2：Webhook 伪造签名 401/403、1分钟10次告警风暴去重合并及 EXTERNAL_SIGNAL 精准唤醒。"""
    base_ts = time.time()
    now = [base_ts]
    secret = "wh-secret-23-4"
    svc = ServiceAccountContext(
        service_account_id="wh_bot",
        tenant_id="ops",
        roles=frozenset({"responder"}),
        invocation_source="webhook",
    )

    ag = _make_agent(
        [
            "已处理告警 #1",
            "已处理告警 #2",
            "外部信号已处理完成",
        ]
    )
    sdk = AgentClient(ag)

    # 先准备一个处于 EXTERNAL_SIGNAL 等待态的运行
    waiting_rec = await ag.run_lifecycle.create_run("sess_sig_wait")
    await ag.run_lifecycle.start(waiting_rec.run_id)
    await ag.run_wait.suspend(
        waiting_rec.run_id,
        WaitRecord.for_external_signal("iot:door_closed", prompt="等待冷库关门信号"),
    )

    router = WebhookTriggerRouter(client=sdk, clock=lambda: now[0])
    router.register(
        WebhookTriggerSpec(
            trigger_id="temp_alarm",
            secret=secret,
            service_account=svc,
            cooldown_seconds=60.0,
            budget=RunBudget(max_total_tokens=2000, max_tool_calls=5),
            deadline_seconds=60.0,
        )
    )
    router.register(
        WebhookTriggerSpec(
            trigger_id="iot_signal",
            secret="bearer-token-23",
            service_account=svc,
            auth_mode=WebhookAuthMode.BEARER_TOKEN,
            signal_only=True,
        )
    )

    app = create_app(client=sdk, webhook_router=router)
    http = TestClient(app)

    alert_body = json.dumps({"alert_id": "ALARM-42", "summary": "冷库温度异常 8.5°C"}).encode("utf-8")
    assert http.post("/v2/webhooks/temp_alarm", content=alert_body).status_code == 401
    assert (
        http.post(
            "/v2/webhooks/temp_alarm",
            content=alert_body,
            headers={"X-Webhook-Signature": "sha256=invalid"},
        ).status_code
        == 403
    )

    sig = compute_webhook_signature(alert_body, secret)
    run_ids = set()
    dispatched_count = 0
    dedup_count = 0
    for i in range(10):
        now[0] = base_ts + i * 5.0
        resp = http.post(
            "/v2/webhooks/temp_alarm",
            content=alert_body,
            headers={"X-Webhook-Signature": sig},
        )
        assert resp.status_code == 200
        data = resp.json()
        run_ids.add(data["run_id"])
        if data["status"] == "dispatched":
            dispatched_count += 1
        elif data["status"] == "deduplicated":
            dedup_count += 1
    assert dispatched_count == 1
    assert dedup_count == 9
    assert len(run_ids) == 1

    # 冷却窗口结束后新事件重新触发
    now[0] = base_ts + 70.0
    resp_next = http.post(
        "/v2/webhooks/temp_alarm",
        content=alert_body,
        headers={"X-Webhook-Signature": sig},
    )
    assert resp_next.status_code == 200 and resp_next.json()["status"] == "dispatched"

    # Bearer Token 鉴权 + 唤醒等待中 EXTERNAL_SIGNAL 运行
    sig_body = json.dumps(
        {
            "run_id": waiting_rec.run_id,
            "signal_key": "iot:door_closed",
            "signal_data": {"temperature": -18.2},
        }
    ).encode("utf-8")
    assert (
        http.post(
            "/v2/webhooks/iot_signal",
            content=sig_body,
            headers={"Authorization": "Bearer wrong"},
        ).status_code
        == 403
    )
    resp_wake = http.post(
        "/v2/webhooks/iot_signal",
        content=sig_body,
        headers={"Authorization": "Bearer bearer-token-23"},
    )
    assert resp_wake.status_code == 200
    assert resp_wake.json()["status"] == "signal_resumed"
    resumed_view = await sdk.get_run(waiting_rec.run_id)
    assert resumed_view.phase is RunPhase.COMPLETED


async def test_unattended_approval_notification_resume_and_dlq_replay(tmp_path: Path) -> None:
    """23.3 & 23.4：无人值守高危挂起外推脱敏通知 → 外部批准完成闭环，以及连续失败入 DLQ 与重放。"""
    reg = ToolRegistry()
    executed_payouts: list[str] = []

    @reg.tool(risk_level=RiskLevel.HIGH_RISK)
    def issue_refund(order_id: str) -> str:
        """执行高危赔付。"""
        executed_payouts.append(order_id)
        return f"refund_ok:{order_id}"

    ag = _make_agent(
        [
            [tool_call("issue_refund", {"order_id": "ORD-9001"}, call_id="tc_ref_1")],
            "赔付单 ORD-9001 已批准并完成执行。",
        ],
        registry=reg,
    )
    sdk = AgentClient(ag)
    svc = ServiceAccountContext(
        service_account_id="refund_patrol",
        tenant_id="biz",
        roles=frozenset({"refund_bot"}),
    )
    base_ts = time.time()
    now = [base_ts]
    exec_adapter = AgentClientTriggerExecutor(sdk)
    scheduler = TriggerScheduler(exec_adapter, clock=lambda: now[0])
    scheduler.register(
        TriggerSpec(
            trigger_id="auto_refund_patrol",
            schedule_kind=ScheduleKind.ONE_SHOT,
            run_at=base_ts + 10.0,
            prompt="核查待赔付订单 ORD-9001",
            service_account=svc,
            budget=RunBudget(max_total_tokens=3000, max_tool_calls=5),
            deadline_seconds=120.0,
        )
    )

    now[0] = base_ts + 10.0
    fired = await scheduler.tick()
    run_id = fired[0].run_id
    assert run_id is not None
    view_waiting = await sdk.get_run(run_id)
    assert view_waiting.phase is RunPhase.WAITING
    assert view_waiting.wait is not None and view_waiting.wait.kind is WaitKind.APPROVAL
    assert executed_payouts == []

    # 自动发送脱敏审批通知（含手机号与密钥原文均应脱敏）
    ch = InMemoryNotificationChannel("ops_feishu", "feishu")
    notifier = ApprovalNotificationDispatcher(
        [ch],
        resume_base_url="https://ops.example.com",
        clock=lambda: now[0],
    )
    msgs = await notifier.notify_approval_required(
        run_id=run_id,
        wait=view_waiting.wait,
        trigger_id="auto_refund_patrol",
        summary_context={
            "customer_phone": "13812345678",
            "api_key": "sk-secretkey99999",
            "order_id": "ORD-9001",
        },
        tenant_id="biz",
    )
    assert len(msgs) == 1
    assert "13812345678" not in msgs[0].body
    assert "sk-secretkey99999" not in msgs[0].body
    assert "ORD-9001" in msgs[0].body
    assert f"/v2/runs/{run_id}/resume" in (msgs[0].action_url or "")

    # 验证企微/钉钉/飞书报文格式适配无异常
    for kind in ("wecom", "dingtalk", "feishu", "webhook"):
        formatted = WebhookNotificationChannel(f"c_{kind}", "https://hook.test", channel_kind=kind).format_payload(msgs[0])
        assert isinstance(formatted, dict) and formatted

    # 外部运维人员批准后完成无人值守闭环
    resumed_handle = await sdk.resume(run_id, approve=True)
    final_view = await resumed_handle.status()
    assert final_view.phase is RunPhase.COMPLETED
    assert executed_payouts == ["ORD-9001"]

    # 死信治理：连续失败入 JSON 持久化 DLQ 并人工重放成功
    dlq_store = JsonFileDeadLetterStore(tmp_path / "dlq")
    dlq_mgr = DeadLetterManager(
        dlq_store,
        failure_threshold=2,
        notifier=notifier,
        clock=lambda: now[0],
    )
    failed_req = TaskRequest(session_id="sched_fail_1", text="拉取冷链温控日报")
    assert (
        await dlq_mgr.record_failure(
            trigger_id="daily_temp_report",
            source_kind="schedule",
            request=failed_req,
            error_code="upstream_timeout",
            error_message="第1次超时",
        )
        is None
    )
    dlq_entry = await dlq_mgr.record_failure(
        trigger_id="daily_temp_report",
        source_kind="schedule",
        request=failed_req,
        error_code="upstream_timeout",
        error_message="第2次超时 phone=13987654321",
    )
    assert dlq_entry is not None
    assert dlq_entry.status is DeadLetterStatus.OPEN
    assert len(ch.sent) == 2
    assert "13987654321" not in ch.sent[1].body

    # 人工检索并重放
    open_entries = dlq_store.list_entries(status=DeadLetterStatus.OPEN, trigger_id="daily_temp_report")
    assert len(open_entries) == 1
    replayed, new_run_id = await dlq_mgr.replay(
        open_entries[0].entry_id,
        lambda req, entry: f"replayed_{req.session_id}",
    )
    assert replayed.status is DeadLetterStatus.REPLAYED
    assert new_run_id == "replayed_sched_fail_1"
    assert dlq_store.list_entries(status=DeadLetterStatus.OPEN) == []
