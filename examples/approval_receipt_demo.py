"""SDK 示例：高危写工具触发 APPROVAL 挂起 → 人工 resume → ActionReceipt 防重回执。

默认离线运行（无需 API Key，使用本地临时目录）：
    python examples/approval_receipt_demo.py

如需连接 .env 中的真实模型运行：
    python examples/approval_receipt_demo.py --live
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, AsyncIterator

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import AgentClient, RunPhase, TaskRequest
from agent.config import Config, load_config
from agent.llm.provider import LLMEvent
from agent.message import ASSISTANT, Message, ToolCallItem
from agent.run_wait import WaitKind
from agent.tools import (
    ActionReceiptStatus,
    JsonFileActionReceiptStore,
    RiskLevel,
    ToolContext,
    ToolRegistry,
)


class _OfflineDemoLLM:
    """仅用于无 API Key 演示的最小离线脚本模型，展示完整审批与防重链路。"""

    def __init__(self) -> None:
        self._step = 0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[LLMEvent]:
        self._step += 1
        if self._step == 1:
            yield LLMEvent(
                type="message_complete",
                message=Message(
                    role=ASSISTANT,
                    content=None,
                    tool_calls=[
                        ToolCallItem(
                            id="tc_refund_1",
                            name="issue_refund",
                            arguments=json.dumps({"order_id": "ORD-1001", "amount": 99.5}),
                        )
                    ],
                ),
            )
            return
        text = "审批已通过，订单 ORD-1001 的 99.5 元退款已完成。"
        yield LLMEvent(type="content_delta", delta=text)
        yield LLMEvent(
            type="message_complete",
            message=Message(role=ASSISTANT, content=text),
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
    ) -> str:
        return "refund demo summary"


async def run_demo(*, live: bool = False) -> None:
    registry = ToolRegistry()
    actual_writes = 0

    @registry.tool(risk_level=RiskLevel.HIGH_RISK, supports_idempotency=True)
    async def issue_refund(order_id: str, amount: float, ctx: ToolContext) -> str:
        """发起订单退款（高危副作用操作，需人工审批并由 ActionReceipt 防重）。"""
        nonlocal actual_writes
        actual_writes += 1
        return (
            f"refunded order={order_id}, amount={amount}, "
            f"action_key={ctx.action_key}, write_seq={actual_writes}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        cfg = (
            load_config()
            if live
            else Config(api_key="offline-demo", data_dir=Path(tmp))
        )
        receipt_store = JsonFileActionReceiptStore(cfg.receipts_dir)
        client = AgentClient.from_config(
            cfg,
            llm=None if live else _OfflineDemoLLM(),
            registry=registry,
            receipt_store=receipt_store,
            background_summary=False,
        )

        # 1. 提交任务：高危写工具自动拦截并挂起为 WAITING (APPROVAL)
        handle = await client.submit(
            TaskRequest(
                session_id="ops_refund_demo",
                text="请调用 issue_refund 工具为订单 ORD-1001 退款 99.5 元。",
            )
        )
        status = await handle.status()
        assert status.phase is RunPhase.WAITING and status.wait is not None
        assert status.wait.kind is WaitKind.APPROVAL
        print(f"[1/3] 挂起等待审批: run_id={handle.run_id}, wait={status.wait.kind.value}")

        # 2. 人工审批通过：沿同一 run_id 恢复执行并落盘 ActionReceipt
        resumed = await handle.resume(approve=True)
        result = await resumed.result(raise_if_not_terminal=True)
        assert result is not None
        receipts = await receipt_store.list_by_run(handle.run_id)
        assert len(receipts) == 1 and receipts[0].status is ActionReceiptStatus.SUCCEEDED
        print(
            f"[2/3] 审批恢复完成: outcome={result.outcome.value}, "
            f"action_key={receipts[0].action_key}, writes={actual_writes}"
        )

        # 3. 模拟中断重试/重复投递（即使更换 tool_call_id）：命中同一回执，杜绝双写
        replay_ctx = ToolContext(session_id="ops_refund_demo", run_id=handle.run_id)
        dup_results = await client.agent.executor.execute_batch(
            [
                ToolCallItem(
                    id="tc_refund_retry_dup",
                    name="issue_refund",
                    arguments=json.dumps({"order_id": "ORD-1001", "amount": 99.5}),
                )
            ],
            replay_ctx,
        )
        assert dup_results[0].ok and dup_results[0].replayed is True
        assert dup_results[0].action_key == receipts[0].action_key
        assert actual_writes == 1
        print(
            f"[3/3] 重复投递防重校验: replayed={dup_results[0].replayed}, "
            f"action_key={dup_results[0].action_key}, writes={actual_writes}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="高危写操作审批挂起与 ActionReceipt 防重示例")
    parser.add_argument(
        "--live",
        action="store_true",
        help="读取 .env 连接真实大模型运行（默认离线演示）",
    )
    args = parser.parse_args()
    asyncio.run(run_demo(live=args.live))


if __name__ == "__main__":
    main()
