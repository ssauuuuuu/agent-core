"""CLI 交互入口：统一消费 V2.0 AgentClient 与事件流，支持运行查询、三类等待恢复、取消与评测展示。

内置命令：
  /runs                                 列出当前会话全部运行
  /run [run_id]                         查看指定或最近一次运行详情、结果与评分
  /approve <run_id> [y|n]               批准或拒绝处于审批等待中的运行
  /input <run_id> <文本或JSON>          向等待补输入的运行提交补充信息并恢复
  /signal <run_id> <key> [JSON]         向等待外部信号的运行投递回执并恢复
  /cancel [run_id] [原因]               取消等待中或执行中的运行
  /session [id]                         查看或切换会话
  /state                                查看当前会话状态与摘要
  /trace                                查看最近一次 Trace 瀑布图
  /reset                                清空当前会话
  /help                                 查看命令帮助
  exit                                  退出
"""
from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, AsyncIterator

from agent.client import (
    AgentClient,
    RunNotFoundClientError,
    RunStatusView,
)
from agent.config import ConfigError, load_config
from agent.engine import Agent, AgentEvent
from agent.engine.events import (
    APPROVAL_REQUIRED,
    CONTENT_DELTA,
    DONE,
    ERROR,
    RUN_START,
    STEP_START,
    THINKING_DELTA,
    TOOL_CALL_RESULT,
    TOOL_CALL_START,
)
from agent.evaluation_record import JsonFileEvaluationStore
from agent.factory import build_agent
from agent.memory import load_legacy_messages
from agent.observability import setup_logging
from agent.observability.view import render_waterfall
from agent.run_control import RunAlreadyActiveError
from agent.run_wait import WaitKind, WaitMismatchError
from agent.task import TaskRequest

InputReader = Callable[[str], Awaitable[str]]


async def _default_input_reader(prompt: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        input,
        prompt,
    )


async def _migrate_legacy_memory(
    agent: Agent,
    session_id: str = "default",
) -> None:
    """首次启动时自动把阶段 4 遗留的 memory.json 无损迁入新会话存档。"""
    legacy = Path("memory.json")
    state = await agent.get_state(session_id)
    if state.messages or not legacy.exists():
        return
    try:
        msgs = load_legacy_messages(legacy)
        if msgs:
            state.messages = msgs
            await agent.memory.commit(state)
            print(
                f"  [迁移] 已将旧版 memory.json（{len(msgs)} 条消息）导入会话 '{session_id}'"
            )
    except Exception as exc:
        print(f"  [迁移跳过] 读取旧版 memory.json 失败: {exc}")


def format_evaluation(ev_rec: dict[str, Any]) -> str:
    """将单条 ReplyEvaluationRecord 字典格式化为终端可读摘要。"""
    status_val = str(ev_rec.get("status") or "UNKNOWN")
    score = ev_rec.get("overall_score")
    score_text = f" score={score:.2f}" if isinstance(score, (int, float)) else ""
    evaluator = ev_rec.get("evaluator") or {}
    eval_tag = ""
    if evaluator.get("evaluator_id"):
        eval_tag = f" ({evaluator['evaluator_id']}@{evaluator.get('version', '?')})"

    dim_parts: list[str] = []
    for dim in ev_rec.get("dimensions") or []:
        name = dim.get("dimension") or "unknown"
        d_status = dim.get("status") or "?"
        d_score = dim.get("score")
        if isinstance(d_score, (int, float)):
            dim_parts.append(f"{name}={d_status}({d_score:.2f})")
        else:
            dim_parts.append(f"{name}={d_status}")

    extra = f" [{', '.join(dim_parts)}]" if dim_parts else ""
    reason = str(ev_rec.get("undecidable_reason") or "").strip()
    reason_text = f" 原因={reason}" if reason else ""
    return f"{status_val}{score_text}{eval_tag}{extra}{reason_text}"


def format_run_view(
    view: RunStatusView,
    *,
    verbose: bool = False,
) -> str:
    """把 RunStatusView 格式化为终端状态块：包含运行标识、阶段、等待原因、结果与评分。"""
    lines = [
        f"  [运行 {view.run_id}] phase={view.phase.value} session={view.session_id}"
    ]
    if view.wait is not None:
        wait = view.wait
        lines.append(f"  ⏸ 等待中: kind={wait.kind.value} | 原因={wait.prompt}")
        if wait.kind is WaitKind.APPROVAL:
            tools = wait.payload.get("pending_tools") or []
            if tools:
                names = ", ".join(str(t.get("name") or "?") for t in tools)
                lines.append(f"     待审批工具: {names}")
            lines.append(
                f"     恢复提示: /approve {view.run_id} y|n  或  /cancel {view.run_id}"
            )
        elif wait.kind is WaitKind.USER_INPUT:
            req_fields = wait.payload.get("required_fields") or []
            if req_fields:
                lines.append(f"     必填字段: {', '.join(req_fields)}")
            lines.append(
                f"     恢复提示: /input {view.run_id} <内容或JSON>  或  /cancel {view.run_id}"
            )
        elif wait.kind is WaitKind.EXTERNAL_SIGNAL:
            sig_key = wait.payload.get("signal_key") or ""
            lines.append(f"     信号标识: signal_key={sig_key}")
            lines.append(
                f"     恢复提示: /signal {view.run_id} {sig_key} {{\"ok\": true}}  或  /cancel {view.run_id}"
            )

    if view.result is not None:
        res_line = f"  📋 任务结果: outcome={view.result.outcome.value}"
        if view.result.error is not None:
            res_line += (
                f" | error={view.result.error.code}: {view.result.error.message}"
            )
        lines.append(res_line)
        if verbose and view.result.text:
            preview = view.result.text.strip().replace("\n", " ")
            if len(preview) > 160:
                preview = preview[:160] + "..."
            lines.append(f"     回复摘要: {preview}")

    if view.evaluations:
        lines.append(f"  ⭐ 评测评分: {format_evaluation(view.evaluations[-1])}")

    if verbose and view.trace_ids:
        lines.append(f"  🔎 Traces: {', '.join(t[:12] for t in view.trace_ids)}")

    return "\n".join(lines)


def _coerce_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _parse_user_input(
    raw: str,
    required_fields: list[str],
) -> tuple[str | None, dict[str, Any] | None]:
    """解析终端补输入：支持 JSON 对象、key=value 键值对或纯文本（自动匹配单必填字段）。"""
    cleaned = raw.strip()
    if not cleaned:
        return None, None
    if cleaned.startswith("{"):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            raise ValueError("JSON 补输入必须是对象（如 {\"temp_c\": -20}）")
        return None, parsed

    kv_pairs: dict[str, Any] = {}
    tokens = cleaned.split()
    if tokens and all("=" in tok for tok in tokens):
        for tok in tokens:
            k, v = tok.split("=", 1)
            key = k.strip()
            if key:
                kv_pairs[key] = _coerce_scalar(v)
        if kv_pairs:
            return cleaned, kv_pairs

    if len(required_fields) == 1:
        field_name = required_fields[0]
        return cleaned, {field_name: _coerce_scalar(cleaned)}
    return cleaned, None


async def render_event(
    ev: AgentEvent,
    printed_thinking: bool,
    printed_content: bool,
) -> None:
    data = ev.data
    if ev.type == RUN_START:
        rid = str(data.get("run_id") or "")
        tid = str(data.get("trace_id") or "")[:12]
        if rid:
            print(f"  ▶ [运行开始 run={rid} trace={tid}]")
    elif ev.type == STEP_START and data.get("step", 1) > 1:
        label = "收尾总结" if data.get("finalize") else f"第 {data['step']} 步推理"
        print(f"  ↻ [{label}]")
    elif ev.type == THINKING_DELTA:
        if not printed_thinking:
            print(
                "  💭 ",
                end="",
                flush=True,
            )
        print(
            data["delta"],
            end="",
            flush=True,
        )
    elif ev.type == CONTENT_DELTA:
        if not printed_content:
            print(
                "Agent：",
                end="",
                flush=True,
            )
        print(
            data["delta"],
            end="",
            flush=True,
        )
    elif ev.type == TOOL_CALL_START:
        print(
            f"  🔧 调用工具 {data['name']}({data['arguments']}) [{data['status']}]"
        )
    elif ev.type == TOOL_CALL_RESULT:
        mark = "✓" if data["ok"] else f"✗ {data.get('error_type')}"
        print(
            f"  📎 {data['name']} {mark} ({data['duration_ms']:.1f}ms) -> {data['output_preview']}"
        )
    elif ev.type == APPROVAL_REQUIRED:
        if data.get("content") and not printed_content:
            print(f"Agent：{data['content']}")
        print("  ⚠️  检测到高危工具调用，已挂起等待人工审批：")
        for idx, item in enumerate(
            data.get("pending_tools") or [],
            start=1,
        ):
            print(
                f"     {idx}. {item['name']}({item['arguments']})  [risk={item['risk_level']}]"
            )
    elif ev.type == DONE:
        if not printed_content and data.get("content"):
            print(f"Agent：{data['content']}")
        usage = data.get("usage") or {}
        tokens_info = f"tokens={usage.get('total_tokens', '-')}" if usage else ""
        print(
            f"  [完成 steps={data['steps']} {data.get('duration_ms', 0):.0f}ms {tokens_info} trace={str(data.get('trace_id'))[:12]}]"
        )
    elif ev.type == ERROR:
        print(f"  [错误 {data.get('code')}] {data.get('message')}")


async def _render_event_sequence(events: list[AgentEvent]) -> None:
    printed_content = False
    printed_thinking = False
    for ev in events:
        await render_event(
            ev,
            printed_thinking,
            printed_content,
        )
        if ev.type == THINKING_DELTA:
            printed_thinking = True
        elif ev.type == CONTENT_DELTA:
            if printed_thinking:
                print()
                printed_thinking = False
            printed_content = True
        elif ev.type in (TOOL_CALL_START, DONE, ERROR):
            if printed_thinking or printed_content:
                print()
                printed_thinking = False
                printed_content = False
    if printed_thinking or printed_content:
        print()


async def _handle_waiting_run(
    client: AgentClient,
    view: RunStatusView,
    *,
    input_fn: InputReader = _default_input_reader,
) -> RunStatusView:
    """在交互模式下处理挂起运行：支持立即审批、补输入、取消或回车留待稍后处理。"""
    current = view
    while current.is_waiting and current.wait is not None:
        wait = current.wait
        if wait.kind is WaitKind.APPROVAL:
            prompt = (
                f"  运行 {current.run_id} 等待审批 "
                "(y=批准 / n=拒绝 / c=取消 / 直接回车稍后处理): "
            )
            ans = (await input_fn(prompt)).strip().lower()
            if not ans:
                return current
            if ans in ("c", "cancel", "取消"):
                current = await client.cancel(
                    current.run_id,
                    reason="user_cancelled_approval",
                )
                print(format_run_view(current))
                return current
            approve = ans in ("y", "yes", "是", "ok", "1")
            handle = await client.resume(
                current.run_id,
                approve=approve,
            )
            await _render_event_sequence(handle.events)
            current = await handle.status()
            print(format_run_view(current))
        elif wait.kind is WaitKind.USER_INPUT:
            req_fields = list(wait.payload.get("required_fields") or [])
            hint = f"（必填: {', '.join(req_fields)}）" if req_fields else ""
            prompt = (
                f"  请输入补充信息{hint}"
                "（输入 /cancel 取消，直接回车稍后处理）: "
            )
            raw = (await input_fn(prompt)).strip()
            if not raw:
                return current
            if raw.lower() == "/cancel":
                current = await client.cancel(
                    current.run_id,
                    reason="user_cancelled_input",
                )
                print(format_run_view(current))
                return current
            text_val, data_val = _parse_user_input(
                raw,
                req_fields,
            )
            handle = await client.resume(
                current.run_id,
                user_input=text_val,
                input_data=data_val,
            )
            await _render_event_sequence(handle.events)
            current = await handle.status()
            print(format_run_view(current))
        else:
            # EXTERNAL_SIGNAL 由外部系统回调或 /signal 命令触发，不阻塞主循环
            return current
    return current


async def consume_events(
    client: AgentClient,
    events: AsyncIterator[AgentEvent],
    *,
    interactive_wait: bool = True,
    input_fn: InputReader = _default_input_reader,
) -> str | None:
    """消费统一事件流，打印运行状态/结果/评分，并在需要时进入等待交互。"""
    printed_content = False
    printed_thinking = False
    run_id: str | None = None

    async for ev in events:
        if ev.type == RUN_START and ev.data.get("run_id"):
            run_id = str(ev.data["run_id"])
        await render_event(
            ev,
            printed_thinking,
            printed_content,
        )
        if ev.type == THINKING_DELTA:
            printed_thinking = True
        elif ev.type == CONTENT_DELTA:
            if printed_thinking:
                print()
                printed_thinking = False
            printed_content = True
        elif ev.type in (TOOL_CALL_START, DONE, ERROR):
            if printed_thinking or printed_content:
                print()
                printed_thinking = False
                printed_content = False
    if printed_thinking or printed_content:
        print()

    if run_id is None:
        return None

    try:
        view = await client.get_run(run_id)
    except RunNotFoundClientError:
        return run_id

    print(format_run_view(view))
    if view.is_waiting and interactive_wait:
        await _handle_waiting_run(
            client,
            view,
            input_fn=input_fn,
        )
    return run_id


def _print_help() -> None:
    print(
        "  可用命令:\n"
        "    /runs                           列出当前会话全部运行\n"
        "    /run [run_id]                   查看运行详情、等待原因、结果与评分\n"
        "    /approve <run_id> [y|n]         批准或拒绝等待审批的运行\n"
        "    /input <run_id> <内容或JSON>    提交补充输入并恢复运行\n"
        "    /signal <run_id> <key> [JSON]   投递外部信号并恢复运行\n"
        "    /cancel [run_id] [原因]         取消指定或最近一次运行\n"
        "    /session [id]                   查看或切换会话\n"
        "    /state | /trace | /reset | exit"
    )


async def handle_command(
    cmd: str,
    client: AgentClient,
    session_id: str,
    traces_dir: Path,
    *,
    last_run_id: str | None = None,
) -> tuple[str, str | None]:
    """处理 V1.0 与 V2.0 全部斜杠命令，返回更新后的 (session_id, last_run_id)。"""
    parts = cmd.strip().split(maxsplit=1)
    head = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    agent = client.agent

    try:
        if head == "/help":
            _print_help()
        elif head == "/session":
            if not arg:
                ids = await agent.memory.store.list_ids()
                print(f"  当前会话: {session_id}，已有会话: {ids}")
                return session_id, last_run_id
            print(f"  已切换到会话: {arg}")
            return arg, None
        elif head == "/reset":
            await agent.reset(session_id)
            print(f"  会话 '{session_id}' 已清空")
            return session_id, None
        elif head == "/state":
            state = await agent.get_state(session_id)
            print(
                f"  session={state.session_id} status={state.status.value} messages={len(state.messages)}"
            )
            if state.summary:
                print(f"  摘要: {state.summary}")
        elif head == "/trace":
            files = sorted(traces_dir.glob("*.jsonl"))
            if not files:
                print("  暂无 Trace 记录")
            else:
                lines = [
                    ln
                    for ln in files[-1].read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                print(render_waterfall(json.loads(lines[-1])))
        elif head == "/runs":
            views = await client.list_runs(session_id)
            if not views:
                print(f"  会话 '{session_id}' 暂无运行记录")
            else:
                print(f"  会话 '{session_id}' 共有 {len(views)} 条运行记录:")
                for v in views:
                    outcome = v.result.outcome.value if v.result is not None else "-"
                    wait_txt = f" wait={v.wait.kind.value}" if v.wait is not None else ""
                    eval_txt = (
                        f" eval={v.evaluations[-1].get('status')}"
                        if v.evaluations
                        else ""
                    )
                    print(
                        f"    - {v.run_id} | phase={v.phase.value} | outcome={outcome}{wait_txt}{eval_txt}"
                    )
                last_run_id = views[-1].run_id
        elif head == "/run":
            target_id = arg or last_run_id
            if not target_id:
                print("  请提供 run_id，或先执行一次对话/查看 /runs")
                return session_id, last_run_id
            view = await client.get_run(target_id)
            print(
                format_run_view(
                    view,
                    verbose=True,
                )
            )
            last_run_id = view.run_id
        elif head == "/approve":
            tokens = arg.split()
            if not tokens:
                print("  用法: /approve <run_id> [y|n]")
                return session_id, last_run_id
            if len(tokens) == 1 and tokens[0].lower() in ("y", "yes", "n", "no") and last_run_id:
                target_id = last_run_id
                decision_raw = tokens[0].lower()
            else:
                target_id = tokens[0]
                decision_raw = tokens[1].lower() if len(tokens) > 1 else "y"
            approve = decision_raw in ("y", "yes", "true", "1", "是")
            handle = await client.resume(
                target_id,
                approve=approve,
            )
            await _render_event_sequence(handle.events)
            view = await handle.status()
            print(format_run_view(view))
            last_run_id = view.run_id
        elif head == "/input":
            sub = arg.split(maxsplit=1)
            if len(sub) < 2:
                print("  用法: /input <run_id> <内容或JSON>")
                return session_id, last_run_id
            target_id, raw_val = sub[0], sub[1]
            cur = await client.get_run(target_id)
            req_fields = (
                list(cur.wait.payload.get("required_fields") or [])
                if cur.wait is not None
                else []
            )
            text_val, data_val = _parse_user_input(
                raw_val,
                req_fields,
            )
            handle = await client.resume(
                target_id,
                user_input=text_val,
                input_data=data_val,
            )
            await _render_event_sequence(handle.events)
            view = await handle.status()
            print(format_run_view(view))
            last_run_id = view.run_id
        elif head == "/signal":
            sub = arg.split(maxsplit=2)
            if len(sub) < 2:
                print("  用法: /signal <run_id> <signal_key> [JSON对象]")
                return session_id, last_run_id
            target_id, sig_key = sub[0], sub[1]
            sig_data: dict[str, Any] = {}
            if len(sub) == 3 and sub[2].strip():
                parsed = json.loads(sub[2])
                if not isinstance(parsed, dict):
                    raise ValueError("信号数据必须是 JSON 对象")
                sig_data = parsed
            handle = await client.resume(
                target_id,
                signal_key=sig_key,
                signal_data=sig_data,
            )
            await _render_event_sequence(handle.events)
            view = await handle.status()
            print(format_run_view(view))
            last_run_id = view.run_id
        elif head == "/cancel":
            sub = arg.split(maxsplit=1)
            if not sub:
                target_id = last_run_id
                reason = "user_cancelled"
            else:
                target_id = sub[0]
                reason = sub[1].strip() if len(sub) > 1 and sub[1].strip() else "user_cancelled"
            if not target_id:
                print("  用法: /cancel <run_id> [原因]")
                return session_id, last_run_id
            view = await client.cancel(
                target_id,
                reason=reason,
            )
            print(format_run_view(view))
            last_run_id = view.run_id
        else:
            _print_help()
    except (
        RunNotFoundClientError,
        WaitMismatchError,
        RunAlreadyActiveError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"  [提示] {exc}")

    return session_id, last_run_id


async def main_async() -> int:
    setup_logging("WARNING")
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"[配置错误] {exc}")
        return 1

    agent = build_agent(config)
    eval_store = JsonFileEvaluationStore(config.data_dir / "evaluations")
    client = AgentClient(
        agent,
        evaluation_store=eval_store,
    )
    session_id = "default"
    last_run_id: str | None = None
    await _migrate_legacy_memory(
        agent,
        session_id,
    )

    tools_text = ", ".join(agent.executor.registry.names())
    print(f"agent-core CLI 已启动（model={config.model}，工具={tools_text}）")
    print(
        "输入问题开始对话；输入 /runs /run /approve /input /signal /cancel /help 管理运行；输入 exit 结束。"
    )

    try:
        while True:
            try:
                text = await _default_input_reader(f"\n[{session_id}] 你：")
            except (KeyboardInterrupt, EOFError):
                print("\n再见！")
                break
            text = text.strip()
            if not text:
                continue
            if text.lower() == "exit":
                print("再见！")
                break
            if text.startswith("/"):
                session_id, last_run_id = await handle_command(
                    text,
                    client,
                    session_id,
                    config.traces_dir,
                    last_run_id=last_run_id,
                )
                continue
            run_id = await consume_events(
                client,
                client.stream(
                    TaskRequest(
                        session_id=session_id,
                        text=text,
                    )
                ),
            )
            if run_id:
                last_run_id = run_id
    finally:
        await agent.memory.wait_background()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async()))