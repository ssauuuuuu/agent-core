"""无人值守审批外推通知与死信治理（DLQ）：脱敏审批卡片、多通道适配与失败重放。"""
from __future__ import annotations

import copy
import inspect
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agent.data_policy import (
    DataEgressPolicy,
    DataPurpose,
    EgressContext,
    RuleBasedDataPolicy,
)
from agent.run_wait import WaitKind, WaitRecord
from agent.task import TaskRequest


class DeadLetterStatus(str, Enum):
    """死信条目处置状态。"""

    OPEN = "OPEN"
    REPLAYED = "REPLAYED"
    RESOLVED = "RESOLVED"


@dataclass(frozen=True)
class NotificationMessage:
    """经过脱敏处理的标准化外推通知消息。"""

    title: str
    body: str
    severity: str = "warning"
    action_url: str | None = None
    channel_kind: str = "webhook"
    notification_id: str = field(default_factory=lambda: f"ntf_{uuid.uuid4().hex[:14]}")
    redacted_fields: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_record(self) -> dict[str, Any]:
        return {
            "notification_id": self.notification_id,
            "channel_kind": self.channel_kind,
            "title": self.title,
            "body": self.body,
            "severity": self.severity,
            "action_url": self.action_url,
            "redacted_fields": list(self.redacted_fields),
            "metadata": copy.deepcopy(self.metadata),
            "created_at": self.created_at,
        }


@runtime_checkable
class NotificationChannel(Protocol):
    """通知通道协议（企微 / 钉钉 / 飞书 / 邮件 / Webhook 统一接入）。"""

    channel_name: str
    channel_kind: str

    async def send(self, message: NotificationMessage) -> dict[str, Any]:
        """发送一条已脱敏通知，返回投递回执。"""


class InMemoryNotificationChannel:
    """确定性离线内存通知通道（用于单元测试与本地仿真）。"""

    def __init__(
        self,
        channel_name: str = "in_memory_ops",
        channel_kind: str = "in_memory",
    ) -> None:
        self.channel_name = channel_name
        self.channel_kind = channel_kind
        self.sent: list[NotificationMessage] = []

    async def send(self, message: NotificationMessage) -> dict[str, Any]:
        self.sent.append(message)
        return {
            "ok": True,
            "channel": self.channel_name,
            "notification_id": message.notification_id,
        }


class WebhookNotificationChannel:
    """通用 Webhook 通知适配器（内置企微 / 钉钉 / 飞书 / 通用 JSON 报文格式）。"""

    def __init__(
        self,
        channel_name: str,
        webhook_url: str,
        *,
        channel_kind: str = "webhook",
        timeout: float = 10.0,
    ) -> None:
        self.channel_name = channel_name
        self.webhook_url = webhook_url
        self.channel_kind = channel_kind.lower()
        self.timeout = timeout

    def format_payload(self, message: NotificationMessage) -> dict[str, Any]:
        text = message.body
        if message.action_url:
            text = f"{text}\n恢复审批入口: {message.action_url}"
        if self.channel_kind == "wecom":
            return {
                "msgtype": "markdown",
                "markdown": {"content": f"### {message.title}\n{text}"},
            }
        if self.channel_kind == "dingtalk":
            return {
                "msgtype": "markdown",
                "markdown": {"title": message.title, "text": f"### {message.title}\n{text}"},
            }
        if self.channel_kind == "feishu":
            return {
                "msg_type": "text",
                "content": {"text": f"[{message.title}]\n{text}"},
            }
        return message.to_record()

    async def send(self, message: NotificationMessage) -> dict[str, Any]:
        try:
            import httpx  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("WebhookNotificationChannel 需要安装 httpx") from exc
        payload = self.format_payload(message)
        async with httpx.AsyncClient(timeout=self.timeout) as cli:
            resp = await cli.post(self.webhook_url, json=payload)
            resp.raise_for_status()
            return {"ok": True, "status_code": resp.status_code}


class ApprovalNotificationDispatcher:
    """无人值守外推通知调度器：强制经 DataEgressPolicy 脱敏后再外发审批摘要与恢复链接。"""

    def __init__(
        self,
        channels: list[NotificationChannel],
        *,
        data_policy: DataEgressPolicy | None = None,
        resume_base_url: str = "https://agent.internal",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.channels = list(channels)
        self.data_policy: DataEgressPolicy = (
            data_policy if data_policy is not None else RuleBasedDataPolicy.default_safe()
        )
        self.resume_base_url = resume_base_url.rstrip("/")
        self.clock = clock

    async def _send_redacted(
        self,
        *,
        title: str,
        raw_body: str,
        severity: str,
        action_url: str | None,
        metadata: dict[str, Any],
        tenant_id: str,
    ) -> list[NotificationMessage]:
        delivered: list[NotificationMessage] = []
        for ch in self.channels:
            egress = self.data_policy.enforce(
                {
                    "title": title,
                    "body": raw_body,
                    "metadata": copy.deepcopy(metadata),
                },
                EgressContext(
                    recipient=f"notify:{ch.channel_kind}:{ch.channel_name}",
                    purpose=DataPurpose.AUDIT_EXPORT,
                    tenant_id=tenant_id,
                    user_id="svc:notifier",
                ),
            )
            safe = egress.payload
            msg = NotificationMessage(
                title=str(safe["title"]),
                body=str(safe["body"]),
                severity=severity,
                action_url=action_url,
                channel_kind=ch.channel_kind,
                redacted_fields=tuple(egress.redacted_fields),
                metadata=dict(safe.get("metadata") or {}),
                created_at=self.clock(),
            )
            await ch.send(msg)
            delivered.append(msg)
        return delivered

    async def notify_approval_required(
        self,
        *,
        run_id: str,
        wait: WaitRecord,
        trigger_id: str = "",
        summary_context: dict[str, Any] | None = None,
        tenant_id: str = "default",
    ) -> list[NotificationMessage]:
        if wait.kind is not WaitKind.APPROVAL:
            raise ValueError(f"notify_approval_required 仅处理 APPROVAL 等待，实际为 {wait.kind.value}")
        pending_tools = wait.payload.get("pending_tools") or []
        tool_names = [
            str(t.get("name") or t.get("tool_name") or "unknown")
            for t in pending_tools
            if isinstance(t, dict)
        ] or list(wait.payload.get("tool_call_ids") or [])
        resume_url = f"{self.resume_base_url}/v2/runs/{run_id}/resume?wait_id={wait.wait_id}"
        ctx_str = ""
        if summary_context:
            ctx_str = "\n上下文摘要: " + json.dumps(
                summary_context,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        raw_body = (
            f"无人值守运行 {run_id}（触发器: {trigger_id or 'manual'}）触发高危审批挂起。\n"
            f"等待标识: {wait.wait_id}\n"
            f"待审批动作: {', '.join(tool_names)}\n"
            f"说明: {wait.prompt}"
            f"{ctx_str}"
        )
        return await self._send_redacted(
            title=f"[待审批] 无人值守任务 {trigger_id or run_id}",
            raw_body=raw_body,
            severity="warning",
            action_url=resume_url,
            metadata={
                "run_id": run_id,
                "wait_id": wait.wait_id,
                "trigger_id": trigger_id,
                "tool_names": tool_names,
                "summary_context": copy.deepcopy(summary_context or {}),
            },
            tenant_id=tenant_id,
        )

    async def notify_dead_letter(
        self,
        entry: DeadLetterEntry,
        *,
        tenant_id: str = "default",
    ) -> list[NotificationMessage]:
        raw_body = (
            f"触发器 {entry.trigger_id} 连续失败 {entry.attempt_count} 次，已转入死信队列。\n"
            f"死信 ID: {entry.entry_id}\n"
            f"错误码: {entry.error_code}\n"
            f"错误详情: {entry.error_message}"
        )
        return await self._send_redacted(
            title=f"[死信告警] 触发器 {entry.trigger_id} 执行失败",
            raw_body=raw_body,
            severity="critical",
            action_url=f"{self.resume_base_url}/v2/dlq/{entry.entry_id}",
            metadata={
                "entry_id": entry.entry_id,
                "trigger_id": entry.trigger_id,
                "error_code": entry.error_code,
                "attempt_count": entry.attempt_count,
            },
            tenant_id=tenant_id,
        )


@dataclass
class DeadLetterEntry:
    """死信条目：保存完整 TaskRequest、错误摘要与重放追踪状态。"""

    trigger_id: str
    source_kind: str
    task_request: dict[str, Any]
    error_code: str
    error_message: str
    attempt_count: int = 1
    status: DeadLetterStatus = DeadLetterStatus.OPEN
    entry_id: str = field(default_factory=lambda: f"dlq_{uuid.uuid4().hex[:14]}")
    first_failed_at: float = field(default_factory=time.time)
    last_failed_at: float = field(default_factory=time.time)
    replayed_run_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "trigger_id": self.trigger_id,
            "source_kind": self.source_kind,
            "task_request": copy.deepcopy(self.task_request),
            "error_code": self.error_code,
            "error_message": self.error_message,
            "attempt_count": self.attempt_count,
            "status": self.status.value,
            "first_failed_at": self.first_failed_at,
            "last_failed_at": self.last_failed_at,
            "replayed_run_id": self.replayed_run_id,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> DeadLetterEntry:
        return cls(
            entry_id=str(raw["entry_id"]),
            trigger_id=str(raw["trigger_id"]),
            source_kind=str(raw.get("source_kind", "schedule")),
            task_request=dict(raw["task_request"]),
            error_code=str(raw.get("error_code", "unknown_error")),
            error_message=str(raw.get("error_message", "")),
            attempt_count=int(raw.get("attempt_count", 1)),
            status=DeadLetterStatus(raw.get("status", DeadLetterStatus.OPEN.value)),
            first_failed_at=float(raw.get("first_failed_at", 0.0)),
            last_failed_at=float(raw.get("last_failed_at", 0.0)),
            replayed_run_id=raw.get("replayed_run_id"),
            metadata=dict(raw.get("metadata") or {}),
        )


@runtime_checkable
class DeadLetterStore(Protocol):
    """死信持久化存储协议。"""

    def save(self, entry: DeadLetterEntry) -> None: ...
    def get(self, entry_id: str) -> DeadLetterEntry | None: ...
    def list_entries(
        self,
        *,
        status: DeadLetterStatus | None = None,
        trigger_id: str | None = None,
    ) -> list[DeadLetterEntry]: ...


class InMemoryDeadLetterStore:
    def __init__(self) -> None:
        self._items: dict[str, DeadLetterEntry] = {}

    def save(self, entry: DeadLetterEntry) -> None:
        self._items[entry.entry_id] = copy.deepcopy(entry)

    def get(self, entry_id: str) -> DeadLetterEntry | None:
        item = self._items.get(entry_id)
        return copy.deepcopy(item) if item is not None else None

    def list_entries(
        self,
        *,
        status: DeadLetterStatus | None = None,
        trigger_id: str | None = None,
    ) -> list[DeadLetterEntry]:
        out: list[DeadLetterEntry] = []
        for item in self._items.values():
            if status is not None and item.status is not status:
                continue
            if trigger_id is not None and item.trigger_id != trigger_id:
                continue
            out.append(copy.deepcopy(item))
        return sorted(out, key=lambda x: x.last_failed_at)


class JsonFileDeadLetterStore:
    """单机 JSON 文件原子落盘死信存储。"""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, entry_id: str) -> Path:
        return self.directory / f"{entry_id}.json"

    def save(self, entry: DeadLetterEntry) -> None:
        target = self._path(entry.entry_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(entry.to_record(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, target)

    def get(self, entry_id: str) -> DeadLetterEntry | None:
        path = self._path(entry_id)
        if not path.exists():
            return None
        return DeadLetterEntry.from_record(json.loads(path.read_text(encoding="utf-8")))

    def list_entries(
        self,
        *,
        status: DeadLetterStatus | None = None,
        trigger_id: str | None = None,
    ) -> list[DeadLetterEntry]:
        out: list[DeadLetterEntry] = []
        for path in sorted(self.directory.glob("*.json")):
            entry = DeadLetterEntry.from_record(json.loads(path.read_text(encoding="utf-8")))
            if status is not None and entry.status is not status:
                continue
            if trigger_id is not None and entry.trigger_id != trigger_id:
                continue
            out.append(entry)
        return sorted(out, key=lambda x: x.last_failed_at)


class DeadLetterManager:
    """死信治理器：记录连续失败、达到阈值自动入 DLQ 并外推告警、支持人工检索与重放。"""

    def __init__(
        self,
        store: DeadLetterStore | None = None,
        *,
        failure_threshold: int = 2,
        notifier: ApprovalNotificationDispatcher | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold 必须 >= 1")
        self.store: DeadLetterStore = store or InMemoryDeadLetterStore()
        self.failure_threshold = failure_threshold
        self.notifier = notifier
        self.clock = clock
        self._consecutive_failures: dict[str, int] = {}

    def record_success(self, trigger_id: str) -> None:
        self._consecutive_failures.pop(trigger_id, None)

    async def record_failure(
        self,
        *,
        trigger_id: str,
        source_kind: str,
        request: TaskRequest,
        error_code: str,
        error_message: str,
        tenant_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> DeadLetterEntry | None:
        count = self._consecutive_failures.get(trigger_id, 0) + 1
        self._consecutive_failures[trigger_id] = count
        if count < self.failure_threshold:
            return None

        now = self.clock()
        entry = DeadLetterEntry(
            trigger_id=trigger_id,
            source_kind=source_kind,
            task_request=request.to_record(),
            error_code=error_code,
            error_message=error_message,
            attempt_count=count,
            first_failed_at=now,
            last_failed_at=now,
            metadata=dict(metadata or {}),
        )
        self.store.save(entry)
        self._consecutive_failures[trigger_id] = 0
        if self.notifier is not None:
            await self.notifier.notify_dead_letter(entry, tenant_id=tenant_id)
        return entry

    async def replay(
        self,
        entry_id: str,
        replay_fn: Callable[[TaskRequest, DeadLetterEntry], str | Awaitable[str]],
    ) -> tuple[DeadLetterEntry, str]:
        entry = self.store.get(entry_id)
        if entry is None:
            raise KeyError(f"未找到死信条目: {entry_id}")
        req = TaskRequest.from_record(entry.task_request)
        raw = replay_fn(req, entry)
        new_run_id = await raw if inspect.isawaitable(raw) else raw
        entry.status = DeadLetterStatus.REPLAYED
        entry.replayed_run_id = new_run_id
        self.store.save(entry)
        return entry, new_run_id
