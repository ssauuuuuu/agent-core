"""分布式租约锁、fencing token 防脑裂写、异步任务队列、Pub/Sub SSE 与多 Worker 池。"""
from __future__ import annotations

import asyncio
import copy
import inspect
import sqlite3
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from agent.engine.events import AgentEvent
from agent.run_state import RunRecord
from agent.run_store import RunStore


class LeaseExpiredError(RuntimeError):
    """租约已过期或已被其他 Worker 接管时抛出。"""


class FencingTokenRejectedError(RuntimeError):
    """僵尸 Worker 携带过期 fencing_token 试图写入状态时抛出，阻断脑裂双写。"""

    def __init__(
        self,
        run_id: str,
        presented_token: int,
        current_token: int,
    ) -> None:
        self.run_id = run_id
        self.presented_token = presented_token
        self.current_token = current_token
        super().__init__(
            f"运行 {run_id} 拒绝过期 fencing_token={presented_token} (当前有效={current_token})"
        )


@dataclass(frozen=True)
class RunLease:
    """单次执行权分布式租约凭证（含单调递增 fencing_token）。"""

    run_id: str
    owner_id: str
    fencing_token: int
    acquired_at: float
    expires_at: float


@runtime_checkable
class DistributedRunLock(Protocol):
    """分布式运行租约锁协议：互斥获取、心跳续租、释放与 fencing_token 核验。"""

    async def acquire(
        self,
        run_id: str,
        owner_id: str,
        *,
        ttl_seconds: float = 30.0,
    ) -> RunLease | None: ...

    async def renew(
        self,
        lease: RunLease,
        *,
        ttl_seconds: float = 30.0,
    ) -> RunLease: ...

    async def release(self, lease: RunLease) -> bool: ...

    async def current_fencing_token(self, run_id: str) -> int: ...


class InMemoryDistributedRunLock:
    """线程安全离线分布式租约锁仿真器（支持可注入 clock，无真实等待验证租约过期接管）。"""

    def __init__(self, *, clock: Callable[[], float] = time.time) -> None:
        self.clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, RunLease] = {}
        self._tokens: dict[str, int] = {}

    async def acquire(
        self,
        run_id: str,
        owner_id: str,
        *,
        ttl_seconds: float = 30.0,
    ) -> RunLease | None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须 > 0")
        now = self.clock()
        with self._lock:
            existing = self._leases.get(run_id)
            if existing is not None and existing.expires_at > now:
                return None
            next_token = self._tokens.get(run_id, 0) + 1
            self._tokens[run_id] = next_token
            lease = RunLease(
                run_id=run_id,
                owner_id=owner_id,
                fencing_token=next_token,
                acquired_at=now,
                expires_at=now + ttl_seconds,
            )
            self._leases[run_id] = lease
            return lease

    async def renew(
        self,
        lease: RunLease,
        *,
        ttl_seconds: float = 30.0,
    ) -> RunLease:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds 必须 > 0")
        now = self.clock()
        with self._lock:
            existing = self._leases.get(lease.run_id)
            if (
                existing is None
                or existing.owner_id != lease.owner_id
                or existing.fencing_token != lease.fencing_token
                or existing.expires_at <= now
            ):
                raise LeaseExpiredError(
                    f"租约已失效，无法续租 run_id={lease.run_id}, owner={lease.owner_id}"
                )
            renewed = RunLease(
                run_id=lease.run_id,
                owner_id=lease.owner_id,
                fencing_token=lease.fencing_token,
                acquired_at=lease.acquired_at,
                expires_at=now + ttl_seconds,
            )
            self._leases[lease.run_id] = renewed
            return renewed

    async def release(self, lease: RunLease) -> bool:
        with self._lock:
            existing = self._leases.get(lease.run_id)
            if (
                existing is not None
                and existing.owner_id == lease.owner_id
                and existing.fencing_token == lease.fencing_token
            ):
                self._leases.pop(lease.run_id, None)
                return True
            return False

    async def current_fencing_token(self, run_id: str) -> int:
        with self._lock:
            return self._tokens.get(run_id, 0)


class SqliteDistributedRunLock:
    """基于共享 SQLite 数据库的跨进程真实事务租约锁（带单调 fencing_token）。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db_path = str(db_path)
        self.clock = clock
        self._lock = threading.Lock()
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def _init_table(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS run_leases (
                        run_id          TEXT PRIMARY KEY,
                        owner_id        TEXT,
                        fencing_token   INTEGER NOT NULL DEFAULT 0,
                        acquired_at     DOUBLE PRECISION NOT NULL DEFAULT 0,
                        expires_at      DOUBLE PRECISION NOT NULL DEFAULT 0
                    )
                    """
                )
            finally:
                conn.close()

    def _acquire_sync(self, run_id: str, owner_id: str, ttl_seconds: float) -> RunLease | None:
        now = self.clock()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT owner_id, fencing_token, expires_at FROM run_leases WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is not None and row[0] is not None and float(row[2]) > now:
                    conn.execute("ROLLBACK")
                    return None
                next_token = (int(row[1]) if row is not None else 0) + 1
                exp = now + ttl_seconds
                conn.execute(
                    """
                    INSERT INTO run_leases (run_id, owner_id, fencing_token, acquired_at, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        owner_id = excluded.owner_id,
                        fencing_token = excluded.fencing_token,
                        acquired_at = excluded.acquired_at,
                        expires_at = excluded.expires_at
                    """,
                    (run_id, owner_id, next_token, now, exp),
                )
                conn.execute("COMMIT")
                return RunLease(
                    run_id=run_id,
                    owner_id=owner_id,
                    fencing_token=next_token,
                    acquired_at=now,
                    expires_at=exp,
                )
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _renew_sync(self, lease: RunLease, ttl_seconds: float) -> RunLease:
        now = self.clock()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT owner_id, fencing_token, expires_at FROM run_leases WHERE run_id = ?",
                    (lease.run_id,),
                ).fetchone()
                if (
                    row is None
                    or row[0] != lease.owner_id
                    or int(row[1]) != lease.fencing_token
                    or float(row[2]) <= now
                ):
                    conn.execute("ROLLBACK")
                    raise LeaseExpiredError(f"租约已失效: {lease.run_id}")
                exp = now + ttl_seconds
                conn.execute(
                    "UPDATE run_leases SET expires_at = ? WHERE run_id = ?",
                    (exp, lease.run_id),
                )
                conn.execute("COMMIT")
                return RunLease(
                    run_id=lease.run_id,
                    owner_id=lease.owner_id,
                    fencing_token=lease.fencing_token,
                    acquired_at=lease.acquired_at,
                    expires_at=exp,
                )
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _release_sync(self, lease: RunLease) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                cur = conn.execute(
                    "UPDATE run_leases SET owner_id = NULL, expires_at = 0 WHERE run_id = ? AND owner_id = ? AND fencing_token = ?",
                    (lease.run_id, lease.owner_id, lease.fencing_token),
                )
                conn.execute("COMMIT")
                return cur.rowcount > 0
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()

    def _token_sync(self, run_id: str) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT fencing_token FROM run_leases WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                return int(row[0]) if row is not None else 0
            finally:
                conn.close()

    async def acquire(self, run_id: str, owner_id: str, *, ttl_seconds: float = 30.0) -> RunLease | None:
        return await asyncio.to_thread(self._acquire_sync, run_id, owner_id, ttl_seconds)

    async def renew(self, lease: RunLease, *, ttl_seconds: float = 30.0) -> RunLease:
        return await asyncio.to_thread(self._renew_sync, lease, ttl_seconds)

    async def release(self, lease: RunLease) -> bool:
        return await asyncio.to_thread(self._release_sync, lease)

    async def current_fencing_token(self, run_id: str) -> int:
        return await asyncio.to_thread(self._token_sync, run_id)


class RedisDistributedRunLock:
    """生产级 Redis 分布式租约锁（延迟导入 redis，采用单调自增 fencing_token）。"""

    def __init__(self, redis_url: str, *, key_prefix: str = "agent_core:lease:") -> None:
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("RedisDistributedRunLock 需要安装可选依赖 redis") from exc
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix

    def _lock_key(self, run_id: str) -> str:
        return f"{self._prefix}lock:{run_id}"

    def _token_key(self, run_id: str) -> str:
        return f"{self._prefix}token:{run_id}"

    _LUA_ACQUIRE = """
if redis.call('EXISTS', KEYS[1]) == 1 then
    return nil
end
local token = redis.call('INCR', KEYS[2])
redis.call('SET', KEYS[1], ARGV[1] .. ':' .. tostring(token), 'PX', tonumber(ARGV[2]))
return token
"""
    _LUA_RENEW = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then
    return 0
end
return redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[2]))
"""
    _LUA_RELEASE = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then
    return 0
end
return redis.call('DEL', KEYS[1])
"""

    async def acquire(self, run_id: str, owner_id: str, *, ttl_seconds: float = 30.0) -> RunLease | None:
        now = time.time()
        ttl_ms = max(1, int(ttl_seconds * 1000))
        token = await asyncio.to_thread(
            self._client.eval,
            self._LUA_ACQUIRE,
            2,
            self._lock_key(run_id),
            self._token_key(run_id),
            owner_id,
            ttl_ms,
        )
        if token is None:
            return None
        return RunLease(
            run_id=run_id,
            owner_id=owner_id,
            fencing_token=int(token),
            acquired_at=now,
            expires_at=now + ttl_seconds,
        )

    async def renew(self, lease: RunLease, *, ttl_seconds: float = 30.0) -> RunLease:
        expected = f"{lease.owner_id}:{lease.fencing_token}"
        ttl_ms = max(1, int(ttl_seconds * 1000))
        ok = await asyncio.to_thread(
            self._client.eval,
            self._LUA_RENEW,
            1,
            self._lock_key(lease.run_id),
            expected,
            ttl_ms,
        )
        if not ok:
            raise LeaseExpiredError(f"Redis 租约已失效: {lease.run_id}")
        return RunLease(
            run_id=lease.run_id,
            owner_id=lease.owner_id,
            fencing_token=lease.fencing_token,
            acquired_at=lease.acquired_at,
            expires_at=time.time() + ttl_seconds,
        )

    async def release(self, lease: RunLease) -> bool:
        expected = f"{lease.owner_id}:{lease.fencing_token}"
        deleted = await asyncio.to_thread(
            self._client.eval,
            self._LUA_RELEASE,
            1,
            self._lock_key(lease.run_id),
            expected,
        )
        return bool(deleted)

    async def current_fencing_token(self, run_id: str) -> int:
        raw = await asyncio.to_thread(self._client.get, self._token_key(run_id))
        return int(raw) if raw is not None else 0


class FencedCheckpointWriter:
    """受 fencing_token 保护的状态写入器：任何持旧令牌的僵尸 Worker 写入一律拒绝。"""

    def __init__(
        self,
        run_store: RunStore,
        lock: DistributedRunLock,
    ) -> None:
        self.run_store = run_store
        self.lock = lock

    async def save_record(
        self,
        record: RunRecord,
        lease: RunLease,
    ) -> None:
        current_token = await self.lock.current_fencing_token(record.run_id)
        if lease.fencing_token < current_token:
            raise FencingTokenRejectedError(
                record.run_id,
                lease.fencing_token,
                current_token,
            )
        if record.checkpoint is None:
            record.checkpoint = {}
        record.checkpoint["fencing_token"] = lease.fencing_token
        record.checkpoint["worker_id"] = lease.owner_id
        record.updated_at = time.time()
        await self.run_store.save(record)

    async def save_checkpoint(
        self,
        run_id: str,
        checkpoint_patch: dict[str, Any],
        lease: RunLease,
    ) -> RunRecord:
        current_token = await self.lock.current_fencing_token(run_id)
        if lease.fencing_token < current_token:
            raise FencingTokenRejectedError(
                run_id,
                lease.fencing_token,
                current_token,
            )
        record = await self.run_store.get(run_id)
        merged = dict(record.checkpoint or {})
        merged.update(copy.deepcopy(checkpoint_patch))
        merged["fencing_token"] = lease.fencing_token
        merged["worker_id"] = lease.owner_id
        record.checkpoint = merged
        record.updated_at = time.time()
        await self.run_store.save(record)
        return record


@dataclass
class QueuedTask:
    """网关入队、由后台无状态 Worker 消费的任务单。"""

    run_id: str
    session_id: str
    kind: str = "start"  # "start" | "resume"
    payload: dict[str, Any] = field(default_factory=dict)
    job_id: str = field(default_factory=lambda: f"job_{uuid.uuid4().hex[:14]}")
    enqueued_at: float = field(default_factory=time.time)
    attempts: int = 0


@runtime_checkable
class TaskQueue(Protocol):
    """异步任务队列协议（内存 / Redis Streams 统一抽象）。"""

    async def enqueue(self, task: QueuedTask) -> str: ...
    async def dequeue(self, worker_id: str, *, timeout: float = 0.05) -> QueuedTask | None: ...
    async def ack(self, job_id: str) -> None: ...
    async def nack(self, job_id: str, *, requeue: bool = True) -> None: ...


class InMemoryTaskQueue:
    """多 Worker 离线共享异步任务队列（支持 ack / nack 重回队尾）。"""

    def __init__(self) -> None:
        self._queue: deque[QueuedTask] = deque()
        self._inflight: dict[str, QueuedTask] = {}
        self._event = asyncio.Event()

    async def enqueue(self, task: QueuedTask) -> str:
        self._queue.append(copy.deepcopy(task))
        self._event.set()
        return task.job_id

    async def dequeue(
        self,
        worker_id: str,
        *,
        timeout: float = 0.05,
    ) -> QueuedTask | None:
        if not self._queue:
            self._event.clear()
            try:
                await asyncio.wait_for(self._event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                return None
        if not self._queue:
            return None
        task = self._queue.popleft()
        task.attempts += 1
        self._inflight[task.job_id] = task
        return copy.deepcopy(task)

    async def ack(self, job_id: str) -> None:
        self._inflight.pop(job_id, None)

    async def nack(self, job_id: str, *, requeue: bool = True) -> None:
        task = self._inflight.pop(job_id, None)
        if task is not None and requeue:
            self._queue.append(task)
            self._event.set()

    def pending_count(self) -> int:
        return len(self._queue)


@runtime_checkable
class EventPubSub(Protocol):
    """跨节点 SSE 事件广播协议（支持网关与后台 Worker 解耦）。"""

    async def publish(self, run_id: str, event: AgentEvent) -> None: ...
    async def close_channel(self, run_id: str) -> None: ...
    def subscribe(self, run_id: str) -> AsyncIterator[AgentEvent]: ...


class InMemoryEventPubSub:
    """内存版 Pub/Sub SSE 扇出器：支持多个网关实例同时订阅同一 run_id 事件流。"""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[AgentEvent | None]]] = {}
        self._history: dict[str, list[AgentEvent]] = {}
        self._closed: set[str] = set()

    async def publish(self, run_id: str, event: AgentEvent) -> None:
        self._history.setdefault(run_id, []).append(event)
        for q in list(self._subscribers.get(run_id, ())):
            await q.put(event)

    async def close_channel(self, run_id: str) -> None:
        self._closed.add(run_id)
        for q in list(self._subscribers.get(run_id, ())):
            await q.put(None)

    async def subscribe(
        self,
        run_id: str,
        *,
        replay_history: bool = True,
    ) -> AsyncIterator[AgentEvent]:
        q: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        if replay_history:
            for old in self._history.get(run_id, ()):
                q.put_nowait(old)
            if run_id in self._closed:
                q.put_nowait(None)
        self._subscribers.setdefault(run_id, []).append(q)
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item
        finally:
            subs = self._subscribers.get(run_id)
            if subs and q in subs:
                subs.remove(q)


@dataclass
class WorkerExecutionContext:
    """传递给 Worker 执行回调的上下文对象（含租约、围栏写器与事件广播）。"""

    worker_id: str
    task: QueuedTask
    lease: RunLease
    run_store: RunStore
    writer: FencedCheckpointWriter
    pubsub: EventPubSub

    async def save_checkpoint(self, patch: dict[str, Any]) -> RunRecord:
        return await self.writer.save_checkpoint(
            self.task.run_id,
            patch,
            self.lease,
        )

    async def emit(self, event: AgentEvent) -> None:
        await self.pubsub.publish(self.task.run_id, event)


WorkerHandler = Callable[[WorkerExecutionContext], Awaitable[None] | None]


class GatewayDispatcher:
    """API 网关调度前端：只做入队与订阅 Pub/Sub SSE，不占用网关进程执行长任务。"""

    def __init__(
        self,
        queue: TaskQueue,
        pubsub: EventPubSub,
    ) -> None:
        self.queue = queue
        self.pubsub = pubsub

    async def submit(
        self,
        *,
        run_id: str,
        session_id: str,
        payload: dict[str, Any] | None = None,
        kind: str = "start",
    ) -> QueuedTask:
        task = QueuedTask(
            run_id=run_id,
            session_id=session_id,
            kind=kind,
            payload=dict(payload or {}),
        )
        await self.queue.enqueue(task)
        return task

    def stream_events(self, run_id: str) -> AsyncIterator[AgentEvent]:
        return self.pubsub.subscribe(run_id)


class BackgroundWorker:
    """无状态后台 Worker：消费队列、抢占 TTL 租约、心跳续租、围栏落盘与崩溃接管。"""

    def __init__(
        self,
        worker_id: str,
        *,
        queue: TaskQueue,
        lock: DistributedRunLock,
        run_store: RunStore,
        pubsub: EventPubSub,
        handler: WorkerHandler,
        lease_ttl_seconds: float = 30.0,
        heartbeat_interval_seconds: float = 5.0,
    ) -> None:
        self.worker_id = worker_id
        self.queue = queue
        self.lock = lock
        self.run_store = run_store
        self.pubsub = pubsub
        self.handler = handler
        self.lease_ttl_seconds = lease_ttl_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.writer = FencedCheckpointWriter(run_store, lock)
        self.processed_runs: list[str] = []
        self.skipped_locked_runs: list[str] = []

    async def process_one(
        self,
        *,
        timeout: float = 0.05,
        simulate_crash: bool = False,
    ) -> str | None:
        """拉取并处理一条队列任务；若 run_id 已被其他 Worker 持锁则直接跳过返回 None。"""
        task = await self.queue.dequeue(self.worker_id, timeout=timeout)
        if task is None:
            return None

        lease = await self.lock.acquire(
            task.run_id,
            self.worker_id,
            ttl_seconds=self.lease_ttl_seconds,
        )
        if lease is None:
            self.skipped_locked_runs.append(task.run_id)
            await self.queue.ack(task.job_id)
            return None

        ctx = WorkerExecutionContext(
            worker_id=self.worker_id,
            task=task,
            lease=lease,
            run_store=self.run_store,
            writer=self.writer,
            pubsub=self.pubsub,
        )

        stop_hb = asyncio.Event()

        async def _heartbeat() -> None:
            nonlocal lease
            while not stop_hb.is_set():
                try:
                    await asyncio.wait_for(
                        stop_hb.wait(),
                        timeout=self.heartbeat_interval_seconds,
                    )
                    break
                except asyncio.TimeoutError:
                    try:
                        lease = await self.lock.renew(
                            lease,
                            ttl_seconds=self.lease_ttl_seconds,
                        )
                        ctx.lease = lease
                    except LeaseExpiredError:
                        break

        hb_task = asyncio.create_task(_heartbeat())
        try:
            raw = self.handler(ctx)
            if inspect.isawaitable(raw):
                await raw
            if simulate_crash:
                # 模拟强杀：不释放租约、不 close_channel、直接把任务重放回队列待租约过期接管
                await self.queue.nack(task.job_id, requeue=True)
                return task.run_id
            await self.queue.ack(task.job_id)
            await self.pubsub.close_channel(task.run_id)
            self.processed_runs.append(task.run_id)
            return task.run_id
        except BaseException:
            if not simulate_crash:
                await self.queue.nack(task.job_id, requeue=True)
                await self.lock.release(lease)
            raise
        finally:
            stop_hb.set()
            hb_task.cancel()
            await asyncio.gather(hb_task, return_exceptions=True)
            if not simulate_crash:
                await self.lock.release(lease)
