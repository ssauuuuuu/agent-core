"""共享持久化存储：PostgreSQL / SQLite 共享事务库、乐观锁、唯一回执约束与可选 Redis 热缓存。"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Protocol, runtime_checkable

from agent.audit import (
    AuditBundle,
    AuditRecordNotFoundError,
)
from agent.evaluation_record import (
    EvaluationRecordNotFoundError,
    ReplyEvaluationRecord,
    validate_record_id,
)
from agent.memory.store import validate_session_id
from agent.run_state import RunRecord
from agent.run_store import (
    RunNotFoundError,
    RunStoreError,
    _deserialize_run_record,
    _serialize_run_record,
    validate_run_id,
)
from agent.state import SessionState
from agent.tools.receipts import (
    ActionKeyConflictError,
    ActionReceipt,
    validate_action_key,
)

_MIGRATION_FILE = (
    Path(__file__).resolve().parents[2]
    / "migrations"
    / "001_v2_5_shared_storage.sql"
)


class OptimisticLockError(RunStoreError):
    """并发更新命中过期的 row_version 乐观锁时抛出，防止多实例丢更新。"""

    def __init__(
        self,
        run_id: str,
        expected_version: int,
    ) -> None:
        self.run_id = run_id
        self.expected_version = expected_version
        super().__init__(
            f"运行 {run_id} 乐观锁版本冲突: 期望 row_version={expected_version}"
        )


@runtime_checkable
class HotCache(Protocol):
    """可选热缓存协议（内存 / Redis）。"""

    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None: ...
    def delete(self, key: str) -> None: ...


class InMemoryHotCache:
    """线程安全离线热缓存（带 TTL）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, tuple[str, float]] = {}

    def get(self, key: str) -> str | None:
        now = time.time()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            val, exp = entry
            if now >= exp:
                self._store.pop(key, None)
                return None
            return val

    def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None:
        with self._lock:
            self._store[key] = (value, time.time() + max(1, ttl_seconds))

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)


class RedisHotCache:
    """基于 redis-py 的热缓存实现（延迟导入 redis，未安装不影响核心功能）。"""

    def __init__(
        self,
        redis_url: str,
        *,
        key_prefix: str = "agent_core:",
    ) -> None:
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("RedisHotCache 需要安装可选依赖 redis") from exc
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix

    def get(self, key: str) -> str | None:
        val = self._client.get(self._prefix + key)
        return str(val) if val is not None else None

    def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None:
        self._client.setex(self._prefix + key, max(1, ttl_seconds), value)

    def delete(self, key: str) -> None:
        self._client.delete(self._prefix + key)


@runtime_checkable
class SqlBackend(Protocol):
    """统一 SQL 数据库后端抽象（支持离线 SQLite 共享文件库与生产 PostgreSQL）。"""

    dialect: str

    def init_schema(self) -> None: ...
    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int: ...
    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> tuple[Any, ...] | None: ...
    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]: ...
    def insert_unique(self, sql: str, params: tuple[Any, ...] = ()) -> bool:
        """执行带主键/唯一约束的插入；成功返回 True，命中唯一约束冲突返回 False。"""


def _load_schema_statements() -> list[str]:
    ddl = _MIGRATION_FILE.read_text(encoding="utf-8")
    stmts: list[str] = []
    for raw in ddl.split(";"):
        lines = [
            line
            for line in raw.splitlines()
            if line.strip() and not line.strip().startswith("--")
        ]
        cleaned = "\n".join(lines).strip()
        if cleaned:
            stmts.append(cleaned)
    return stmts


class SqliteSharedBackend:
    """基于 Python 标准库 sqlite3 的多实例共享 SQL 后端（支持真实事务、WAL 与 UNIQUE 约束）。"""

    dialect: str = "sqlite"

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._shared_mem_conn: sqlite3.Connection | None = None
        if self.db_path == ":memory:":
            self._shared_mem_conn = sqlite3.connect(
                ":memory:",
                check_same_thread=False,
                isolation_level=None,
            )
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._shared_mem_conn is not None:
                yield self._shared_mem_conn
                return
            conn = sqlite3.connect(
                self.db_path,
                timeout=30.0,
                check_same_thread=False,
                isolation_level=None,
            )
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA busy_timeout=10000;")
                yield conn
            finally:
                conn.close()

    def init_schema(self) -> None:
        stmts = _load_schema_statements()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in stmts:
                    conn.execute(stmt)
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(sql, params)
                rowcount = cur.rowcount
                conn.execute("COMMIT")
                return rowcount
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def insert_unique(self, sql: str, params: tuple[Any, ...] = ()) -> bool:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(sql, params)
                conn.execute("COMMIT")
                return True
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                return False
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            row = cur.fetchone()
            return tuple(row) if row is not None else None

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._connect() as conn:
            cur = conn.execute(sql, params)
            return [tuple(r) for r in cur.fetchall()]


class PsycopgBackend:
    """生产级 PostgreSQL 后端（延迟导入 psycopg v3，自动将 ? 占位符转为 %s）。"""

    dialect: str = "postgresql"

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("PsycopgBackend 需要安装可选依赖 psycopg[binary,pool]") from exc
        self._psycopg = psycopg
        self.dsn = dsn
        self.init_schema()

    @staticmethod
    def _adapt_sql(sql: str) -> str:
        return sql.replace("?", "%s")

    def init_schema(self) -> None:
        stmts = _load_schema_statements()
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                for stmt in stmts:
                    cur.execute(stmt)
            conn.commit()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(self._adapt_sql(sql), params)
                rc = cur.rowcount
            conn.commit()
            return rc

    def insert_unique(self, sql: str, params: tuple[Any, ...] = ()) -> bool:
        with self._psycopg.connect(self.dsn) as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute(self._adapt_sql(sql), params)
                conn.commit()
                return True
            except self._psycopg.errors.UniqueViolation:
                conn.rollback()
                return False

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(self._adapt_sql(sql), params)
                row = cur.fetchone()
                return tuple(row) if row is not None else None

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._psycopg.connect(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(self._adapt_sql(sql), params)
                return [tuple(r) for r in cur.fetchall()]


class PostgresSessionStore:
    """共享 SQL 会话存储（实现 SessionStore 协议，支持可选热缓存与租户归属）。"""

    def __init__(
        self,
        backend: SqlBackend,
        *,
        cache: HotCache | None = None,
        cache_ttl_seconds: int = 300,
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds

    def _cache_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    def _load_sync(
        self,
        session_id: str,
        *,
        tenant_id: str | None = None,
    ) -> SessionState | None:
        safe_sid = validate_session_id(session_id)
        if self.cache is not None and tenant_id is None:
            cached = self.cache.get(self._cache_key(safe_sid))
            if cached is not None:
                return SessionState.from_record(json.loads(cached))
        if tenant_id is not None:
            row = self.backend.fetchone(
                "SELECT payload_json FROM sessions WHERE session_id = ? AND tenant_id = ?",
                (safe_sid, tenant_id),
            )
        else:
            row = self.backend.fetchone(
                "SELECT payload_json FROM sessions WHERE session_id = ?",
                (safe_sid,),
            )
        if row is None:
            return None
        raw_str = str(row[0])
        if self.cache is not None and tenant_id is None:
            self.cache.set(
                self._cache_key(safe_sid),
                raw_str,
                ttl_seconds=self.cache_ttl_seconds,
            )
        return SessionState.from_record(json.loads(raw_str))

    def _save_sync(
        self,
        state: SessionState,
        *,
        tenant_id: str = "default",
    ) -> None:
        safe_sid = validate_session_id(state.session_id)
        raw_str = json.dumps(state.to_record(), ensure_ascii=False)
        now = time.time()
        rc = self.backend.execute(
            """
            INSERT INTO sessions (session_id, tenant_id, payload_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at
            WHERE sessions.tenant_id = excluded.tenant_id
            """,
            (safe_sid, tenant_id, raw_str, now),
        )
        if rc == 0:
            raise PermissionError(
                f"拒绝跨租户覆盖会话 '{safe_sid}'（调用方租户: {tenant_id}）"
            )
        if self.cache is not None:
            self.cache.set(
                self._cache_key(safe_sid),
                raw_str,
                ttl_seconds=self.cache_ttl_seconds,
            )

    def _delete_sync(self, session_id: str) -> bool:
        safe_sid = validate_session_id(session_id)
        rc = self.backend.execute(
            "DELETE FROM sessions WHERE session_id = ?",
            (safe_sid,),
        )
        if self.cache is not None:
            self.cache.delete(self._cache_key(safe_sid))
        return rc > 0

    def _list_ids_sync(self, *, tenant_id: str | None = None) -> list[str]:
        if tenant_id is not None:
            rows = self.backend.fetchall(
                "SELECT session_id FROM sessions WHERE tenant_id = ? ORDER BY session_id ASC",
                (tenant_id,),
            )
        else:
            rows = self.backend.fetchall(
                "SELECT session_id FROM sessions ORDER BY session_id ASC"
            )
        return [str(r[0]) for r in rows]

    async def load(
        self,
        session_id: str,
        *,
        tenant_id: str | None = None,
    ) -> SessionState | None:
        return await asyncio.to_thread(self._load_sync, session_id, tenant_id=tenant_id)

    async def save(
        self,
        state: SessionState,
        *,
        tenant_id: str = "default",
    ) -> None:
        await asyncio.to_thread(self._save_sync, state, tenant_id=tenant_id)

    async def delete(self, session_id: str) -> bool:
        return await asyncio.to_thread(self._delete_sync, session_id)

    async def list_ids(self, *, tenant_id: str | None = None) -> list[str]:
        return await asyncio.to_thread(self._list_ids_sync, tenant_id=tenant_id)


class PostgresRunStore:
    """共享 SQL 运行存储（实现 RunStore 协议，支持 row_version 乐观锁防并发丢更新）。"""

    def __init__(
        self,
        backend: SqlBackend,
        *,
        cache: HotCache | None = None,
        cache_ttl_seconds: int = 120,
    ) -> None:
        self.backend = backend
        self.cache = cache
        self.cache_ttl_seconds = cache_ttl_seconds

    def _cache_key(self, run_id: str) -> str:
        return f"run:{run_id}"

    @staticmethod
    def _extract_tenant(record: RunRecord, explicit_tenant: str | None = None) -> str:
        if explicit_tenant:
            return explicit_tenant
        if isinstance(record.checkpoint, dict) and record.checkpoint.get("tenant_id"):
            return str(record.checkpoint["tenant_id"])
        return "default"

    def _load_with_version_sync(
        self,
        run_id: str,
        *,
        tenant_id: str | None = None,
    ) -> tuple[RunRecord, int] | None:
        safe_id = validate_run_id(run_id)
        if tenant_id is not None:
            row = self.backend.fetchone(
                "SELECT payload_json, row_version FROM runs WHERE run_id = ? AND tenant_id = ?",
                (safe_id, tenant_id),
            )
        else:
            row = self.backend.fetchone(
                "SELECT payload_json, row_version FROM runs WHERE run_id = ?",
                (safe_id,),
            )
        if row is None:
            return None
        record = _deserialize_run_record(
            json.loads(str(row[0])),
            run_id_hint=safe_id,
        )
        return record, int(row[1])

    def _save_sync(
        self,
        record: RunRecord,
        *,
        expected_row_version: int | None = None,
        tenant_id: str | None = None,
    ) -> int:
        payload = _serialize_run_record(record)
        raw_str = json.dumps(payload, ensure_ascii=False)
        explicit_tenant = tenant_id or (
            str(record.checkpoint["tenant_id"])
            if isinstance(record.checkpoint, dict) and record.checkpoint.get("tenant_id")
            else None
        )
        resolved_tenant = explicit_tenant or "default"

        if expected_row_version is not None:
            if expected_row_version == 0:
                inserted = self.backend.insert_unique(
                    """
                    INSERT INTO runs (run_id, session_id, tenant_id, phase, row_version, created_at, updated_at, payload_json)
                    VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    """,
                    (
                        record.run_id,
                        record.session_id,
                        resolved_tenant,
                        record.phase.value,
                        record.created_at,
                        record.updated_at,
                        raw_str,
                    ),
                )
                if not inserted:
                    raise OptimisticLockError(record.run_id, expected_row_version)
                new_ver = 1
            else:
                if explicit_tenant is not None:
                    rc = self.backend.execute(
                        """
                        UPDATE runs
                        SET session_id = ?, phase = ?, row_version = row_version + 1,
                            updated_at = ?, payload_json = ?
                        WHERE run_id = ? AND row_version = ? AND tenant_id = ?
                        """,
                        (
                            record.session_id,
                            record.phase.value,
                            record.updated_at,
                            raw_str,
                            record.run_id,
                            expected_row_version,
                            explicit_tenant,
                        ),
                    )
                else:
                    rc = self.backend.execute(
                        """
                        UPDATE runs
                        SET session_id = ?, phase = ?, row_version = row_version + 1,
                            updated_at = ?, payload_json = ?
                        WHERE run_id = ? AND row_version = ?
                        """,
                        (
                            record.session_id,
                            record.phase.value,
                            record.updated_at,
                            raw_str,
                            record.run_id,
                            expected_row_version,
                        ),
                    )
                if rc == 0:
                    raise OptimisticLockError(record.run_id, expected_row_version)
                new_ver = expected_row_version + 1
        else:
            if explicit_tenant is not None:
                rc = self.backend.execute(
                    """
                    INSERT INTO runs (run_id, session_id, tenant_id, phase, row_version, created_at, updated_at, payload_json)
                    VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        phase = excluded.phase,
                        row_version = runs.row_version + 1,
                        updated_at = excluded.updated_at,
                        payload_json = excluded.payload_json
                    WHERE runs.tenant_id = excluded.tenant_id
                    """,
                    (
                        record.run_id,
                        record.session_id,
                        explicit_tenant,
                        record.phase.value,
                        record.created_at,
                        record.updated_at,
                        raw_str,
                    ),
                )
                if rc == 0:
                    raise PermissionError(
                        f"拒绝跨租户覆盖运行 '{record.run_id}'（调用方租户: {explicit_tenant}）"
                    )
            else:
                self.backend.execute(
                    """
                    INSERT INTO runs (run_id, session_id, tenant_id, phase, row_version, created_at, updated_at, payload_json)
                    VALUES (?, ?, ?, ?, 1, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        phase = excluded.phase,
                        row_version = runs.row_version + 1,
                        updated_at = excluded.updated_at,
                        payload_json = excluded.payload_json
                    """,
                    (
                        record.run_id,
                        record.session_id,
                        resolved_tenant,
                        record.phase.value,
                        record.created_at,
                        record.updated_at,
                        raw_str,
                    ),
                )
            row = self.backend.fetchone(
                "SELECT row_version FROM runs WHERE run_id = ?",
                (record.run_id,),
            )
            new_ver = int(row[0]) if row is not None else 1

        if self.cache is not None:
            self.cache.delete(self._cache_key(record.run_id))
        return new_ver

    async def load_with_version(
        self,
        run_id: str,
        *,
        tenant_id: str | None = None,
    ) -> tuple[RunRecord, int] | None:
        return await asyncio.to_thread(
            self._load_with_version_sync,
            run_id,
            tenant_id=tenant_id,
        )

    async def save_if_version(
        self,
        record: RunRecord,
        expected_row_version: int,
        *,
        tenant_id: str | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self._save_sync,
            record,
            expected_row_version=expected_row_version,
            tenant_id=tenant_id,
        )

    async def load(
        self,
        run_id: str,
        *,
        tenant_id: str | None = None,
    ) -> RunRecord | None:
        pair = await self.load_with_version(run_id, tenant_id=tenant_id)
        return pair[0] if pair is not None else None

    async def get(
        self,
        run_id: str,
        *,
        tenant_id: str | None = None,
    ) -> RunRecord:
        rec = await self.load(run_id, tenant_id=tenant_id)
        if rec is None:
            raise RunNotFoundError(f"未找到运行记录: {run_id}")
        return rec

    async def save(
        self,
        record: RunRecord,
        *,
        tenant_id: str | None = None,
    ) -> None:
        await asyncio.to_thread(self._save_sync, record, tenant_id=tenant_id)

    async def delete(self, run_id: str) -> bool:
        safe_id = validate_run_id(run_id)
        rc = await asyncio.to_thread(
            self.backend.execute,
            "DELETE FROM runs WHERE run_id = ?",
            (safe_id,),
        )
        if self.cache is not None:
            self.cache.delete(self._cache_key(safe_id))
        return rc > 0

    async def list_ids(self, *, tenant_id: str | None = None) -> list[str]:
        if tenant_id is not None:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT run_id FROM runs WHERE tenant_id = ? ORDER BY run_id ASC",
                (tenant_id,),
            )
        else:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT run_id FROM runs ORDER BY run_id ASC",
            )
        return [str(r[0]) for r in rows]

    async def list_by_session(
        self,
        session_id: str,
        *,
        tenant_id: str | None = None,
    ) -> list[RunRecord]:
        safe_sid = validate_session_id(session_id)
        if tenant_id is not None:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT run_id, payload_json FROM runs WHERE session_id = ? AND tenant_id = ? ORDER BY created_at ASC, run_id ASC",
                (safe_sid, tenant_id),
            )
        else:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT run_id, payload_json FROM runs WHERE session_id = ? ORDER BY created_at ASC, run_id ASC",
                (safe_sid,),
            )
        return [
            _deserialize_run_record(json.loads(str(r[1])), run_id_hint=str(r[0]))
            for r in rows
        ]


class PostgresActionReceiptStore:
    """共享 SQL 动作回执存储（依赖数据库主键 UNIQUE(action_key) 保证并发 claim 仅一方成功）。"""

    def __init__(self, backend: SqlBackend) -> None:
        self.backend = backend

    def _get_sync(self, action_key: str) -> ActionReceipt | None:
        validate_action_key(action_key)
        row = self.backend.fetchone(
            "SELECT payload_json FROM action_receipts WHERE action_key = ?",
            (action_key,),
        )
        if row is None:
            return None
        return ActionReceipt.from_record(
            json.loads(str(row[0])),
            expected_key=action_key,
        )

    def _save_sync(self, receipt: ActionReceipt) -> None:
        validate_action_key(receipt.action_key)
        saved = receipt.clone()
        saved.updated_at = time.time()
        raw_str = json.dumps(saved.to_record(), ensure_ascii=False)
        rc = self.backend.execute(
            """
            INSERT INTO action_receipts
                (action_key, run_id, session_id, tenant_id, tool_name, args_digest, status, created_at, updated_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(action_key) DO UPDATE SET
                run_id = excluded.run_id,
                session_id = excluded.session_id,
                tool_name = excluded.tool_name,
                args_digest = excluded.args_digest,
                status = excluded.status,
                updated_at = excluded.updated_at,
                payload_json = excluded.payload_json
            WHERE action_receipts.tenant_id = excluded.tenant_id
            """,
            (
                saved.action_key,
                saved.run_id,
                saved.session_id,
                saved.tenant_id,
                saved.tool_name,
                saved.args_digest,
                saved.status.value,
                saved.created_at,
                saved.updated_at,
                raw_str,
            ),
        )
        if rc == 0:
            raise PermissionError(
                f"拒绝跨租户覆盖回执 '{saved.action_key}'（调用方租户: {saved.tenant_id}）"
            )

    def _claim_sync(self, receipt: ActionReceipt) -> tuple[ActionReceipt, bool]:
        validate_action_key(receipt.action_key)
        now = time.time()
        fresh = receipt.clone()
        fresh.created_at = now
        fresh.updated_at = now
        raw_str = json.dumps(fresh.to_record(), ensure_ascii=False)
        won = self.backend.insert_unique(
            """
            INSERT INTO action_receipts
                (action_key, run_id, session_id, tenant_id, tool_name, args_digest, status, created_at, updated_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fresh.action_key,
                fresh.run_id,
                fresh.session_id,
                fresh.tenant_id,
                fresh.tool_name,
                fresh.args_digest,
                fresh.status.value,
                fresh.created_at,
                fresh.updated_at,
                raw_str,
            ),
        )
        if won:
            return fresh.clone(), True
        existing = self._get_sync(receipt.action_key)
        if existing is None:
            raise RuntimeError(f"回执 {receipt.action_key} 唯一冲突后读取失败")
        if (
            existing.tenant_id != receipt.tenant_id
            or existing.tool_name != receipt.tool_name
            or existing.args_digest != receipt.args_digest
        ):
            raise ActionKeyConflictError(
                action_key=existing.action_key,
                expected_digest=f"{existing.tenant_id}:{existing.tool_name}:{existing.args_digest}",
                actual_digest=f"{receipt.tenant_id}:{receipt.tool_name}:{receipt.args_digest}",
            )
        return existing, False

    def _list_by_run_sync(self, run_id: str) -> list[ActionReceipt]:
        rows = self.backend.fetchall(
            "SELECT action_key, payload_json FROM action_receipts WHERE run_id = ? ORDER BY created_at ASC, action_key ASC",
            (run_id,),
        )
        return [
            ActionReceipt.from_record(json.loads(str(r[1])), expected_key=str(r[0]))
            for r in rows
        ]

    async def get(self, action_key: str) -> ActionReceipt | None:
        return await asyncio.to_thread(self._get_sync, action_key)

    async def save(self, receipt: ActionReceipt) -> None:
        await asyncio.to_thread(self._save_sync, receipt)

    async def claim(self, receipt: ActionReceipt) -> tuple[ActionReceipt, bool]:
        return await asyncio.to_thread(self._claim_sync, receipt)

    async def list_by_run(self, run_id: str) -> list[ActionReceipt]:
        return await asyncio.to_thread(self._list_by_run_sync, run_id)


class PostgresEvaluationStore:
    """共享 SQL 逐回复评测记录存储（实现 EvaluationRecordStore 协议）。"""

    def __init__(self, backend: SqlBackend) -> None:
        self.backend = backend

    async def save(self, record: ReplyEvaluationRecord) -> None:
        raw_str = json.dumps(record.to_record(), ensure_ascii=False)
        tenant_id = str(record.metadata.get("tenant_id") or "default")
        await asyncio.to_thread(
            self.backend.execute,
            """
            INSERT INTO evaluations
                (evaluation_id, reply_id, run_id, session_id, tenant_id, evaluator_id, created_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(evaluation_id) DO UPDATE SET
                reply_id = excluded.reply_id,
                run_id = excluded.run_id,
                session_id = excluded.session_id,
                tenant_id = excluded.tenant_id,
                evaluator_id = excluded.evaluator_id,
                created_at = excluded.created_at,
                payload_json = excluded.payload_json
            """,
            (
                record.evaluation_id,
                record.reply_id,
                record.run_id,
                record.session_id,
                tenant_id,
                record.evaluator.evaluator_id,
                record.created_at,
                raw_str,
            ),
        )

    async def load(self, evaluation_id: str) -> ReplyEvaluationRecord | None:
        valid_id = validate_record_id(evaluation_id, "evaluation_id")
        row = await asyncio.to_thread(
            self.backend.fetchone,
            "SELECT payload_json FROM evaluations WHERE evaluation_id = ?",
            (valid_id,),
        )
        if row is None:
            return None
        return ReplyEvaluationRecord.from_record(json.loads(str(row[0])))

    async def get(self, evaluation_id: str) -> ReplyEvaluationRecord:
        rec = await self.load(evaluation_id)
        if rec is None:
            raise EvaluationRecordNotFoundError(f"评测记录不存在: {evaluation_id}")
        return rec

    async def list_by_reply(self, reply_id: str) -> list[ReplyEvaluationRecord]:
        valid_reply = validate_record_id(reply_id, "reply_id")
        rows = await asyncio.to_thread(
            self.backend.fetchall,
            "SELECT payload_json FROM evaluations WHERE reply_id = ? ORDER BY created_at ASC, evaluation_id ASC",
            (valid_reply,),
        )
        return [ReplyEvaluationRecord.from_record(json.loads(str(r[0]))) for r in rows]

    async def list_by_run(self, run_id: str) -> list[ReplyEvaluationRecord]:
        rows = await asyncio.to_thread(
            self.backend.fetchall,
            "SELECT payload_json FROM evaluations WHERE run_id = ? ORDER BY created_at ASC, evaluation_id ASC",
            (run_id.strip(),),
        )
        return [ReplyEvaluationRecord.from_record(json.loads(str(r[0]))) for r in rows]

    async def latest_for_reply(
        self,
        reply_id: str,
        *,
        evaluator_id: str | None = None,
    ) -> ReplyEvaluationRecord | None:
        items = await self.list_by_reply(reply_id)
        if evaluator_id is not None:
            target = evaluator_id.strip()
            items = [r for r in items if r.evaluator.evaluator_id == target]
        return items[-1] if items else None


class PostgresAuditStore:
    """共享 SQL 审计包存储（实现 AuditStore 协议，支持跨重启与按租户过滤反查）。"""

    def __init__(self, backend: SqlBackend) -> None:
        self.backend = backend

    async def save(self, bundle: AuditBundle) -> None:
        raw_str = json.dumps(bundle.to_record(), ensure_ascii=False)
        action_keys_str = json.dumps(list(bundle.action_keys), ensure_ascii=False)
        eval_ids_str = json.dumps(list(bundle.evaluation_ids), ensure_ascii=False)
        await asyncio.to_thread(
            self.backend.execute,
            """
            INSERT INTO audits
                (audit_id, run_id, session_id, reply_id, tenant_id, created_at, action_keys_json, eval_ids_json, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(audit_id) DO UPDATE SET
                run_id = excluded.run_id,
                session_id = excluded.session_id,
                reply_id = excluded.reply_id,
                tenant_id = excluded.tenant_id,
                created_at = excluded.created_at,
                action_keys_json = excluded.action_keys_json,
                eval_ids_json = excluded.eval_ids_json,
                payload_json = excluded.payload_json
            """,
            (
                bundle.audit_id,
                bundle.run_id,
                bundle.session_id,
                bundle.reply_id,
                bundle.tenant_id,
                bundle.created_at,
                action_keys_str,
                eval_ids_str,
                raw_str,
            ),
        )

    async def load(
        self,
        audit_id: str,
        *,
        tenant_id: str | None = None,
    ) -> AuditBundle | None:
        safe_id = validate_record_id(audit_id, "audit_id")
        if tenant_id is not None:
            row = await asyncio.to_thread(
                self.backend.fetchone,
                "SELECT payload_json FROM audits WHERE audit_id = ? AND tenant_id = ?",
                (safe_id, tenant_id),
            )
        else:
            row = await asyncio.to_thread(
                self.backend.fetchone,
                "SELECT payload_json FROM audits WHERE audit_id = ?",
                (safe_id,),
            )
        if row is None:
            return None
        return AuditBundle.from_record(json.loads(str(row[0])))

    async def get(
        self,
        audit_id: str,
        *,
        tenant_id: str | None = None,
    ) -> AuditBundle:
        loaded = await self.load(audit_id, tenant_id=tenant_id)
        if loaded is None:
            raise AuditRecordNotFoundError(f"未找到审计记录: {audit_id}")
        return loaded

    async def find_by_run(
        self,
        run_id: str,
        *,
        tenant_id: str | None = None,
    ) -> list[AuditBundle]:
        if tenant_id is not None:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT payload_json FROM audits WHERE run_id = ? AND tenant_id = ? ORDER BY created_at ASC",
                (run_id, tenant_id),
            )
        else:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT payload_json FROM audits WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            )
        return [AuditBundle.from_record(json.loads(str(r[0]))) for r in rows]

    async def find_by_reply(self, reply_id: str) -> list[AuditBundle]:
        rows = await asyncio.to_thread(
            self.backend.fetchall,
            "SELECT payload_json FROM audits WHERE reply_id = ? ORDER BY created_at ASC",
            (reply_id,),
        )
        return [AuditBundle.from_record(json.loads(str(r[0]))) for r in rows]

    async def find_by_action_key(self, action_key: str) -> list[AuditBundle]:
        rows = await asyncio.to_thread(
            self.backend.fetchall,
            "SELECT action_keys_json, payload_json FROM audits ORDER BY created_at ASC",
        )
        matched: list[AuditBundle] = []
        for keys_json, payload_json in rows:
            if action_key in json.loads(str(keys_json)):
                matched.append(AuditBundle.from_record(json.loads(str(payload_json))))
        return matched

    async def find_by_evaluation(self, evaluation_id: str) -> list[AuditBundle]:
        rows = await asyncio.to_thread(
            self.backend.fetchall,
            "SELECT eval_ids_json, payload_json FROM audits ORDER BY created_at ASC",
        )
        matched: list[AuditBundle] = []
        for evals_json, payload_json in rows:
            if evaluation_id in json.loads(str(evals_json)):
                matched.append(AuditBundle.from_record(json.loads(str(payload_json))))
        return matched

    async def list_all(self, *, tenant_id: str | None = None) -> list[AuditBundle]:
        if tenant_id is not None:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT payload_json FROM audits WHERE tenant_id = ? ORDER BY created_at ASC",
                (tenant_id,),
            )
        else:
            rows = await asyncio.to_thread(
                self.backend.fetchall,
                "SELECT payload_json FROM audits ORDER BY created_at ASC",
            )
        return [AuditBundle.from_record(json.loads(str(r[0]))) for r in rows]
