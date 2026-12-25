"""多租户隔离、令牌桶限流、并发隔离与日/月 Token/费用硬配额熔断。"""
from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

from agent.audit import AuditBundle
from agent.hooks import (
    BaseExtension,
    HookContext,
    HookDecision,
    HookFailureMode,
)
from agent.run_state import RunRecord
from agent.storage.postgres import (
    PostgresAuditStore,
    PostgresRunStore,
    PostgresSessionStore,
)


class TenantAccessDeniedError(PermissionError):
    """跨租户越权访问资源（Run / Session / Knowledge / Artifact / Audit）时抛出。"""

    def __init__(
        self,
        *,
        caller_tenant_id: str,
        resource_tenant_id: str,
        resource_kind: str = "resource",
        resource_id: str = "",
    ) -> None:
        self.code = "tenant_access_denied"
        self.caller_tenant_id = caller_tenant_id
        self.resource_tenant_id = resource_tenant_id
        super().__init__(
            f"租户 '{caller_tenant_id}' 无权访问属于租户 '{resource_tenant_id}' 的 {resource_kind} ({resource_id})"
        )


class RateLimitExceededError(RuntimeError):
    """命中租户令牌桶限流时抛出（对应 HTTP 429）。"""

    def __init__(
        self,
        tenant_id: str,
        *,
        retry_after_seconds: float,
    ) -> None:
        self.code = "rate_limit_exceeded"
        self.status_code = 429
        self.tenant_id = tenant_id
        self.retry_after_seconds = max(0.0, retry_after_seconds)
        super().__init__(
            f"租户 '{tenant_id}' 触发速率限制，请在 {self.retry_after_seconds:.2f}s 后重试"
        )


class ConcurrencyLimitExceededError(RuntimeError):
    """命中租户最大并发槽位上限时抛出（对应 HTTP 429）。"""

    def __init__(
        self,
        tenant_id: str,
        *,
        max_concurrency: int,
    ) -> None:
        self.code = "concurrency_limit_exceeded"
        self.status_code = 429
        self.tenant_id = tenant_id
        self.max_concurrency = max_concurrency
        super().__init__(
            f"租户 '{tenant_id}' 已达并发上限 ({max_concurrency})"
        )


class QuotaExceededError(RuntimeError):
    """命中租户日/月 Token 或费用硬配额熔断时抛出（对应 HTTP 429）。"""

    def __init__(
        self,
        tenant_id: str,
        *,
        period: str,
        dimension: str,
        used: float,
        limit: float,
    ) -> None:
        self.code = "quota_exceeded"
        self.status_code = 429
        self.tenant_id = tenant_id
        self.period = period
        self.dimension = dimension
        self.used = used
        self.limit = limit
        super().__init__(
            f"租户 '{tenant_id}' 超出{period}度 {dimension} 配额: 已用 {used} / 上限 {limit}"
        )


def assert_tenant_access(
    *,
    caller_tenant_id: str,
    resource_tenant_id: str,
    resource_kind: str = "resource",
    resource_id: str = "",
) -> None:
    """强制校验资源归属租户与调用方租户严格一致。"""
    caller = (caller_tenant_id or "").strip()
    owner = (resource_tenant_id or "").strip()
    if not caller or caller != owner:
        raise TenantAccessDeniedError(
            caller_tenant_id=caller,
            resource_tenant_id=owner,
            resource_kind=resource_kind,
            resource_id=resource_id,
        )


@dataclass(frozen=True)
class TenantQuotaPolicy:
    """单个租户的并发、速率与日/月成本配额策略。"""

    tenant_id: str = "default"
    max_concurrency: int = 10
    rate_limit_per_second: float = 10.0
    burst_capacity: int = 20
    daily_token_limit: int | None = None
    monthly_token_limit: int | None = None
    daily_cost_usd_limit: float | None = None
    monthly_cost_usd_limit: float | None = None
    cost_per_1k_tokens_usd: float = 0.002

    def __post_init__(self) -> None:
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency 必须 >= 1")
        if self.rate_limit_per_second <= 0 or self.burst_capacity < 1:
            raise ValueError("rate_limit_per_second 必须 > 0 且 burst_capacity >= 1")


@dataclass
class _BucketState:
    tokens: float
    last_refill: float


@dataclass
class _UsageBucket:
    day_key: str
    month_key: str
    daily_tokens: int = 0
    monthly_tokens: int = 0
    daily_cost_usd: float = 0.0
    monthly_cost_usd: float = 0.0


class TenantGovernor:
    """多租户并发隔离、令牌桶限流与日/月 Token/费用硬配额总控器。"""

    def __init__(
        self,
        *,
        default_policy: TenantQuotaPolicy | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.default_policy = default_policy or TenantQuotaPolicy()
        self.clock = clock
        self._lock = threading.Lock()
        self._policies: dict[str, TenantQuotaPolicy] = {}
        self._buckets: dict[str, _BucketState] = {}
        self._active_concurrency: dict[str, int] = {}
        self._usage: dict[str, _UsageBucket] = {}

    def set_policy(self, policy: TenantQuotaPolicy) -> None:
        with self._lock:
            self._policies[policy.tenant_id] = policy
            self._buckets.pop(policy.tenant_id, None)

    def get_policy(self, tenant_id: str) -> TenantQuotaPolicy:
        with self._lock:
            return self._policies.get(tenant_id, self.default_policy)

    def _period_keys(self, now: float) -> tuple[str, str]:
        d = dt.datetime.fromtimestamp(now, tz=dt.timezone.utc)
        return d.strftime("%Y-%m-%d"), d.strftime("%Y-%m")

    def _get_or_roll_usage_locked(self, tenant_id: str, now: float) -> _UsageBucket:
        day_k, month_k = self._period_keys(now)
        ub = self._usage.get(tenant_id)
        if ub is None:
            ub = _UsageBucket(day_key=day_k, month_key=month_k)
            self._usage[tenant_id] = ub
            return ub
        if ub.day_key != day_k:
            ub.day_key = day_k
            ub.daily_tokens = 0
            ub.daily_cost_usd = 0.0
        if ub.month_key != month_k:
            ub.month_key = month_k
            ub.monthly_tokens = 0
            ub.monthly_cost_usd = 0.0
        return ub

    def check_rate_limit(self, tenant_id: str, *, cost: float = 1.0) -> None:
        now = self.clock()
        with self._lock:
            policy = self._policies.get(tenant_id, self.default_policy)
            bucket = self._buckets.get(tenant_id)
            if bucket is None:
                bucket = _BucketState(
                    tokens=float(policy.burst_capacity),
                    last_refill=now,
                )
                self._buckets[tenant_id] = bucket
            elapsed = max(0.0, now - bucket.last_refill)
            bucket.tokens = min(
                float(policy.burst_capacity),
                bucket.tokens + elapsed * policy.rate_limit_per_second,
            )
            bucket.last_refill = now
            if bucket.tokens < cost:
                retry_after = (cost - bucket.tokens) / policy.rate_limit_per_second
                raise RateLimitExceededError(
                    tenant_id,
                    retry_after_seconds=retry_after,
                )
            bucket.tokens -= cost

    def check_quota(self, tenant_id: str) -> None:
        now = self.clock()
        with self._lock:
            policy = self._policies.get(tenant_id, self.default_policy)
            ub = self._get_or_roll_usage_locked(tenant_id, now)
            if policy.daily_token_limit is not None and ub.daily_tokens >= policy.daily_token_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="daily",
                    dimension="tokens",
                    used=ub.daily_tokens,
                    limit=policy.daily_token_limit,
                )
            if policy.monthly_token_limit is not None and ub.monthly_tokens >= policy.monthly_token_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="monthly",
                    dimension="tokens",
                    used=ub.monthly_tokens,
                    limit=policy.monthly_token_limit,
                )
            if policy.daily_cost_usd_limit is not None and ub.daily_cost_usd >= policy.daily_cost_usd_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="daily",
                    dimension="cost_usd",
                    used=round(ub.daily_cost_usd, 6),
                    limit=policy.daily_cost_usd_limit,
                )
            if policy.monthly_cost_usd_limit is not None and ub.monthly_cost_usd >= policy.monthly_cost_usd_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="monthly",
                    dimension="cost_usd",
                    used=round(ub.monthly_cost_usd, 6),
                    limit=policy.monthly_cost_usd_limit,
                )

    def acquire_concurrency(self, tenant_id: str) -> None:
        with self._lock:
            policy = self._policies.get(tenant_id, self.default_policy)
            cur = self._active_concurrency.get(tenant_id, 0)
            if cur >= policy.max_concurrency:
                raise ConcurrencyLimitExceededError(
                    tenant_id,
                    max_concurrency=policy.max_concurrency,
                )
            self._active_concurrency[tenant_id] = cur + 1

    def release_concurrency(self, tenant_id: str) -> None:
        with self._lock:
            cur = self._active_concurrency.get(tenant_id, 0)
            if cur > 1:
                self._active_concurrency[tenant_id] = cur - 1
            else:
                self._active_concurrency.pop(tenant_id, None)

    @contextmanager
    def guard_request(self, tenant_id: str) -> Iterator[None]:
        """入口统一门禁：校验配额 → 令牌桶限流 → 并发槽位隔离（退出自动释放槽位）。"""
        self.check_quota(tenant_id)
        self.check_rate_limit(tenant_id)
        self.acquire_concurrency(tenant_id)
        try:
            yield
        finally:
            self.release_concurrency(tenant_id)

    def record_usage(
        self,
        tenant_id: str,
        *,
        tokens: int,
        cost_usd: float | None = None,
    ) -> dict[str, Any]:
        """扣减并累加租户日/月 Token 与费用；超限立即抛出 QuotaExceededError 硬熔断。"""
        now = self.clock()
        with self._lock:
            policy = self._policies.get(tenant_id, self.default_policy)
            ub = self._get_or_roll_usage_locked(tenant_id, now)
            delta_tokens = max(0, int(tokens))
            delta_cost = (
                max(0.0, float(cost_usd))
                if cost_usd is not None
                else (delta_tokens / 1000.0) * policy.cost_per_1k_tokens_usd
            )
            ub.daily_tokens += delta_tokens
            ub.monthly_tokens += delta_tokens
            ub.daily_cost_usd += delta_cost
            ub.monthly_cost_usd += delta_cost

            if policy.daily_token_limit is not None and ub.daily_tokens > policy.daily_token_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="daily",
                    dimension="tokens",
                    used=ub.daily_tokens,
                    limit=policy.daily_token_limit,
                )
            if policy.monthly_token_limit is not None and ub.monthly_tokens > policy.monthly_token_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="monthly",
                    dimension="tokens",
                    used=ub.monthly_tokens,
                    limit=policy.monthly_token_limit,
                )
            if policy.daily_cost_usd_limit is not None and ub.daily_cost_usd > policy.daily_cost_usd_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="daily",
                    dimension="cost_usd",
                    used=round(ub.daily_cost_usd, 6),
                    limit=policy.daily_cost_usd_limit,
                )
            if policy.monthly_cost_usd_limit is not None and ub.monthly_cost_usd > policy.monthly_cost_usd_limit:
                raise QuotaExceededError(
                    tenant_id,
                    period="monthly",
                    dimension="cost_usd",
                    used=round(ub.monthly_cost_usd, 6),
                    limit=policy.monthly_cost_usd_limit,
                )
            return {
                "tenant_id": tenant_id,
                "daily_tokens": ub.daily_tokens,
                "monthly_tokens": ub.monthly_tokens,
                "daily_cost_usd": round(ub.daily_cost_usd, 6),
                "monthly_cost_usd": round(ub.monthly_cost_usd, 6),
                "active_concurrency": self._active_concurrency.get(tenant_id, 0),
            }

    def usage_snapshot(self, tenant_id: str) -> dict[str, Any]:
        now = self.clock()
        with self._lock:
            ub = self._get_or_roll_usage_locked(tenant_id, now)
            return {
                "tenant_id": tenant_id,
                "day_key": ub.day_key,
                "month_key": ub.month_key,
                "daily_tokens": ub.daily_tokens,
                "monthly_tokens": ub.monthly_tokens,
                "daily_cost_usd": round(ub.daily_cost_usd, 6),
                "monthly_cost_usd": round(ub.monthly_cost_usd, 6),
                "active_concurrency": self._active_concurrency.get(tenant_id, 0),
            }


class TenantQuotaHook(BaseExtension):
    """挂载至 16.4 HookManager 的租户限流与配额硬熔断扩展（fail_closed）。"""

    name = "tenant_quota_governor"
    failure_mode = HookFailureMode.FAIL_CLOSED
    priority = 10

    def __init__(
        self,
        governor: TenantGovernor,
        *,
        tenant_resolver: Callable[[HookContext], str] | None = None,
    ) -> None:
        self.governor = governor
        self.tenant_resolver = tenant_resolver

    def _resolve_tenant(self, ctx: HookContext) -> str:
        if self.tenant_resolver is not None:
            return self.tenant_resolver(ctx)
        raw = ctx.payload.get("tenant_id") or ctx.metadata.get("tenant_id")
        return str(raw).strip() if raw else "default"

    def before_task(self, ctx: HookContext) -> HookDecision:
        tenant_id = self._resolve_tenant(ctx)
        try:
            self.governor.check_quota(tenant_id)
            self.governor.check_rate_limit(tenant_id)
        except (RateLimitExceededError, QuotaExceededError) as exc:
            return HookDecision.block(
                reason=str(exc),
                code=exc.code,
                metadata={"tenant_id": tenant_id},
            )
        return HookDecision.allow(metadata={"tenant_id": tenant_id})

    def after_model(self, ctx: HookContext) -> HookDecision:
        tenant_id = self._resolve_tenant(ctx)
        usage = ctx.payload.get("usage")
        if isinstance(usage, dict):
            total = int(
                usage.get("total_tokens")
                or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
            )
            if total > 0:
                try:
                    self.governor.record_usage(tenant_id, tokens=total)
                except QuotaExceededError as exc:
                    return HookDecision.block(
                        reason=str(exc),
                        code=exc.code,
                        metadata={"tenant_id": tenant_id, "dimension": exc.dimension},
                    )
        return HookDecision.allow()


class TenantScopedStoreFacade:
    """强制在每一次存储查询中绑定 tenant_id 过滤条件，彻底杜绝跨租户猜测 ID 越权读取。"""

    def __init__(
        self,
        tenant_id: str,
        *,
        run_store: PostgresRunStore | None = None,
        session_store: PostgresSessionStore | None = None,
        audit_store: PostgresAuditStore | None = None,
    ) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("tenant_id 不能为空")
        self.tenant_id = tenant_id.strip()
        self._run_store = run_store
        self._session_store = session_store
        self._audit_store = audit_store

    async def save_run(self, record: RunRecord) -> None:
        assert self._run_store is not None
        await self._run_store.save(record, tenant_id=self.tenant_id)

    async def load_run(self, run_id: str) -> RunRecord | None:
        assert self._run_store is not None
        return await self._run_store.load(run_id, tenant_id=self.tenant_id)

    async def list_run_ids(self) -> list[str]:
        assert self._run_store is not None
        return await self._run_store.list_ids(tenant_id=self.tenant_id)

    async def load_session(self, session_id: str):
        assert self._session_store is not None
        return await self._session_store.load(session_id, tenant_id=self.tenant_id)

    async def save_session(self, state) -> None:
        assert self._session_store is not None
        await self._session_store.save(state, tenant_id=self.tenant_id)

    async def load_audit(self, audit_id: str) -> AuditBundle | None:
        assert self._audit_store is not None
        return await self._audit_store.load(audit_id, tenant_id=self.tenant_id)

    async def find_audits_by_run(self, run_id: str) -> list[AuditBundle]:
        assert self._audit_store is not None
        return await self._audit_store.find_by_run(run_id, tenant_id=self.tenant_id)
