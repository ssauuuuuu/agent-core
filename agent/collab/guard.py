"""多 Agent 协作防失控：委托深度限制、循环拦截、权限只缩不扩与共享预算熔断。"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from agent.agent_spec import CompositeToolPolicy
from agent.collab.a2a import A2AError
from agent.execution_policy import (
    BudgetExceededError,
    BudgetTracker,
    RunBudget,
)
from agent.run_control import CancellationToken
from agent.tools.base import RiskLevel, ToolContext
from agent.tools.policy import RuleBasedToolPolicy, ToolPolicy

_RISK_ORDER: dict[RiskLevel, int] = {
    RiskLevel.READ_ONLY: 0,
    RiskLevel.WRITE: 1,
    RiskLevel.HIGH_RISK: 2,
}


def _narrow_risk(a: RiskLevel, b: RiskLevel | None) -> RiskLevel:
    if b is None:
        return a
    return a if _RISK_ORDER[a] <= _RISK_ORDER[b] else b


class DelegationDepthExceededError(A2AError):
    """多 Agent 委托跳数耗尽剩余 max_depth 时抛出。"""

    def __init__(self, target_agent_id: str, call_chain: tuple[str, ...]) -> None:
        self.target_agent_id = target_agent_id
        self.call_chain = call_chain
        super().__init__(
            f"委托深度已达上限，拒绝继续委托至 '{target_agent_id}' (chain={' -> '.join(call_chain)})",
            code="delegation_depth_exceeded",
            retryable=False,
            details={"target_agent_id": target_agent_id, "call_chain": list(call_chain)},
        )


class DelegationCycleError(A2AError):
    """检测到 A -> B -> A 循环委托时抛出。"""

    def __init__(self, target_agent_id: str, call_chain: tuple[str, ...]) -> None:
        self.target_agent_id = target_agent_id
        self.call_chain = call_chain
        super().__init__(
            f"检测到循环委托 '{target_agent_id}' 已在调用链中: {' -> '.join(call_chain)}",
            code="delegation_cycle_detected",
            retryable=False,
            details={"target_agent_id": target_agent_id, "call_chain": list(call_chain)},
        )


@dataclass(frozen=True)
class DelegationContext:
    """跨 Agent 委托安全上下文：强制传递剩余深度、调用链与只缩不扩的权限边界。"""

    remaining_depth: int
    call_chain: tuple[str, ...] = ()
    allowed_roles: frozenset[str] = field(default_factory=frozenset)
    allowed_permissions: frozenset[str] = field(default_factory=frozenset)
    max_risk_level: RiskLevel = RiskLevel.READ_ONLY
    tenant_id: str = "default"
    block_cycles: bool = True
    budget_remaining: dict[str, int | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.remaining_depth, bool) or not isinstance(self.remaining_depth, int):
            raise ValueError("remaining_depth 必须是整数")
        if self.remaining_depth < 0:
            raise ValueError("remaining_depth 不能为负数")
        if not isinstance(self.max_risk_level, RiskLevel):
            object.__setattr__(self, "max_risk_level", RiskLevel(self.max_risk_level))
        object.__setattr__(self, "call_chain", tuple(str(x) for x in self.call_chain))
        object.__setattr__(self, "allowed_roles", frozenset(self.allowed_roles))
        object.__setattr__(self, "allowed_permissions", frozenset(self.allowed_permissions))

    @classmethod
    def from_tool_context(
        cls,
        tool_ctx: ToolContext,
        *,
        origin_agent_id: str,
        max_depth: int = 3,
        max_risk_level: RiskLevel = RiskLevel.HIGH_RISK,
        block_cycles: bool = True,
        budget: RunBudget | None = None,
    ) -> DelegationContext:
        budget_map: dict[str, int | None] = {}
        if budget is not None:
            budget_map = {
                "max_total_tokens": budget.max_total_tokens,
                "max_tool_calls": budget.max_tool_calls,
                "max_llm_calls": budget.max_llm_calls,
            }
        return cls(
            remaining_depth=max_depth,
            call_chain=(origin_agent_id,),
            allowed_roles=frozenset(tool_ctx.roles),
            allowed_permissions=frozenset(tool_ctx.permissions),
            max_risk_level=max_risk_level,
            tenant_id=tool_ctx.tenant_id,
            block_cycles=block_cycles,
            budget_remaining=budget_map,
        )

    def derive_child(
        self,
        target_agent_id: str,
        *,
        requested_roles: frozenset[str] | set[str] | None = None,
        requested_permissions: frozenset[str] | set[str] | None = None,
        requested_max_risk: RiskLevel | None = None,
        budget_slice: RunBudget | None = None,
    ) -> DelegationContext:
        """派生下一跳子委托上下文：检查循环与深度，并对权限、风险与预算执行只缩不扩。"""
        target_agent_id = (target_agent_id or "").strip()
        if not target_agent_id:
            raise ValueError("target_agent_id 不能为空")
        if self.block_cycles and target_agent_id in self.call_chain:
            raise DelegationCycleError(target_agent_id, self.call_chain)
        if self.remaining_depth <= 0:
            raise DelegationDepthExceededError(target_agent_id, self.call_chain)

        # 权限与角色严格取交集，绝不放大
        next_roles = (
            self.allowed_roles
            if requested_roles is None
            else (self.allowed_roles & frozenset(requested_roles))
        )
        next_perms = (
            self.allowed_permissions
            if requested_permissions is None
            else (self.allowed_permissions & frozenset(requested_permissions))
        )
        next_risk = _narrow_risk(self.max_risk_level, requested_max_risk)

        next_budget = dict(self.budget_remaining)
        if budget_slice is not None:
            for key, req_val in (
                ("max_total_tokens", budget_slice.max_total_tokens),
                ("max_tool_calls", budget_slice.max_tool_calls),
                ("max_llm_calls", budget_slice.max_llm_calls),
            ):
                parent_val = next_budget.get(key)
                if req_val is None:
                    continue
                next_budget[key] = (
                    req_val if parent_val is None else min(parent_val, req_val)
                )

        return DelegationContext(
            remaining_depth=self.remaining_depth - 1,
            call_chain=(*self.call_chain, target_agent_id),
            allowed_roles=next_roles,
            allowed_permissions=next_perms,
            max_risk_level=next_risk,
            tenant_id=self.tenant_id,
            block_cycles=self.block_cycles,
            budget_remaining=next_budget,
        )

    def narrow_tool_context(
        self,
        child_ctx: ToolContext,
    ) -> ToolContext:
        """将子 Agent 拟使用的 ToolContext 裁剪至父委托允许的权限/角色/租户交集内。"""
        narrowed_roles = frozenset(child_ctx.roles) & self.allowed_roles
        narrowed_perms = frozenset(child_ctx.permissions) & self.allowed_permissions
        return ToolContext(
            session_id=child_ctx.session_id,
            user_id=child_ctx.user_id,
            workspace_dir=child_ctx.workspace_dir,
            long_term=child_ctx.long_term,
            extras=dict(child_ctx.extras),
            run_id=child_ctx.run_id,
            tenant_id=self.tenant_id,
            roles=narrowed_roles,
            permissions=narrowed_perms,
            invocation_source="subagent",
        )

    def compose_tool_policy(
        self,
        *child_policies: ToolPolicy | None,
    ) -> ToolPolicy:
        """将委托上限风险策略与子 Agent 自身策略做 AND 交集组合。"""
        delegation_policy = RuleBasedToolPolicy(max_risk_level=self.max_risk_level)
        merged = CompositeToolPolicy.merge(delegation_policy, *child_policies)
        assert merged is not None
        return merged

    def to_run_budget(self) -> RunBudget:
        return RunBudget(
            max_total_tokens=self.budget_remaining.get("max_total_tokens"),
            max_tool_calls=self.budget_remaining.get("max_tool_calls"),
            max_llm_calls=self.budget_remaining.get("max_llm_calls"),
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "remaining_depth": self.remaining_depth,
            "call_chain": list(self.call_chain),
            "allowed_roles": sorted(self.allowed_roles),
            "allowed_permissions": sorted(self.allowed_permissions),
            "max_risk_level": self.max_risk_level.value,
            "tenant_id": self.tenant_id,
            "block_cycles": self.block_cycles,
            "budget_remaining": dict(self.budget_remaining),
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> DelegationContext:
        return cls(
            remaining_depth=int(raw.get("remaining_depth", 0)),
            call_chain=tuple(raw.get("call_chain") or ()),
            allowed_roles=frozenset(raw.get("allowed_roles") or ()),
            allowed_permissions=frozenset(raw.get("allowed_permissions") or ()),
            max_risk_level=RiskLevel(raw.get("max_risk_level", RiskLevel.READ_ONLY.value)),
            tenant_id=str(raw.get("tenant_id") or "default"),
            block_cycles=bool(raw.get("block_cycles", True)),
            budget_remaining=dict(raw.get("budget_remaining") or {}),
        )


class SharedBudgetCoordinator:
    """多 Agent 共享预算协调器：任意子任务触发超额即刻熔断并点亮共享 CancellationToken。"""

    def __init__(
        self,
        budget: RunBudget,
        *,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self.tracker = BudgetTracker(budget)
        self.cancel_token = cancel_token
        self._lock = threading.Lock()
        self.tripped_error: BudgetExceededError | None = None

    def _trip(self, exc: BudgetExceededError) -> None:
        self.tripped_error = exc
        if self.cancel_token is not None:
            self.cancel_token.request_cancel(reason=f"shared_budget_exceeded:{exc.dimension}")

    def consume_llm_call(self) -> None:
        with self._lock:
            try:
                self.tracker.consume_llm_call()
            except BudgetExceededError as exc:
                self._trip(exc)
                raise

    def consume_tool_call(self, count: int = 1) -> None:
        with self._lock:
            try:
                self.tracker.consume_tool_call(count)
            except BudgetExceededError as exc:
                self._trip(exc)
                raise

    def add_usage(self, usage: dict[str, Any] | None) -> None:
        with self._lock:
            try:
                self.tracker.add_usage(usage)
            except BudgetExceededError as exc:
                self._trip(exc)
                raise

    def remaining_budget(self) -> RunBudget:
        with self._lock:
            b = self.tracker.budget
            rem_tokens: int | None = None
            if b.max_total_tokens is not None:
                rem_tokens = b.max_total_tokens - self.tracker.tokens_used
                if rem_tokens <= 0:
                    raise BudgetExceededError(
                        dimension="total_tokens",
                        limit=b.max_total_tokens,
                        used=self.tracker.tokens_used,
                    )
            rem_tools: int | None = None
            if b.max_tool_calls is not None:
                rem_tools = b.max_tool_calls - self.tracker.tool_calls_used
                if rem_tools <= 0:
                    raise BudgetExceededError(
                        dimension="tool_calls",
                        limit=b.max_tool_calls,
                        used=self.tracker.tool_calls_used,
                    )
            rem_llms: int | None = None
            if b.max_llm_calls is not None:
                rem_llms = b.max_llm_calls - self.tracker.llm_calls_used
                if rem_llms <= 0:
                    raise BudgetExceededError(
                        dimension="llm_calls",
                        limit=b.max_llm_calls,
                        used=self.tracker.llm_calls_used,
                    )
            return RunBudget(
                max_total_tokens=rem_tokens,
                max_tool_calls=rem_tools,
                max_llm_calls=rem_llms,
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snap = self.tracker.snapshot()
            snap["tripped"] = self.tripped_error is not None
            return snap
