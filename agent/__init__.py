"""agent-core：轻量级 Python AI Agent 运行时内核（统一 Python SDK 入口）。"""
from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.2.5"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SDK_VERSION": ("agent.client", "SDK_VERSION"),
    "SDK_CONTRACT_VERSION": ("agent.client", "SDK_CONTRACT_VERSION"),
    "AgentClient": ("agent.client", "AgentClient"),
    "RunHandle": ("agent.client", "RunHandle"),
    "RunStatusView": ("agent.client", "RunStatusView"),
    "AgentClientError": ("agent.client", "AgentClientError"),
    "RunNotReadyError": ("agent.client", "RunNotReadyError"),
    "RunNotFoundClientError": ("agent.client", "RunNotFoundClientError"),
    "TaskRequest": ("agent.task", "TaskRequest"),
    "TaskResult": ("agent.result", "TaskResult"),
    "TaskOutcome": ("agent.result", "TaskOutcome"),
    "TaskError": ("agent.result", "TaskError"),
    "RunPhase": ("agent.run_state", "RunPhase"),
    "RunRecord": ("agent.run_state", "RunRecord"),
    "AgentSpec": ("agent.agent_spec", "AgentSpec"),
    "build_agent": ("agent.factory", "build_agent"),
    "build_agent_from_spec": ("agent.factory", "build_agent_from_spec"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'agent' has no attribute {name!r}")
    module_name, attr_name = target
    return getattr(
        import_module(module_name),
        attr_name,
    )