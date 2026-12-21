"""HTTP 接口请求与响应模型（保留 V1.0 契约，扩展 V2.0 运行/恢复/补输入/信号/取消模型）。"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


# ================================================================== V1.0 兼容模型
class ChatRequest(BaseModel):
    session_id: str = Field(
        default="default",
        pattern=r"^[A-Za-z0-9_\-]{1,64}$",
    )
    user_id: str = Field(
        default="default",
        max_length=64,
    )
    message: str = Field(
        min_length=1,
        max_length=8000,
    )


class ApproveRequest(BaseModel):
    session_id: str = Field(
        default="default",
        pattern=r"^[A-Za-z0-9_\-]{1,64}$",
    )
    user_id: str = Field(
        default="default",
        max_length=64,
    )
    approve: bool | None = Field(
        default=None,
        description="全部批准(True)或全部拒绝(False)",
    )
    decisions: dict[str, bool] | None = Field(
        default=None,
        description="按 tool_call_id 单独指定批准/拒绝",
    )
    stream: bool = Field(
        default=True,
        description="是否以 SSE 流式返回",
    )


class ChatResponse(BaseModel):
    status: str
    content: str = ""
    steps: int = 0
    truncated: bool = False
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    pending_tools: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, Any] = Field(default_factory=dict)
    trace_id: str | None = None
    duration_ms: float | None = None
    error: dict[str, Any] | None = None


# ================================================================== V2.0 运行与恢复模型
class RunBudgetPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_total_tokens: int | None = Field(default=None, ge=1)
    max_tool_calls: int | None = Field(default=None, ge=1)
    max_llm_calls: int | None = Field(default=None, ge=1)
    fail_on_loop_trip: bool = False


class RunSubmitRequest(BaseModel):
    """V2.0 统一任务提交请求（同时支持纯文本与结构化参数、成功条件、预算与流式/后台模式）。"""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(
        default="default",
        pattern=r"^[A-Za-z0-9_\-]{1,64}$",
    )
    user_id: str = Field(
        default="default",
        max_length=64,
    )
    text: str | None = Field(
        default=None,
        max_length=8000,
    )
    params: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    success_criteria: dict[str, Any] | None = None
    deadline_at: float | None = None
    budget: RunBudgetPayload | None = None
    background: bool = False
    stream: bool = False


class RunResumeRequest(BaseModel):
    """V2.0 通用运行恢复请求（兼容审批、补输入与外部信号）。"""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(
        default="default",
        max_length=64,
    )
    approve: bool | None = None
    decisions: dict[str, bool] | None = None
    user_input: str | None = None
    input_data: dict[str, Any] | None = None
    signal_key: str | None = None
    signal_data: dict[str, Any] | None = None
    budget: RunBudgetPayload | None = None
    stream: bool = False


class RunUserInputRequest(BaseModel):
    """V2.0 补输入专用恢复请求。"""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(
        default="default",
        max_length=64,
    )
    user_input: str | None = None
    input_data: dict[str, Any] | None = None
    budget: RunBudgetPayload | None = None


class RunSignalRequest(BaseModel):
    """V2.0 外部异步信号恢复请求。"""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(
        default="default",
        max_length=64,
    )
    signal_key: str = Field(min_length=1, max_length=128)
    signal_data: dict[str, Any] = Field(default_factory=dict)
    budget: RunBudgetPayload | None = None


class RunCancelRequest(BaseModel):
    """V2.0 取消运行请求。"""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(
        default="cancelled",
        min_length=1,
        max_length=256,
    )