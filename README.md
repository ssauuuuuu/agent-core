# agent-core

> **Lightweight, zero-heavy-framework Python AI Agent runtime core** — featuring durable run lifecycles, streaming ReAct, controlled tool execution (RBAC / egress redaction / retry & budget / idempotent receipts), workflow orchestration, evaluation & auditability, and unified Python SDK / FastAPI SSE / CLI / Web entrypoints.

[中文](./README.md) | [English](./README_EN.md) | [License: Apache-2.0](./LICENSE) | [Contributing](./CONTRIBUTING.md) | [Security](./SECURITY.md)

---

**agent-core** 是一个轻量、无重型框架依赖的 **Python 通用 AI Agent 运行时内核**。它把生产级 Agent 最容易出问题的底层机制——**流式分片聚合、工具调用链裁剪、权限与数据外发策略、副作用防重回执、持久化挂起恢复、确定性工作流编排、结果真值判定与脱敏审计回放**——封装成边界清晰的 `Protocol` 插件化内核，方便你直接在此基础上接入 **MCP 工具、混合 RAG、多模态解析、分布式存储与具体行业业务**。

---

## 核心定位与当前边界

| 定位维度 | 当前已具备（开箱即用） | 明确边界（留作后续扩展） |
| :--- | :--- | :--- |
| **运行时内核** | 异步流式 ReAct + 显式 `Workflow` 组合、独立 `run_id` 生命周期、跨重启挂起恢复（审批 / 补输入 / 外部信号）、取消与截止控制 | 当前为**单机内核**（本地原子 JSON + 单进程互斥锁）；多副本集群需替换为 PostgreSQL / Redis 与分布式租约锁 |
| **工具与安全** | 声明式 `@registry.tool`、入参/出参强校验、三态结果（`SUCCEEDED`/`FAILED`/`UNKNOWN`）、可见与执行双门禁授权、四路外发脱敏/拦截、只读有限重试、预算与熔断、写前预占 `ActionReceipt` 对账防重 | 当前内置基础示例工具（时间、AST 安全计算器、沙箱写文件、长期记忆）；外部生态 **MCP Server** 客户端与容器沙箱待后续接入 |
| **记忆与知识** | L1 Token 预算轮次窗口 + 配对修复、L2 乐观锁异步滚动摘要、L3 按用户隔离的 BM25 长期记忆、`KnowledgeStore` 治理接口（范围 / 撤回 / 过期 / 预算 / 溯源） | 当前为本地 BM25 与内存知识接口；**向量检索 / Hybrid RAG / Rerank** 及 **PDF/图片多模态解析**待后续按可选依赖接入 |
| **质量与观测** | `contextvars` 全链路 `Trace → Span` 与终端瀑布图、结构化日志、任务成功条件与虚假成功冲突检测、逐回复评测记录、规则优先 + 可替换模型裁判 + 人工校准、脱敏回放与结果更正影响面定位 | 评测默认提供离线确定性回放 + `--live` 实测入口；OpenTelemetry / Prometheus 导出待按部署规模接入 |
| **多端接入** | 统一 Python SDK（`AgentClient` / `RunHandle`）、FastAPI `/v2/runs/*`（同步 / 后台 `202` / SSE 流式，兼容 `/v1/*`）、交互式 CLI、单页 Web 工作台 | 鉴权为可配置 API Key + 可注入 `identity_resolver`；企业级 SSO/JWT、多租户限流与日/月费用配额待上层网关补充 |

---

## 系统架构

```mermaid
flowchart TD
    entry["Python SDK / CLI / Web / FastAPI SSE"] --> client["AgentClient · RunHandle · RunStatusView"]
    client --> orch["Async ReAct Engine & WorkflowRunner"]
    spec["AgentSpec · ModelCapabilities · Hooks"] --> orch
    mem["L1 Window · L2 Summary · L3 BM25 · KnowledgeStore"] --> orch
    orch --> llm["AsyncLLM (Streaming · Retry · Fallback · Egress Policy)"]
    orch --> tools["ToolExecutor (Policy · Egress · Retry · Budget · Receipts)"]
    orch --> life["RunStore · RunLifecycle · RunWaitManager · RunController"]
    orch --> obs["Trace/Span · SuccessCriteria · Evaluators · Audit · Replay"]
```

### 八大核心能力模块

| 模块 | 核心能力 | 主要文件 |
| :--- | :--- | :--- |
| **1. 异步流式 LLM** | `AsyncOpenAI` 流式吐字、思考链透传、按 `tc.index` 拼接分片 `tool_calls`、未吐字前指数退避重试与主备模型降级、调用前能力匹配校验 | [`agent/llm/provider.py`](./agent/llm/provider.py) · [`agent/llm/capabilities.py`](./agent/llm/capabilities.py) |
| **2. 分层记忆与知识治理** | L1 Token 预算按 `USER` 轮次裁剪 + `sanitize()` 配对修复、L2 后台异步滚动摘要（乐观锁）、L3 用户隔离 BM25 长期记忆、带访问范围/过期/撤回/预算与来源引用的知识接口 | [`agent/memory/`](./agent/memory/) |
| **3. 受控工具执行网关** | `@registry.tool` 自动生成 Schema、入参/出参 Pydantic 校验、AST 安全计算器、并发限流与超时读写分流、双门禁授权、四路外发脱敏/拦截、写前预占 `ActionReceipt` 与中断对账防双写 | [`agent/tools/`](./agent/tools/) · [`agent/data_policy.py`](./agent/data_policy.py) · [`agent/execution_policy.py`](./agent/execution_policy.py) |
| **4. 独立运行与持久恢复** | 每次任务独立 `run_id` 原子落盘，受控状态机转移，统一承载 `APPROVAL` / `USER_INPUT` / `EXTERNAL_SIGNAL` 三类挂起并跨重启恢复，支持取消、截止与并发互斥 | [`agent/run_state.py`](./agent/run_state.py) · [`agent/run_store.py`](./agent/run_store.py) · [`agent/run_lifecycle.py`](./agent/run_lifecycle.py) · [`agent/run_wait.py`](./agent/run_wait.py) · [`agent/run_control.py`](./agent/run_control.py) |
| **5. 定义、扩展点与编排** | `AgentSpec` + `config_hash` 版本指纹、`AgentCatalog` 冲突拦截、7 阶段 `HookManager`（区分 `fail_open`/`fail_closed` 与策略阻断）、可组合 `Workflow`（`FunctionStep`/`ToolStep`/`BranchStep`/`ParallelStep`/`SubWorkflowStep`/`ReActStep`） | [`agent/agent_spec.py`](./agent/agent_spec.py) · [`agent/hooks.py`](./agent/hooks.py) · [`agent/workflow.py`](./agent/workflow.py) |
| **6. 质量判定、评测与审计** | 任务成功条件与虚假成功声明检测、强约束 `ReplyEvaluationRecord`、规则优先 + 可替换模型裁判 + 人工标注校准、跨存储审计包与脱敏导出、脱敏回放与结果更正下游引用定位 | [`agent/success_criteria.py`](./agent/success_criteria.py) · [`agent/evaluation_record.py`](./agent/evaluation_record.py) · [`agent/evaluators.py`](./agent/evaluators.py) · [`agent/audit.py`](./agent/audit.py) · [`agent/replay.py`](./agent/replay.py) |
| **7. 可观测性** | `contextvars` 透传 `Trace → Span` 树、TTFT 与 Token 统计、按日 JSONL 脱敏导出、结构化日志自动注入 `trace_id`/`session_id`、终端 ASCII 瀑布图 | [`agent/observability/`](./agent/observability/) |
| **8. 多端统一接入** | 统一 Python SDK、FastAPI `/v2/runs/*` 与兼容 `/v1/*` 路由、异步流式 CLI（含 `/runs` `/approve` `/input` `/signal` `/cancel` `/trace`）、单页 Web 运行工作台 | [`agent/client.py`](./agent/client.py) · [`app/main.py`](./app/main.py) · [`app/static/index.html`](./app/static/index.html) · [`main.py`](./main.py) |

---

## 3 分钟快速开始

### 1. 安装依赖（Python 3.11+）

```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# macOS / Linux
source .venv/bin/activate
pip install -e ".[dev]"
```

可选依赖：`pip install -e ".[tokens]"` 安装 `tiktoken` 以启用精确 Token 计数（未安装时自动降级为中英文字符启发式估算）。

### 2. 环境自检与离线验证（无需 API Key）

```bash
python check_env.py
python -m pytest -q
python -m eval.run_eval
```

当前离线验证覆盖 **130 项自动化测试**（含六类通用验收形态与跨入口协同）与 **12 条黄金回放用例**。

### 3. 连接真实模型并启动 CLI / Web

从 [`.env.example`](./.env.example) 复制创建 `.env`，填入任意 OpenAI 兼容服务的密钥与模型名：

```bash
# 交互式 CLI（支持 /runs /run /approve /input /signal /cancel /trace）
python main.py

# Web 工作台与 FastAPI HTTP/SSE 服务（访问 http://127.0.0.1:8000）
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

查看最近一次调用的终端耗时瀑布图：

```bash
python -m agent.observability.view
```

---

## Python SDK 最小示例

```python
import asyncio
from agent import AgentClient, TaskRequest
from agent.config import load_config


async def main() -> None:
    cfg = load_config()
    client = AgentClient.from_config(cfg)

    request = TaskRequest(
        session_id="demo_session",
        text="帮我计算 (128 + 256) * 3，并告诉我现在几点。",
    )
    result = await client.run(request)
    print(result.outcome.value, result.text)


if __name__ == "__main__":
    asyncio.run(main())
```

---

## HTTP / SSE 接口一览

服务启动后同时暴露统一 **`/v2/runs/*`** 接口与兼容 **`/v1/*`** 接口：

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /` | 单页 Web 运行工作台（流式对话、运行检查器、三类等待交互与评分展示） |
| `GET /healthz` | 健康检查与版本契约信息 |
| `POST /v2/runs` | 提交任务（支持同步 `200`、后台 `background=true` 返回 `202`、流式 `stream=true` 返回 SSE） |
| `GET /v2/runs/{run_id}` | 查询运行状态、阶段与等待单 |
| `GET /v2/runs/{run_id}/result` | 读取终态 `TaskResult`（未终态返回 `409 run_not_ready`） |
| `GET /v2/sessions/{session_id}/runs` | 列出指定会话下的全部运行 |
| `POST /v2/runs/{run_id}/resume` | 审批唤醒（与首次提交复用一致的身份/权限校验） |
| `POST /v2/runs/{run_id}/input` | 补输入唤醒 |
| `POST /v2/runs/{run_id}/signal` | 外部异步信号唤醒 |
| `POST /v2/runs/{run_id}/cancel` | 取消等待中或执行中的运行 |
| `POST /v1/chat/stream` · `POST /v1/chat` · `POST /v1/chat/approve` · `GET/DELETE /v1/sessions/{session_id}` · `GET /v1/sessions` | V1.0 兼容路由 |

---

## 版本与兼容约定

| 维度 | 当前值 | 策略 |
| :--- | :--- | :--- |
| Python 包版本 | `0.2.0` | 对外统一入口 `agent`（PEP 562 延迟导出） |
| SDK / 契约版本 | `SDK_VERSION=2.0.0` / `SDK_CONTRACT_VERSION=1` | 通过 `/healthz` 与 SSE 响应头暴露 |
| 事件流协议 | `EVENT_PROTOCOL_VERSION=1` | 事件字段只增不删 |
| 会话与持久记录 | `SESSION_STATE_VERSION=2` / `RUN_RECORD_VERSION=1` / `EVALUATION_RECORD_VERSION=1` / `AUDIT_BUNDLE_VERSION=1` | 兼容既有合法旧版，未知更高版本显式拒读 |

---

## 后续扩展路线图

当前内核已为以下扩展预留标准 `Protocol` 插座、`HookStage` 与 `WorkflowStep` 积木：

- **工具生态**：MCP（Model Context Protocol）客户端适配器、命名空间注册、SSRF 与容器沙箱隔离
- **检索与多模态**：条款级切片管线、Embedding + BM25 混合检索（Hybrid RAG）、Rerank、`ArtifactStore` 与图文/PDF 多模态输入
- **高阶编排与触发**：`Plan` / `Todo` 动态重规划、技能包渐进加载、A2A 远程多 Agent 协作、Cron 定时与 Webhook 触发器
- **生产集群部署**：PostgreSQL / Redis 共享存储、分布式 TTL 租约锁、异步队列与多 Worker、多租户限流配额、OpenTelemetry / Prometheus 观测与灰度/Kill Switch

---

## 开源协议

本项目基于 [Apache License 2.0](./LICENSE) 开源。
