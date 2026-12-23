# agent-core

> Lightweight, zero-heavy-framework Python AI Agent runtime core with durable runs, controlled tool execution, human approval, workflows, evaluation, and auditability.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](./pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.0-informational)](./pyproject.toml)
[![CI](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml)

[中文](./README.md) | [English](./README_EN.md) | [License](./LICENSE) | [Contributing](./CONTRIBUTING.md) | [Security](./SECURITY.md)

<!-- TODO: 录制 30 秒 Web 工作台流式 + 审批拦截 GIF 后放到 docs/assets/demo.gif 并取消注释
![agent-core Web Workbench Demo](./docs/assets/demo.gif)
-->

---

## Why `agent-core`?

大多数 AI Agent Demo 在进入真实业务前，都会卡在同一批底层工程问题上：

- **流式中断与副作用双写**：工具超时、网络抖动或服务重启后，很容易丢失中间状态，或在重试、审批恢复时重复执行写入。`agent-core` 为每次任务分配持久化 `run_id` 生命周期与受控挂起/恢复机制，并用写前预占 `ActionReceipt` + 对账器（`reconciler`）防止盲目重试和双写。
- **工具越权、数据外发与“虚假成功”**：生产环境不能把工具和敏感数据无保护地交给模型。内核提供可见/执行双门禁 `ToolPolicy`、四路统一 `DataEgressPolicy` 脱敏与拦截、高危写操作强制 `APPROVAL` 挂起，以及基于真实工具结果与回执的 `TaskSuccessCriteria` 校验，拦截模型口头宣称“已完成”却实际失败的场景。
- **不想被重型黑盒框架绑死**：很多工程团队需要的是一个读得懂、改得动、全链路可离线测试的轻量运行时底座，而不是层层嵌套的魔法封装。`agent-core` 通过边界清晰的 `Protocol` 接口解耦模型、记忆、存储、策略与评测器，方便按需接入 MCP、混合 RAG、多模态与行业业务。

> **极简核心依赖（零 LangChain / LlamaIndex 依赖）**：依据 [`pyproject.toml`](./pyproject.toml)，核心运行时仅依赖 `openai>=1.40`、`pydantic>=2.7`、`fastapi>=0.110`、`uvicorn>=0.29`、`python-dotenv>=1.0` 共 **5 个**基础包（精确 Token 计数 `tiktoken` 为按需可选依赖 `[tokens]`）。

| 项目 | 核心定位与架构取舍 | 更适合的场景 |
| :--- | :--- | :--- |
| **`agent-core`** | 零重型框架依赖的 Python 单机运行时内核，聚焦持久化 `run_id` 挂起恢复、RBAC/外发脱敏、`ActionReceipt` 防重回执、离线评测与审计回放 | 需要完全掌控执行语义与失败边界、强调高危写入可控与可审计、希望在轻内核上自建业务或渐进接入 MCP/RAG 的团队 |
| **LangGraph** | 基于显式状态图（Graph）的通用 Agent 编排生态，提供完善的 Checkpointer、可视化 Studio 与 LangChain 生态集成 | 需要复杂多节点循环图编排、深度复用 LangChain 集成生态或托管编排平台的项目 |
| **smolagents** | Hugging Face 推出的极简 Agent 库，主打代码生成式执行（CodeAgent）与低门槛上手 | 快速原型验证、科研实验，或偏好代码驱动工具与 Hugging Face 模型生态的场景 |

---

## 3 分钟快速开始

### 1. 克隆并安装依赖（Python 3.11+）

```bash
git clone https://github.com/ssauuuuuu/agent-core.git && cd agent-core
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

当前离线验证包含 **130 项自动化测试** 与 **12 条黄金回放评测用例**（覆盖工具轨迹召回率、非法幻觉工具率、事实忠实度与故障自愈率四项门禁），其中综合验收测试覆盖以下 6 类真实业务形态及跨入口协同：

1. **纯问答 + 自动质检**：每次提问独立生成 `run_id`，返回结构化 `TaskResult` 并落盘逐回复评测分。
2. **只读工具 + 故障自愈 + Trace 追踪**：参数缺失自动反馈给模型修正、出参按 Pydantic 强校验、遇 `503`/超时仅对只读工具有限重试，并记录完整 `Trace → Span`。
3. **缺参挂起 + 跨重启续跑**：运行中途挂起等待用户补充必填字段（`USER_INPUT`），进程重启后按原 `run_id` 恢复并复用已完成步骤，不重复执行工具。
4. **高危写入人工审批 + 权限复核 + 防重回执**：触发 `APPROVAL` 挂起，恢复时重新校验调用方权限（撤销即拒）、批准/拒绝均落审计包，同一写动作重复投递命中 `ActionReceipt` 仅产生一次可见写入。
5. **外部异步回调 + 超时截止 + 随时取消**：挂起等待外部系统按 `signal_key` 回调（错 key 返回 `409`），支持 `deadline_at` 截止熔断以及等待态/执行态随时取消。
6. **多 Agent 共享内核 + 全组件热替换**：多个 `AgentSpec` 共用同一引擎与 Hook 扩展点，模型、工具、存储与评测器均可按 `Protocol` 独立替换；另覆盖 **HTTP 提交挂起 → CLI `/approve` 恢复 → HTTP 读取终态与评分** 的跨入口协同。

### 3. 连接真实模型并启动 CLI / Web

从 [`.env.example`](./.env.example) 复制创建 `.env`，填入任意 OpenAI 兼容服务的 API Key、Base URL 与模型名：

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

```text
Trace 8c3ff8c9b45a49768079b7260f693ffa  session=demo_session  status=ok
输入: 帮我计算 (128 + 256) * 3，并告诉我现在几点。
总耗时: 331 ms   Token: {'prompt_tokens': 710, 'completion_tokens': 47, 'total_tokens': 757}
----------------------------------------------------------------------------------------------------
step:step-1                       |  ██████████████████                    |    149.1 ms
  memory:build_context            |  █                                     |      0.2 ms
  llm:chat.completions            |  █████████████████                     |    147.3 ms  ttft=85.1ms
  tool:calculator                 |                    █                   |      1.0 ms
  tool:get_current_time           |                    █                   |      0.8 ms
step:step-2                       |                     ██████████████████ |    153.8 ms
  memory:build_context            |                     █                  |      0.3 ms
  llm:chat.completions            |                     █████████████████  |    143.4 ms  ttft=82.1ms
```

---

## Python SDK 核心示例

### 示例 1：最小对话调用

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

### 示例 2：高危写工具审批挂起 + 恢复执行 + `ActionReceipt` 防重回执

下面展示如何用 `@registry.tool` 注册高危写工具：首次提交自动挂起为 `WAITING (APPROVAL)`，人工批准后沿同一 `run_id` 恢复执行，并将副作用写入结果落盘为确定性 `action_key` 回执（中断重放直接命中缓存，避免双写）：

```python
import asyncio
from agent import AgentClient, RunPhase, TaskRequest
from agent.config import load_config
from agent.run_wait import WaitKind
from agent.tools import (
    ActionReceiptStatus,
    JsonFileActionReceiptStore,
    RiskLevel,
    ToolContext,
    ToolRegistry,
)

registry = ToolRegistry()


@registry.tool(risk_level=RiskLevel.HIGH_RISK, supports_idempotency=True)
async def issue_refund(order_id: str, amount: float, ctx: ToolContext) -> str:
    """发起订单退款（高危写操作，需人工审批并由 ActionReceipt 防重）。"""
    return f"refunded order={order_id}, amount={amount}, key={ctx.action_key}"


async def main() -> None:
    cfg = load_config()
    receipt_store = JsonFileActionReceiptStore(cfg.receipts_dir)
    client = AgentClient.from_config(cfg, registry=registry, receipt_store=receipt_store)

    handle = await client.submit(TaskRequest(session_id="ops_1", text="为订单 ORD-1001 退款 99.5 元"))
    status = await handle.status()
    assert status.phase is RunPhase.WAITING and status.wait is not None
    assert status.wait.kind is WaitKind.APPROVAL          # 高危写操作自动挂起并落盘

    resumed = await handle.resume(approve=True)          # 人工批准，沿同一 run_id 恢复
    result = await resumed.result(raise_if_not_terminal=True)
    receipts = await receipt_store.list_by_run(handle.run_id)
    assert receipts[0].status is ActionReceiptStatus.SUCCEEDED
    print(result.outcome.value, receipts[0].action_key, result.text)


if __name__ == "__main__":
    asyncio.run(main())
```

> 完整可运行脚本见 [`examples/approval_receipt_demo.py`](./examples/approval_receipt_demo.py)（默认离线模式，无需 API Key 即可直接执行 `python examples/approval_receipt_demo.py` 验证审批挂起、恢复执行与重复投递防重校验；传入 `--live` 可连接真实模型）。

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
| `POST /v1/chat/stream` · `POST /v1/chat` · `POST /v1/chat/approve` · `GET/DELETE /v1/sessions/{session_id}` · `GET /v1/sessions` | V1 兼容路由 |

---

## 版本与兼容约定

| 维度 | 当前值 | 策略 |
| :--- | :--- | :--- |
| Python 包版本 | `0.2.0` | 对外统一入口 `agent`（PEP 562 延迟导出） |
| SDK / 契约版本 | `SDK_VERSION=2.0.0` / `SDK_CONTRACT_VERSION=1` | 通过 `/healthz` 与 SSE 响应头暴露 |
| 事件流协议 | `EVENT_PROTOCOL_VERSION=1` | 事件字段只增不删 |
| 会话与持久记录 | `SESSION_STATE_VERSION=2` / `RUN_RECORD_VERSION=1` / `EVALUATION_RECORD_VERSION=1` / `AUDIT_BUNDLE_VERSION=1` | 兼容既有合法旧版，未知更高版本显式拒读 |

> **为什么包版本是 `0.2.0` 而 `SDK_VERSION` 是 `2.0.0`？** `0.2.0` 反映的是 Python 包本身的演进阶段（1.0 之前的单机内核版本）；`SDK_VERSION=2.0.0` 与 `/v2/runs/*` 标识的是**交互契约代际**——从早期以会话为主的 `/v1/chat*` 升级为以独立 `run_id` 生命周期为核心的 `TaskRequest → RunHandle → TaskResult` 契约，同时保持 `/v1/*` 向后兼容。

---

## 后续扩展路线图

当前内核已为以下扩展预留标准 `Protocol` 插座、`HookStage` 与 `WorkflowStep` 积木：

- **工具生态**：MCP（Model Context Protocol）客户端适配器、命名空间注册、SSRF 与容器沙箱隔离
- **检索与多模态**：条款级切片管线、Embedding + BM25 混合检索（Hybrid RAG）、Rerank、`ArtifactStore` 与图文/PDF 多模态输入
- **高阶编排与触发**：`Plan` / `Todo` 动态重规划、技能包渐进加载、A2A 远程多 Agent 协作、Cron 定时与 Webhook 触发器
- **生产集群部署**：PostgreSQL / Redis 共享存储、分布式 TTL 租约锁、异步队列与多 Worker、多租户限流配额、OpenTelemetry / Prometheus 观测与灰度/Kill Switch

---

## 项目结构

```text
agent-core/
├── agent/
│   ├── client.py              # 统一 Python SDK（AgentClient / RunHandle / RunStatusView）
│   ├── factory.py             # 组装工厂（build_agent / build_agent_from_spec）
│   ├── engine/                # 异步流式 ReAct 引擎、事件协议与防死循环护栏
│   ├── llm/                   # OpenAI 兼容流式 Provider、重试降级与能力注册表
│   ├── memory/                # L1 轮次窗口、L2 异步摘要、L3 BM25 与 KnowledgeStore
│   ├── tools/                 # @registry.tool、RBAC 策略、执行网关与 ActionReceipt 防重
│   ├── observability/         # contextvars Trace/Span 树、结构化日志与终端瀑布图
│   └── run_*.py · workflow.py · hooks.py · audit.py · evaluators.py
├── app/                       # FastAPI HTTP/SSE 网关（/v2/runs/* + /v1/*）与 Web 工作台
├── eval/                      # 离线回放 + --live 自动化回归评测流水线
├── examples/                  # 可运行 SDK 示例（含审批挂起与防重回执演示）
├── tests/                     # 130 项离线自动化测试与综合验收套件
├── main.py                    # 异步流式交互式 CLI 入口
└── check_env.py               # Python 环境、依赖与契约版本自检脚本
```

---

## 参与贡献与开源协议

- **贡献代码**：欢迎提交 PR，请参阅 [CONTRIBUTING.md](./CONTRIBUTING.md)（提交前请运行 `check_env.py`、`pytest` 与 `eval.run_eval`）。
- **问题反馈**：缺陷报告与功能建议请提交至 [GitHub Issues](https://github.com/ssauuuuuu/agent-core/issues)。
- **安全披露**：如发现安全漏洞，请按 [SECURITY.md](./SECURITY.md) 指引私下反馈。
- **开源协议**：本项目基于 [Apache License 2.0](./LICENSE) 开源。
