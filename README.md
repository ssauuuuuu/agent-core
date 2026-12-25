# agent-core

> Lightweight, zero-heavy-framework Python AI Agent runtime with durable runs, MCP & sandboxing, Hybrid RAG, planning, A2A collaboration, triggers, and production governance.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](./pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.5-informational)](./pyproject.toml)
[![CI](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml)

[中文](./README.md) | [English](./README_EN.md) | [License](./LICENSE) | [Contributing](./CONTRIBUTING.md) | [Security](./SECURITY.md)

<!-- TODO: 录制 30 秒 Web 工作台流式 + 审批拦截 GIF 后放到 docs/assets/demo.gif 并取消注释
![agent-core Web Workbench Demo](./docs/assets/demo.gif)
-->

---

## Why `agent-core`?

大多数 AI Agent Demo 在进入真实业务前，都会卡在同一批底层工程与生产治理问题上：

- **流式中断与副作用双写**：工具超时、远端 MCP 断连或 Worker 崩溃重启后，很容易丢失运行进度，或在重试、审批恢复时重复执行写入。`agent-core` 为每次任务分配持久化 `run_id` 状态机与分布式租约锁（带 fencing token），并用写前预占 `ActionReceipt` + 对账器（`reconciler`）防止盲目重试和双写。
- **工具越权、数据外发与“虚假成功”**：生产环境不能把工具和敏感数据无保护地交给模型。内核提供可见/执行双门禁 `ToolPolicy`、四路统一 `DataEgressPolicy` 脱敏拦截、SSRF/路径/容器沙箱、Prompt 注入与密钥泄漏护栏、高危写操作强制 `APPROVAL` 挂起，以及基于真实工具结果与回执的 `TaskSuccessCriteria` 冲突校验。
- **既要极简无黑盒，又要能平滑走向集群生产**：很多团队需要一个读得懂、改得动、全链路可离线测试的底座，而不是层层嵌套的重型框架。`agent-core` 用清晰的 `Protocol` 解耦模型、存储、检索、编排、触发与治理模块——**单机 5 个核心包开箱即用，按需插拔 MCP、混合 RAG、多模态、A2A、共享 SQL/Redis 与 OTel 生产底座**。

> **极简核心依赖（零 LangChain / LlamaIndex 依赖）**：依据 [`pyproject.toml`](./pyproject.toml)，核心运行时仅依赖 `openai>=1.40`、`pydantic>=2.7`、`fastapi>=0.110`、`uvicorn>=0.29`、`python-dotenv>=1.0` 共 **5 个**基础包；V2.5 全部生态与集群扩展均拆分为按需可选依赖（`[tokens]` `[mcp]` `[rag]` `[multimodal]` `[scheduler]` `[postgres]` `[otel]`），**零可选依赖即可导入全部模块并跑通 168 项离线测试**。

| 项目 | 核心定位与架构取舍 | 更适合的场景 |
| :--- | :--- | :--- |
| **`agent-core`** | 零重型框架依赖的 Python 通用 Agent 运行时与生产治理底座；单机开箱即用，内置持久 `run_id`、MCP/沙箱、混合 RAG、规划与技能包、A2A、定时/Webhook、多租户限流配额、OTel 与灾备 | 需要完全掌控执行语义与失败边界、强调高危写入可控与可审计、希望一套轻量内核从单机原型平滑演进到多实例生产的团队 |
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

按需安装 V2.5 可选扩展依赖（核心运行与全部离线测试均无需安装）：

| 可选分组 | 安装命令 | 对应能力 |
| :--- | :--- | :--- |
| `[tokens]` | `pip install -e ".[tokens]"` | `tiktoken` 精确 Token 计数（缺省自动降级为启发式估算） |
| `[mcp]` | `pip install -e ".[mcp]"` | 官方 MCP SDK 生态配合（内置零依赖 JSON-RPC stdio / HTTP-SSE 客户端） |
| `[rag]` | `pip install -e ".[rag]"` | `numpy` / `pgvector` 向量加速与数据库向量检索 |
| `[multimodal]` | `pip install -e ".[multimodal]"` | `pypdf` / `pillow` PDF 与图像真实解析器 |
| `[scheduler]` | `pip install -e ".[scheduler]"` | `croniter` 扩展 Cron 解析（内置标准 5 段 Cron 解析器） |
| `[postgres]` | `pip install -e ".[postgres]"` | `psycopg`（PostgreSQL 连接池）与 `redis` 分布式租约/热缓存 |
| `[otel]` | `pip install -e ".[otel]"` | OpenTelemetry SDK 与 `prometheus-client` 导出 |

### 2. 环境自检与离线验证（无需 API Key）

```bash
python check_env.py
python -m pytest -q
python -m eval.run_eval
```

当前离线验证包含 **`check_env.py` 15 个入口与 V2.5 模块零可选依赖自检**、**168 项自动化测试**与 **12 条黄金回放评测用例**（工具轨迹召回率 100%、非法幻觉工具率 0%、平均事实忠实度 5.0/5.0、故障自愈率 100%）：

- **V2.0 基础内核 6 类验收形态 + 跨入口协同**（[`tests/test_stage18_v2_acceptance.py`](./tests/test_stage18_v2_acceptance.py)）：纯问答与逐回复评测、只读工具自愈重试与 Trace、缺参 `USER_INPUT` 挂起与跨重启续跑、高危写操作 `APPROVAL` 审批复核与 `ActionReceipt` 防重、外部 `EXTERNAL_SIGNAL` 回调与取消/截止、多 `AgentSpec` 组件热替换，以及 HTTP 提交 → CLI `/approve` → HTTP 读结果的跨入口协同。
- **V2.5 生态与生产就绪 6 大验收矩阵**（[`tests/test_v2_5_production_acceptance.py`](./tests/test_v2_5_production_acceptance.py) 及阶段 19–24 专题测试）：
  1. **MCP 与安全沙箱**：外部 MCP 工具命名空间发现、Schema 漂移守卫、受控凭据注入、SSRF/路径/子进程/容器沙箱，以及远端写断连后回执对账防双写。
  2. **条款级混合 RAG 与多模态**：Markdown/PDF/图片条款级切片与版本废止撤回、Embedding + BM25 混合检索与 Rerank、L3 长期记忆语义去重与 TTL，以及 `ArtifactRef` 无 Base64 污染流转。
  3. **长任务规划与渐进技能包**：10+ 步 `Plan`/`Todo` 持久化 checkpoint、遇错受限重规划与跨重启续跑跳过已完成项，以及 20+ `SkillPack` 按需渐进暴露工具。
  4. **A2A 远程协作与防失控**：`AgentCard` 发现、`EXTERNAL_SIGNAL` 异步回调验签与取消传播、Router / Supervisor / Maker-Checker 协作模板、`A→B→A` 循环委托拦截与共享预算熔断。
  5. **无人值守触发与事件闭环**：Cron/Interval/One-shot 定时调度、HMAC Webhook 验签与告警风暴去重合并、高危审批脱敏外推通知，以及死信队列（DLQ）重放治理。
  6. **生产集群底座与治理**：PostgreSQL/SQLite 共享持久化、多 Worker 租约锁与 fencing token 防脑裂、多租户零越权与限流配额（`429`）、OTel/Prometheus `/metrics` 零密钥泄漏、Prompt 注入拦停、灰度回滚 + Kill Switch 与灾备热备恢复。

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

| 定位维度 | 当前已具备（V2.0 内核 + V2.5 完整能力） | 明确部署边界（按基础设施自配） |
| :--- | :--- | :--- |
| **运行时与集群底座** | 异步流式 ReAct + `Workflow` + `Plan`/`Todo` 动态重规划 + `SkillPack` 渐进加载；默认本地原子 JSON 单机零依赖运行，同时内置 PostgreSQL/SQLite 共享持久化（乐观锁与 `action_key` 唯一约束）、Redis/SQLite 分布式 TTL 租约锁（带 fencing token）与多 Worker 队列 | 外部 PostgreSQL / Redis 实例、容器编排（K8s/Docker）需由宿主机或云环境提供，并按需安装 `[postgres]` |
| **工具、MCP 与安全沙箱** | `@registry.tool`、双门禁授权、四路外发脱敏、写前预占 `ActionReceipt` 对账防重；内置 **MCP stdio / HTTP-SSE 客户端、命名空间动态发现、Schema 漂移策略、MCP 资源桥接**，以及 **SSRF 守卫、路径/子进程/容器沙箱适配器与受控凭据注入** | 容器沙箱适配器负责构造只读/无网/限额隔离参数，实际 OS 隔离依赖宿主机 Docker/OCI 运行时 |
| **记忆、混合 RAG 与多模态** | L1 轮次窗口、L2 乐观锁异步摘要、**L3 语义+BM25 混合召回（去重/冲突合并/TTL）**、**条款级切片与版本废止管线**、**Embedding + BM25 RRF + Rerank 混合知识库（租户预过滤）**、**`ArtifactStore` 与图文/PDF 多模态解析（零 Base64 污染历史）** | 生产向量库与 PDF/图片真实解码依赖 `[rag]` / `[multimodal]` 可选包；对象存储真实驱动（S3/OSS）按 `ObjectBackend` 协议接入 |
| **多 Agent 协作与触发** | **A2A `AgentCard` 发现、跨服务 `trace_id` 透传、异步挂起回调与取消传播、Router / Supervisor / Maker-Checker 模板、循环委托/权限收缩/共享预算防失控**；**Cron/Interval 调度器、HMAC Webhook 路由与风暴去重、高危审批外推通知与 DLQ 重放** | 生产公网 Webhook 入口需配 TLS/反向代理；具体 IM/邮件/工单通知渠道通过 `NotificationChannel` 协议对接 |
| **观测、质量与生产治理** | `Trace → Span` 与瀑布图、**OTel Span 导出与 Prometheus `/metrics`**、真实成功条件与评测/审计/脱敏回放、**多租户数据隔绝与限流/日配额（`429`）**、**Prompt 注入与密钥泄漏护栏**、**灰度发布/回滚与 Kill Switch**、**在线热备/空库恢复/SHA-256 核验脚本** | 内置 API Key + 可注入 `identity_resolver`；企业级 SSO/OIDC/JWT、网关 WAF 与计费账单由上层平台承接 |

---

## 系统架构

```mermaid
flowchart TD
    entry["Python SDK / CLI / Web / FastAPI SSE / Webhooks / Scheduler"] --> gov["TenantGovernor · Canary · KillSwitch · Guardrails"]
    gov --> client["AgentClient · RunHandle · RunStatusView"]
    client --> orch["ReAct Engine · WorkflowRunner · Plan/Todo · SkillPack"]
    orch --> collab["A2A Client & Multi-Agent Patterns (Router / Supervisor / Maker-Checker)"]
    mem["L1/L2/L3 Memory · Hybrid RAG · Ingestion · ArtifactStore"] --> orch
    orch --> llm["AsyncLLM (Streaming · Retry · Fallback · Capabilities · Egress)"]
    orch --> tools["ToolExecutor · MCP Client/Adapter · Sandbox · ActionReceipt"]
    orch --> runtime["RunStore / Shared SQL · Distributed Lease & Worker Queue"]
    orch --> obs["Trace/Span · OTel · Prometheus /metrics · Eval · Audit · DR"]
```

### 核心运行时内核（V2.0 基线）

| 模块 | 核心能力 | 主要文件 |
| :--- | :--- | :--- |
| **1. 异步流式 LLM** | `AsyncOpenAI` 流式吐字、思考链透传、按 `tc.index` 拼接分片 `tool_calls`、未吐字前指数退避重试与主备降级、调用前能力（含 `VISION`/`AUDIO`/`EMBEDDING`）校验 | [`agent/llm/provider.py`](./agent/llm/provider.py) · [`agent/llm/capabilities.py`](./agent/llm/capabilities.py) |
| **2. 分层记忆与知识治理** | L1 Token 预算按 `USER` 轮次裁剪 + `sanitize()` 配对修复、L2 乐观锁异步滚动摘要、L3 用户隔离 BM25/语义混合记忆、`KnowledgeStore` 范围/过期/撤回/预算/溯源治理 | [`agent/memory/`](./agent/memory/) |
| **3. 受控工具执行网关** | `@registry.tool` 自动生成 Schema、入参/出参 Pydantic 校验、AST 安全计算器、并发限流与超时读写分流、双门禁授权、四路外发脱敏/拦截、写前预占 `ActionReceipt` 对账防双写 | [`agent/tools/`](./agent/tools/) · [`agent/data_policy.py`](./agent/data_policy.py) · [`agent/execution_policy.py`](./agent/execution_policy.py) |
| **4. 独立运行与持久恢复** | 每次任务独立 `run_id` 原子落盘，受控状态机转移，统一承载 `APPROVAL` / `USER_INPUT` / `EXTERNAL_SIGNAL` 三类挂起并跨重启恢复，支持取消、截止与并发互斥 | [`agent/run_state.py`](./agent/run_state.py) · [`agent/run_store.py`](./agent/run_store.py) · [`agent/run_lifecycle.py`](./agent/run_lifecycle.py) · [`agent/run_wait.py`](./agent/run_wait.py) · [`agent/run_control.py`](./agent/run_control.py) |
| **5. 定义、扩展点与编排** | `AgentSpec` + `config_hash` 版本指纹、`AgentCatalog` 冲突拦截、7 阶段 `HookManager`（`fail_open`/`fail_closed` 与策略阻断）、可组合 `Workflow`（含异步信号等待步骤） | [`agent/agent_spec.py`](./agent/agent_spec.py) · [`agent/hooks.py`](./agent/hooks.py) · [`agent/workflow.py`](./agent/workflow.py) |
| **6. 质量判定、评测与审计** | 任务成功条件与虚假成功声明检测、强约束 `ReplyEvaluationRecord`、规则优先 + 可替换模型裁判 + 人工校准、跨存储审计包与脱敏回放、结果更正下游引用定位 | [`agent/success_criteria.py`](./agent/success_criteria.py) · [`agent/evaluation_record.py`](./agent/evaluation_record.py) · [`agent/evaluators.py`](./agent/evaluators.py) · [`agent/audit.py`](./agent/audit.py) · [`agent/replay.py`](./agent/replay.py) |
| **7. 可观测性** | `contextvars` 透传 `Trace → Span` 树、TTFT 与 Token 统计、按日 JSONL 脱敏导出、结构化日志自动注入 `trace_id`/`session_id`、终端 ASCII 瀑布图 | [`agent/observability/`](./agent/observability/) |
| **8. 多端统一接入** | 统一 Python SDK、FastAPI `/v2/runs/*` 与兼容 `/v1/*` 路由、异步流式 CLI（`/runs` `/approve` `/input` `/signal` `/cancel` `/trace`）、单页 Web 运行工作台 | [`agent/client.py`](./agent/client.py) · [`app/main.py`](./app/main.py) · [`app/static/index.html`](./app/static/index.html) · [`main.py`](./main.py) |

### 生态扩展与生产底座（V2.5 新增，阶段 19–24）

| 模块 | 核心能力 | 主要文件 |
| :--- | :--- | :--- |
| **9. MCP 与安全沙箱** | MCP stdio / HTTP-SSE 传输与断连重连、多 Server 命名空间工具发现、Schema 漂移守卫、MCP 资源桥接；SSRF 防内网穿透、路径/子进程/容器沙箱与受控凭据脱敏注入 | [`agent/tools/mcp/`](./agent/tools/mcp/) · [`agent/tools/sandbox.py`](./agent/tools/sandbox.py) |
| **10. 混合 RAG 与多模态** | Markdown/PDF/图像文档导入与条款级切片、版本替代与三态撤回策略、Embedding + BM25 RRF 混合检索与 Rerank、L3 语义去重/冲突合并/TTL、`ArtifactStore` 与多模态解析 | [`agent/memory/ingestion.py`](./agent/memory/ingestion.py) · [`agent/memory/vector_store.py`](./agent/memory/vector_store.py) · [`agent/artifacts.py`](./agent/artifacts.py) |
| **11. 长任务规划与技能包** | 显式 `Plan` / `Todo` 状态机与证据门禁、checkpoint 持久化、遇错受限重规划与跨重启续跑；`SkillPack` / `ProgressiveSkillManager` 按需渐进暴露工具并审计切换 | [`agent/planning.py`](./agent/planning.py) · [`agent/skills.py`](./agent/skills.py) |
| **12. A2A 与多 Agent 协作** | `AgentCard` 注册与发现、`RemoteAgentClient` 异步长任务回调验签/轮询/取消传播、Router / Supervisor-Worker / Maker-Checker 协作模板、循环委托与共享预算防失控 | [`agent/collab/`](./agent/collab/) |
| **13. 定时与事件触发闭环** | Cron/Interval/One-shot 调度器（最小权限与强制预算）、HMAC Webhook 路由与告警风暴去重合并、高危挂起脱敏外推通知、死信队列（DLQ）管理与重放 | [`agent/triggers/`](./agent/triggers/) |
| **14. 共享存储、分布式与治理** | PostgreSQL/SQLite 共享持久化与迁移脚本、Redis/SQLite 分布式租约锁（fencing token）与多 Worker 队列、多租户隔离与限流配额、OTel/Prometheus、Prompt 注入护栏、灰度回滚/Kill Switch 与热备恢复 | [`agent/storage/`](./agent/storage/) · [`agent/runtime/`](./agent/runtime/) · [`agent/governance/`](./agent/governance/) · [`agent/observability/otel.py`](./agent/observability/otel.py) · [`migrations/001_v2_5_shared_storage.sql`](./migrations/001_v2_5_shared_storage.sql) · [`scripts/backup_restore.py`](./scripts/backup_restore.py) |

---

## HTTP / SSE 接口一览

服务启动后暴露统一 **`/v2/*`** 接口、可观测性指标与兼容 **`/v1/*`** 接口：

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /` | 单页 Web 运行工作台（流式对话、运行检查器、三类等待交互与评分展示） |
| `GET /healthz` | 健康检查与版本契约信息 |
| `GET /metrics` | Prometheus 文本格式运行时指标导出（Token / 请求 / 延迟 / 错误计数） |
| `POST /v2/runs` | 提交任务（支持同步 `200`、后台 `background=true` `202`、流式 `stream=true` SSE；启用 `TenantGovernor` 时自动执行租户限流/并发/配额拦截返回 `429`） |
| `GET /v2/runs/{run_id}` | 查询运行状态、阶段与等待单 |
| `GET /v2/runs/{run_id}/result` | 读取终态 `TaskResult`（未终态返回 `409 run_not_ready`） |
| `GET /v2/sessions/{session_id}/runs` | 列出指定会话下的全部运行 |
| `POST /v2/runs/{run_id}/resume` | 审批唤醒（与首次提交复用一致的身份/权限校验） |
| `POST /v2/runs/{run_id}/input` | 补输入唤醒 |
| `POST /v2/runs/{run_id}/signal` | 外部异步信号唤醒 |
| `POST /v2/runs/{run_id}/cancel` | 取消等待中或执行中的运行 |
| `POST /v2/webhooks/{trigger_id}` | Webhook 事件入口（HMAC 验签、告警风暴去重合并、触发新任务或唤醒 `EXTERNAL_SIGNAL`） |
| `POST /v1/chat/stream` · `POST /v1/chat` · `POST /v1/chat/approve` · `GET/DELETE /v1/sessions/{session_id}` · `GET /v1/sessions` | V1 兼容路由 |

---

## 版本与兼容约定

| 维度 | 当前值 | 策略 |
| :--- | :--- | :--- |
| Python 包版本 | `0.2.5` | 对应 V2.5 完整生态与生产底座发布；对外统一入口 `agent`（PEP 562 延迟导出） |
| SDK / 契约版本 | `SDK_VERSION=2.0.0` / `SDK_CONTRACT_VERSION=1` | 通过 `/healthz` 与 SSE 响应头暴露，100% 兼容 V2.0 调用方 |
| 事件流协议 | `EVENT_PROTOCOL_VERSION=1` | 事件字段只增不删（V2.5 增量新增 `PLAN_UPDATED`） |
| 会话与持久记录 | `SESSION_STATE_VERSION=2` / `RUN_RECORD_VERSION=1` / `EVALUATION_RECORD_VERSION=1` / `AUDIT_BUNDLE_VERSION=1` | 兼容既有合法旧版，未知更高版本显式拒读 |

> **为什么包版本是 `0.2.5` 而 `SDK_VERSION` 是 `2.0.0`？** `0.2.5` 反映的是 Python 包在 1.0 之前的演进里程碑（从 `0.2.0` V2.0 内核升级至包含阶段 19–24 的 V2.5 生产底座）；而 `SDK_VERSION=2.0.0` 与 `/v2/runs/*` 标识的是**对外接口契约代际**——保持 V2.0 `TaskRequest → RunHandle → TaskResult` 契约向后兼容，不因扩展生态模块而破坏既有调用方。

---

## 后续演进方向

V2.5 已完成通用 Agent 框架与生产治理底座的全部核心契约（阶段 19–24 全验收），后续重点面向真实接入与行业样板：

- **生产连接器生态**：开箱即用的 Slack / 飞书 / 钉钉 / Email 审批通知驱动、S3 / OSS 对象存储 `ObjectBackend` 驱动，以及 Qdrant / Milvus 外部向量库适配器
- **行业参考样板（V3）**：基于已验收内核与 V2.5 组件构建端到端垂直业务参考实现（合规文档审阅、运维值守与审批联动等）
- **管理控制面 UI**：在 Web 工作台补充灰度权重调节、Kill Switch 开关、Trigger 调度列表、DLQ 重放与租户配额看板

---

## 项目结构

```text
agent-core/
├── agent/
│   ├── client.py · factory.py       # 统一 Python SDK 与依赖装配工厂
│   ├── engine/ · llm/               # 异步流式 ReAct 引擎、事件协议、LLM Provider 与能力注册表
│   ├── memory/ · artifacts.py       # L1/L2/L3 记忆、条款级导入、Hybrid RAG 与多模态产物存储
│   ├── tools/                       # @registry.tool、策略、ActionReceipt、MCP 客户端/适配与沙箱
│   ├── planning.py · skills.py      # 显式长任务规划/重规划与渐进技能包管理
│   ├── collab/ · triggers/          # A2A 远程协作/防失控模板、Cron/Webhook 调度、通知与 DLQ
│   ├── storage/ · runtime/          # PostgreSQL/SQLite 共享持久化、分布式租约锁与多 Worker 队列
│   ├── governance/ · observability/ # 多租户配额、安全护栏、灰度/Kill Switch、Trace/OTel/Prometheus
│   └── run_*.py · workflow.py · hooks.py · audit.py · evaluators.py
├── app/                             # FastAPI HTTP/SSE/Webhook/Metrics 网关与单页 Web 工作台
├── migrations/                      # 共享 SQL 存储建表迁移脚本（PostgreSQL 14+ / SQLite）
├── scripts/                         # 在线热备、空库恢复与 SHA-256 完整性核验工具
├── eval/                            # 离线回放 + --live 自动化回归评测流水线
├── examples/                        # 可运行 SDK 示例（含审批挂起与防重回执演示）
├── tests/                           # 168 项离线自动化测试（V2.0 + V2.5 全验收矩阵）
├── main.py · check_env.py           # 异步流式 CLI 与零可选依赖环境自检脚本
```

---

## 参与贡献与开源协议

- **贡献代码**：欢迎提交 PR，请参阅 [CONTRIBUTING.md](./CONTRIBUTING.md)（提交前请运行 `check_env.py`、`pytest` 与 `eval.run_eval`）。
- **问题反馈**：缺陷报告与功能建议请提交至 [GitHub Issues](https://github.com/ssauuuuuu/agent-core/issues)。
- **安全披露**：如发现安全漏洞，请按 [SECURITY.md](./SECURITY.md) 指引私下反馈。
- **开源协议**：本项目基于 [Apache License 2.0](./LICENSE) 开源。
