# agent-core

> Lightweight, zero-heavy-framework Python AI Agent runtime with durable runs, MCP & sandboxing, Hybrid RAG, planning, A2A collaboration, triggers, and production governance.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](./pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.5-informational)](./pyproject.toml)
[![CI](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml)

[中文](./README.md) | [English](./README_EN.md) | [License](./LICENSE) | [Contributing](./CONTRIBUTING.md) | [Security](./SECURITY.md)

<!-- TODO: Record a 30-second GIF of the Web Workbench streaming + approval flow, save it to docs/assets/demo.gif, and uncomment below
![agent-core Web Workbench Demo](./docs/assets/demo.gif)
-->

---

## Why `agent-core`?

Most agent prototypes hit the same runtime and operational failure modes once they move beyond toy scripts:

- **Broken streams and duplicate side effects**: A tool timeout, remote MCP disconnect, or worker crash can lose state or execute the same write twice on retry/resume. `agent-core` tracks every task under a durable `run_id` state machine with fenced distributed lease locks, and guards side effects with write-ahead `ActionReceipt` claims plus pluggable `reconciler` checks.
- **Unbounded tool access, data leakage, and false-success claims**: Production workloads cannot expose raw tools and sensitive fields directly to an LLM. The runtime enforces dual-gate `ToolPolicy` authorization (visibility + execution), unified 4-path `DataEgressPolicy` redaction/blocking, SSRF/path/container sandboxes, prompt-injection and secret-leak guardrails, mandatory `APPROVAL` suspension for high-risk writes, and grounded `TaskSuccessCriteria` checks.
- **Minimal core without blocking production scale**: Many teams want a readable, fully offline-testable foundation instead of opaque framework abstractions. `agent-core` decouples models, memory, retrieval, tools, workflows, triggers, and governance through explicit `Protocol` interfaces — **5 mandatory packages out of the box, with optional drop-in MCP, Hybrid RAG, multimodal artifacts, A2A, shared SQL/Redis, and OpenTelemetry**.

> **Minimal mandatory dependencies (zero LangChain / LlamaIndex)**: Per [`pyproject.toml`](./pyproject.toml), the core runtime installs only **5 packages** — `openai>=1.40`, `pydantic>=2.7`, `fastapi>=0.110`, `uvicorn>=0.29`, and `python-dotenv>=1.0`. All V2.5 ecosystem and cluster integrations live under optional extras (`[tokens]`, `[mcp]`, `[rag]`, `[multimodal]`, `[scheduler]`, `[postgres]`, `[otel]`), and **all 168 automated tests pass with zero optional extras installed**.

| Project | Design Focus & Trade-offs | Best Fit |
| :--- | :--- | :--- |
| **`agent-core`** | Zero-heavy-framework Python agent runtime and production governance base; runs single-node with 5 deps and scales cleanly with built-in MCP/sandboxes, Hybrid RAG, planning/skills, A2A, triggers, shared SQL/locks, quotas, OTel, and DR | Teams that want full ownership of execution semantics, strict side-effect safety, and a clean path from local prototypes to multi-worker production |
| **LangGraph** | Graph-based stateful orchestration ecosystem with mature checkpointers, visual Studio tooling, and deep LangChain integrations | Applications needing complex cyclic multi-agent graphs and turnkey LangChain ecosystem integrations |
| **smolagents** | Minimalist Hugging Face agent library emphasizing code-driven tool execution (`CodeAgent`) and quick iteration | Rapid prototyping, research experiments, and workflows closely aligned with Hugging Face tooling |

---

## Quick Start (3 Minutes)

### 1. Clone and Install (Python 3.11+)

```bash
git clone https://github.com/ssauuuuuu/agent-core.git && cd agent-core
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# macOS / Linux
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional V2.5 extras (none required for core execution or offline tests):

| Extra | Install Command | Purpose |
| :--- | :--- | :--- |
| `[tokens]` | `pip install -e ".[tokens]"` | Exact token counting via `tiktoken` (falls back to heuristic estimator) |
| `[mcp]` | `pip install -e ".[mcp]"` | Official MCP SDK interop (built-in zero-dep JSON-RPC stdio / HTTP-SSE client included) |
| `[rag]` | `pip install -e ".[rag]"` | `numpy` / `pgvector` acceleration for vector search |
| `[multimodal]` | `pip install -e ".[multimodal]"` | `pypdf` / `pillow` real PDF and image parsers |
| `[scheduler]` | `pip install -e ".[scheduler]"` | `croniter` extended cron parsing (built-in 5-field cron parser included) |
| `[postgres]` | `pip install -e ".[postgres]"` | `psycopg` connection pools and `redis` distributed leases / hot cache |
| `[otel]` | `pip install -e ".[otel]"` | OpenTelemetry SDK and `prometheus-client` integration |

### 2. Offline Verification (No API Key Required)

```bash
python check_env.py
python -m pytest -q
python -m eval.run_eval
```

Offline checks verify **15 core + V2.5 module imports with zero optional extras (`check_env.py`)**, **168 automated tests**, and **12 golden replay evaluation cases** (100% trajectory recall, 0% hallucinated tool rate, 5.0/5.0 faithfulness, 100% resilience):

- **V2.0 Core Acceptance (6 patterns + cross-entrypoint flow, [`tests/test_stage18_v2_acceptance.py`](./tests/test_stage18_v2_acceptance.py))**: Direct Q&A + per-reply evaluation, read-only self-healing retry + tracing, `USER_INPUT` restart-safe resume reusing completed steps, high-risk `APPROVAL` with consistent RBAC + `ActionReceipt` idempotency, `EXTERNAL_SIGNAL` + deadlines + cancellation, swappable multi-agent components, and **HTTP submit → CLI `/approve` → HTTP result** coordination.
- **V2.5 Production Readiness Matrix (6 suites, [`tests/test_v2_5_production_acceptance.py`](./tests/test_v2_5_production_acceptance.py) & stage suites)**:
  1. **MCP & Sandboxing**: Namespaced external MCP discovery, schema drift policies, scoped credential injection, SSRF/path/subprocess/container sandboxes, and post-disconnect receipt reconciliation preventing double writes.
  2. **Clause-Level Hybrid RAG & Multimodality**: Markdown/PDF/image ingestion with clause chunking, version superseding/revocation, Embedding + BM25 RRF + Rerank with tenant prefiltering, L3 semantic dedup/TTL, and `ArtifactRef` flow with zero Base64 history bloat.
  3. **Long-Horizon Planning & Skill Packs**: 10+ step `Plan`/`Todo` checkpoints, bounded replanning, restart-safe resume skipping completed tasks, and 20+ `SkillPack` progressive tool loading.
  4. **A2A Collaboration & Anti-Runaway Guards**: `AgentCard` discovery, signed `EXTERNAL_SIGNAL` async callbacks + cancellation propagation, Router / Supervisor / Maker-Checker templates, `A→B→A` cycle blocking, privilege narrowing, and shared budget cutoffs.
  5. **Unattended Triggers & Event Loop**: Cron/Interval/One-shot scheduling with least-privilege service accounts, HMAC Webhook verification + alert storm deduplication, redacted approval notifications, and Dead-Letter Queue (DLQ) replay.
  6. **Cluster Runtime & Production Governance**: Shared PostgreSQL/SQLite persistence, multi-worker lease takeover with fencing token rejection, strict tenant isolation + `429` rate/quota enforcement, zero-secret-leak OTel/Prometheus `/metrics`, prompt-injection blocking, canary rollback + Kill Switch, and backup/restore verification.

### 3. Run the CLI or Web Workbench

Copy [`.env.example`](./.env.example) to `.env` and configure any OpenAI-compatible API key, base URL, and model name:

```bash
# Streaming CLI (/runs /run /approve /input /signal /cancel /trace)
python main.py

# FastAPI HTTP/SSE/Webhook/Metrics gateway & Web workbench (http://127.0.0.1:8000)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Inspect the latest trace waterfall directly in the terminal:

```bash
python -m agent.observability.view
```

```text
Trace 7c949b5753b44d109da31e18f91d0635  session=demo_session  status=ok
输入: Compute (128 + 256) * 3 and tell me the current time.
总耗时: 377 ms   Token: {'prompt_tokens': 710, 'completion_tokens': 47, 'total_tokens': 757}
----------------------------------------------------------------------------------------------------
step:step-1                       |  ████████████████                      |    154.2 ms
  memory:build_context            |  █                                     |      0.3 ms
  llm:chat.completions            |  ████████████████                      |    152.7 ms  ttft=91.4ms
  tool:calculator                 |                  █                     |      0.8 ms
  tool:get_current_time           |                  █                     |      0.7 ms
step:step-2                       |                   ████████████████████ |    192.6 ms
  memory:build_context            |                   █                    |      0.3 ms
  llm:chat.completions            |                   ███████████████      |    147.1 ms  ttft=86.1ms
```

---

## Python SDK Examples

### Example 1: Minimal Run

```python
import asyncio
from agent import AgentClient, TaskRequest
from agent.config import load_config


async def main() -> None:
    cfg = load_config()
    client = AgentClient.from_config(cfg)

    request = TaskRequest(
        session_id="demo_session",
        text="Compute (128 + 256) * 3 and tell me the current time.",
    )
    result = await client.run(request)
    print(result.outcome.value, result.text)


if __name__ == "__main__":
    asyncio.run(main())
```

### Example 2: High-Risk Write Approval + Resume + `ActionReceipt` Idempotency

Register a high-risk write tool with `@registry.tool`: submitting a task suspends the run into `WAITING (APPROVAL)`, calling `handle.resume(approve=True)` continues the same `run_id`, and `ActionReceipt` persists a deterministic `action_key` to prevent duplicate writes across retries or restarts:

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
    """Issue an order refund (high-risk write guarded by approval and ActionReceipt)."""
    return f"refunded order={order_id}, amount={amount}, key={ctx.action_key}"


async def main() -> None:
    cfg = load_config()
    receipt_store = JsonFileActionReceiptStore(cfg.receipts_dir)
    client = AgentClient.from_config(cfg, registry=registry, receipt_store=receipt_store)

    handle = await client.submit(TaskRequest(session_id="ops_1", text="Refund 99.5 for order ORD-1001"))
    status = await handle.status()
    assert status.phase is RunPhase.WAITING and status.wait is not None
    assert status.wait.kind is WaitKind.APPROVAL          # Persisted suspension awaiting approval

    resumed = await handle.resume(approve=True)          # Human approval resumes the same run_id
    result = await resumed.result(raise_if_not_terminal=True)
    receipts = await receipt_store.list_by_run(handle.run_id)
    assert receipts[0].status is ActionReceiptStatus.SUCCEEDED
    print(result.outcome.value, receipts[0].action_key, result.text)


if __name__ == "__main__":
    asyncio.run(main())
```

> See [`examples/approval_receipt_demo.py`](./examples/approval_receipt_demo.py) for a self-contained runnable script — run `python examples/approval_receipt_demo.py` offline (no API key required) to verify approval suspension, resume, and duplicate-dispatch replay protection (`--live` connects to your configured model).

---

## Current Scope & Explicit Boundaries

| Area | Included Out of the Box (V2.0 Core + V2.5 Production) | Explicit Deployment Boundaries |
| :--- | :--- | :--- |
| **Runtime & Cluster Base** | Async streaming ReAct + `Workflow` + `Plan`/`Todo` replanning + `SkillPack` progressive loading; single-node atomic JSON by default, plus shared PostgreSQL/SQLite persistence (optimistic locking + unique `action_key`), Redis/SQLite TTL lease locks with fencing tokens, and multi-worker queues | External PostgreSQL/Redis clusters and container orchestrators (K8s/Docker) are provisioned by your environment (`pip install -e ".[postgres]"`) |
| **Tools, MCP & Sandboxing** | Declarative `@registry.tool`, dual-gate RBAC, 4-path egress redaction, write-ahead `ActionReceipt` reconciliation; **MCP stdio / HTTP-SSE client, namespaced dynamic discovery, schema drift guard, resource bridge**, plus **SSRF guard, path/subprocess/container sandbox adapters, and scoped credential injection** | `ContainerSandboxAdapter` builds isolated mount/network/resource specs; OS-level isolation depends on host Docker/OCI runtime |
| **Memory, Hybrid RAG & Multimodality** | L1 turn window, L2 async rolling summary, **L3 BM25 + semantic hybrid recall (dedup/conflict merge/TTL)**, **clause-level chunking & versioned ingestion**, **Embedding + BM25 RRF + Rerank store with scope prefilter**, and **`ArtifactStore` + image/PDF multimodal parsers (zero Base64 history bloat)** | Optional vector/PDF/image backends install via `[rag]` / `[multimodal]`; cloud object storage drivers (S3/OSS) plug into `ObjectBackend` |
| **Multi-Agent & Triggers** | **A2A `AgentCard` discovery, cross-service `trace_id` propagation, async callback/poll/cancel, Router / Supervisor / Maker-Checker templates, cycle/privilege/budget anti-runaway guards**; **Cron/Interval scheduler, HMAC Webhook router with storm dedup, approval notifications & DLQ replay** | Production webhooks require TLS ingress; concrete IM/email/ticketing delivery plugs into `NotificationChannel` |
| **Observability & Governance** | `Trace → Span` + ASCII waterfall, **OTel span exporter & Prometheus `/metrics`**, grounded evaluation/audit/replay, **tenant-scoped store facade + `429` rate/concurrency/daily token quotas**, **prompt-injection & secret-leak guardrails**, **canary rollback & runtime Kill Switch**, and **backup/restore DR CLI** | Built-in API keys + pluggable `identity_resolver`; enterprise SSO/OIDC/JWT, edge WAF, and billing belong at the gateway layer |

---

## Architecture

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

### Core Runtime Kernel (V2.0 Baseline)

| Module | Capabilities | Key Files |
| :--- | :--- | :--- |
| **1. Async Streaming LLM** | `AsyncOpenAI` token streaming, reasoning passthrough, indexed `tool_calls` chunk assembly, pre-emission exponential backoff + fallback failover, capability checks (incl. `VISION`/`AUDIO`/`EMBEDDING`) | [`agent/llm/provider.py`](./agent/llm/provider.py) · [`agent/llm/capabilities.py`](./agent/llm/capabilities.py) |
| **2. Tiered Memory & Knowledge** | L1 token-budget turn trimming + `sanitize()` pairing repair, L2 async rolling summary (optimistic concurrency), L3 user-scoped BM25/semantic memory, governed `KnowledgeStore` | [`agent/memory/`](./agent/memory/) |
| **3. Controlled Tool Gateway** | `@registry.tool` schema generation, Pydantic input/output contracts, AST safe calculator, concurrency & read/write timeout split, dual-gate RBAC, 4-path egress redaction, write-ahead `ActionReceipt` reconciliation | [`agent/tools/`](./agent/tools/) · [`agent/data_policy.py`](./agent/data_policy.py) · [`agent/execution_policy.py`](./agent/execution_policy.py) |
| **4. Durable Runs & Resume** | Per-task atomic `run_id` persistence, guarded state transitions, unified `APPROVAL` / `USER_INPUT` / `EXTERNAL_SIGNAL` suspension across restarts, cancellation, deadlines, and concurrency locks | [`agent/run_state.py`](./agent/run_state.py) · [`agent/run_store.py`](./agent/run_store.py) · [`agent/run_lifecycle.py`](./agent/run_lifecycle.py) · [`agent/run_wait.py`](./agent/run_wait.py) · [`agent/run_control.py`](./agent/run_control.py) |
| **5. Specs, Hooks & Workflows** | `AgentSpec` with `config_hash` fingerprinting, `AgentCatalog` conflict guards, 7-stage `HookManager` (`fail_open`/`fail_closed` + policy blocks), composable `Workflow` (including async signal wait steps) | [`agent/agent_spec.py`](./agent/agent_spec.py) · [`agent/hooks.py`](./agent/hooks.py) · [`agent/workflow.py`](./agent/workflow.py) |
| **6. Quality, Eval & Audit** | Grounded success criteria & false-success detection, strict `ReplyEvaluationRecord`, rule-first + pluggable model judge + human calibration, cross-store redacted `AuditBundle`, sanitized replay & downstream correction tracing | [`agent/success_criteria.py`](./agent/success_criteria.py) · [`agent/evaluation_record.py`](./agent/evaluation_record.py) · [`agent/evaluators.py`](./agent/evaluators.py) · [`agent/audit.py`](./agent/audit.py) · [`agent/replay.py`](./agent/replay.py) |
| **7. Observability** | `contextvars`-propagated `Trace → Span` trees, TTFT & token usage tracking, daily redacted JSONL export, structured logs with `trace_id`/`session_id`, terminal ASCII waterfall viewer | [`agent/observability/`](./agent/observability/) |
| **8. Unified Entrypoints** | Python SDK, FastAPI `/v2/runs/*` & `/v1/*` routes, async streaming CLI (`/runs` `/approve` `/input` `/signal` `/cancel` `/trace`), single-page Web workbench | [`agent/client.py`](./agent/client.py) · [`app/main.py`](./app/main.py) · [`app/static/index.html`](./app/static/index.html) · [`main.py`](./main.py) |

### Ecosystem & Production Runtime (V2.5 Additions, Stages 19–24)

| Module | Capabilities | Key Files |
| :--- | :--- | :--- |
| **9. MCP & Sandboxing** | MCP stdio / HTTP-SSE transports with reconnect, namespaced multi-server tool discovery, schema drift guard, MCP resource bridge; SSRF guard, path/subprocess/container sandboxes & scoped credential redaction | [`agent/tools/mcp/`](./agent/tools/mcp/) · [`agent/tools/sandbox.py`](./agent/tools/sandbox.py) |
| **10. Hybrid RAG & Multimodality** | Markdown/PDF/image ingestion with clause-level chunking, version superseding & 3 revocation modes, Embedding + BM25 RRF + Rerank hybrid store, L3 semantic dedup/conflict merge/TTL, `ArtifactStore` & multimodal parsers | [`agent/memory/ingestion.py`](./agent/memory/ingestion.py) · [`agent/memory/vector_store.py`](./agent/memory/vector_store.py) · [`agent/artifacts.py`](./agent/artifacts.py) |
| **11. Planning & Skill Packs** | Explicit `Plan`/`Todo` state model with evidence gates, checkpoint roundtrip, bounded replanning & restart-safe resume; `SkillPack` / `ProgressiveSkillManager` for on-demand tool exposure and audited switching | [`agent/planning.py`](./agent/planning.py) · [`agent/skills.py`](./agent/skills.py) |
| **12. A2A & Multi-Agent** | `AgentCard` registry, `RemoteAgentClient` signed async callbacks / polling / cancel propagation, Router / Supervisor-Worker / Maker-Checker workflows, delegation cycle/privilege/shared-budget guards | [`agent/collab/`](./agent/collab/) |
| **13. Triggers & Event Loop** | Cron/Interval/One-shot scheduler (least-privilege service account + mandatory budget), HMAC Webhook router with storm deduplication, redacted approval notifier & Dead-Letter Queue (DLQ) replay | [`agent/triggers/`](./agent/triggers/) |
| **14. Storage, Distributed & Governance** | PostgreSQL/SQLite shared stores & SQL migration, Redis/SQLite fenced lease locks & multi-worker queue, tenant isolation & `429` quotas, OTel/Prometheus, prompt-injection guardrails, canary/Kill Switch & DR CLI | [`agent/storage/`](./agent/storage/) · [`agent/runtime/`](./agent/runtime/) · [`agent/governance/`](./agent/governance/) · [`agent/observability/otel.py`](./agent/observability/otel.py) · [`migrations/001_v2_5_shared_storage.sql`](./migrations/001_v2_5_shared_storage.sql) · [`scripts/backup_restore.py`](./scripts/backup_restore.py) |

---

## HTTP / SSE Endpoints

The FastAPI gateway exposes the unified **`/v2/*`** API, Prometheus metrics, and backward-compatible **`/v1/*`** routes:

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Single-page Web workbench (streaming chat, run inspector, wait controls, evaluation scores) |
| `GET /healthz` | Health check and version contract metadata |
| `GET /metrics` | Prometheus text exposition format metrics (`MetricsRegistry`) |
| `POST /v2/runs` | Submit a task (sync `200`, `background=true` `202`, or `stream=true` SSE; enforces `429` rate/concurrency/quota limits when `TenantGovernor` is configured) |
| `GET /v2/runs/{run_id}` | Inspect run phase, wait record, checkpoints, and evaluations |
| `GET /v2/runs/{run_id}/result` | Read terminal `TaskResult` (`409 run_not_ready` if still active or waiting) |
| `GET /v2/sessions/{session_id}/runs` | List all runs under a session |
| `POST /v2/runs/{run_id}/resume` | Resume `APPROVAL` wait (re-validating caller identity and permissions) |
| `POST /v2/runs/{run_id}/input` | Resume `USER_INPUT` wait |
| `POST /v2/runs/{run_id}/signal` | Resume `EXTERNAL_SIGNAL` wait |
| `POST /v2/runs/{run_id}/cancel` | Cancel a waiting or running execution |
| `POST /v2/webhooks/{trigger_id}` | Inbound webhook router (HMAC verification, storm deduplication, trigger launch or `EXTERNAL_SIGNAL` wakeup) |
| `POST /v1/chat/stream` · `POST /v1/chat` · `POST /v1/chat/approve` · `GET/DELETE /v1/sessions/{session_id}` · `GET /v1/sessions` | V1 compatible routes |

---

## Versioning & Compatibility

| Dimension | Current Value | Policy |
| :--- | :--- | :--- |
| Package version | `0.2.5` | V2.5 ecosystem & production runtime release; unified `agent` entrypoint with PEP 562 lazy exports |
| SDK & contract version | `SDK_VERSION=2.0.0` / `SDK_CONTRACT_VERSION=1` | Exposed via `/healthz` and SSE headers; 100% backward-compatible with V2.0 callers |
| Event stream protocol | `EVENT_PROTOCOL_VERSION=1` | Additive-only event schema changes (adds `PLAN_UPDATED` in V2.5) |
| Persisted records | `SESSION_STATE_VERSION=2` / `RUN_RECORD_VERSION=1` / `EVALUATION_RECORD_VERSION=1` / `AUDIT_BUNDLE_VERSION=1` | Reads legacy valid versions; explicitly rejects unknown future schema versions |

> **Why is the package `0.2.5` while `SDK_VERSION` is `2.0.0`?** Package version `0.2.5` tracks pre-1.0 library releases (advancing from `0.2.0` V2.0 core to the full V2.5 ecosystem & production runtime); `SDK_VERSION=2.0.0` and `/v2/runs/*` denote the stable **API contract generation** — preserving full compatibility with existing V2.0 callers and `/v1/*` routes.

---

## Next Steps

With V2.5 (Stages 19–24) complete and verified, upcoming work focuses on concrete adapters and vertical reference apps:

- **Turnkey Connectors**: Out-of-the-box Slack / Feishu / Email `NotificationChannel` connectors, S3 / OSS `ObjectBackend` drivers, and managed vector database adapters (Qdrant / Milvus)
- **Domain Reference Blueprints (V3)**: End-to-end vertical templates (compliance review, operations copilot with approval chains) built directly on the V2.5 runtime
- **Control Plane UI**: Web views for canary traffic weights, Kill Switch toggles, trigger schedules, DLQ inspection, and tenant quota dashboards

---

## Project Structure

```text
agent-core/
├── agent/
│   ├── client.py · factory.py       # Unified Python SDK and assembly factory
│   ├── engine/ · llm/               # Async streaming ReAct engine, events, LLM provider & capabilities
│   ├── memory/ · artifacts.py       # L1/L2/L3 memory, clause ingestion, Hybrid RAG & artifact store
│   ├── tools/                       # @registry.tool, policies, ActionReceipt, MCP & sandboxes
│   ├── planning.py · skills.py      # Explicit Plan/Todo replanning & progressive SkillPack loader
│   ├── collab/ · triggers/          # A2A collaboration/anti-runaway, Cron/Webhook, notifier & DLQ
│   ├── storage/ · runtime/          # Shared SQL stores, fenced distributed leases & worker queue
│   ├── governance/ · observability/ # Tenant quotas, guardrails, canary/Kill Switch, Trace/OTel/Metrics
│   └── run_*.py · workflow.py · hooks.py · audit.py · evaluators.py
├── app/                             # FastAPI HTTP/SSE/Webhook/Metrics gateway & Web UI
├── migrations/                      # Shared SQL baseline migration (PostgreSQL 14+ / SQLite)
├── scripts/                         # Online hot backup, clean restore & SHA-256 verification CLI
├── eval/                            # Offline replay + --live regression evaluation pipeline
├── examples/                        # Runnable SDK demos (approval suspend & receipt idempotency)
├── tests/                           # 168 offline automated tests (V2.0 + V2.5 acceptance matrices)
├── main.py · check_env.py           # Async streaming CLI & zero-optional-dep environment check
```

---

## Contributing, Security & License

- **Contributing**: Pull requests are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md) and run `check_env.py`, `pytest`, and `eval.run_eval` before opening a PR.
- **Issues**: Report bugs or propose features via [GitHub Issues](https://github.com/ssauuuuuu/agent-core/issues).
- **Security**: Please report vulnerabilities privately following [SECURITY.md](./SECURITY.md).
- **License**: Licensed under the [Apache License 2.0](./LICENSE).
