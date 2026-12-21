# agent-core

> **Lightweight, zero-heavy-framework Python AI Agent runtime core** — featuring durable run lifecycles, streaming ReAct, controlled tool execution (RBAC / egress redaction / retry & budget / idempotent receipts), workflow orchestration, evaluation & auditability, and unified Python SDK / FastAPI SSE / CLI / Web entrypoints.

[中文](./README.md) | [English](./README_EN.md) | [License: Apache-2.0](./LICENSE) | [Contributing](./CONTRIBUTING.md) | [Security](./SECURITY.md)

---

**agent-core** is a lightweight Python AI Agent runtime kernel with minimal dependencies and clean `Protocol`-based extension points. It implements the hard engineering primitives behind reliable agents — streaming chunk aggregation, turn-aligned memory trimming, authorization and egress redaction, idempotent write receipts, durable suspend/resume checkpoints, deterministic workflow orchestration, grounded success verification, and sanitized replay/audit trails — so you can cleanly plug in **MCP tools, Hybrid RAG, multimodal pipelines, distributed stores, and domain workflows**.

---

## Current Scope & Explicit Boundaries

| Area | Included Out of the Box | Planned Extensions |
| :--- | :--- | :--- |
| **Runtime Core** | Async streaming ReAct + composable `Workflow`, durable `run_id` lifecycle, cross-restart suspend/resume (`APPROVAL` / `USER_INPUT` / `EXTERNAL_SIGNAL`), cancellation & deadlines | Single-node storage (atomic local JSON) and in-process locks; PostgreSQL / Redis / distributed leases for multi-worker clusters |
| **Tools & Safety** | Decorator-based `@registry.tool`, Pydantic input/output contracts, 3-state results (`SUCCEEDED`/`FAILED`/`UNKNOWN`), dual-gate RBAC, unified egress redaction/blocking, read-only retries, budgets, write-ahead `ActionReceipt` reconciliation | Sample built-in tools (time, AST safe calculator, sandboxed file write, long-term memory); external **MCP Server** adapter & container sandboxing next |
| **Memory & Knowledge** | L1 token-budget turn window + pairing sanitizer, L2 async rolling summary (optimistic concurrency), L3 per-user BM25 facts, `KnowledgeStore` governance (scope / expiry / revocation / budget / citations) | Vector / Hybrid RAG + Rerank and PDF/image multimodal ingestion via optional extras |
| **Quality & Observability** | `contextvars` `Trace → Span` tree + ASCII waterfall viewer, structured logs, false-success claim detection, strict `ReplyEvaluationRecord`, rule-first + pluggable model judge + human calibration, sanitized replay & correction impact tracing | Offline deterministic replay + `--live` runner included; OpenTelemetry / Prometheus exporters planned |
| **Entrypoints** | Unified Python SDK (`AgentClient` / `RunHandle`), FastAPI `/v2/runs/*` (sync / async `202` / SSE + `/v1/*` compat), streaming CLI, single-page Web workbench | Configurable API keys + pluggable `identity_resolver`; enterprise SSO/JWT & tenant quotas belong at the gateway layer |

---

## Architecture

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

---

## Quick Start (3 Minutes)

### 1. Install (Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Optional: `pip install -e ".[tokens]"` to enable `tiktoken` (falls back to a heuristic estimator when absent).

### 2. Run Offline Checks (No API Key Required)

```bash
python check_env.py
python -m pytest -q
python -m eval.run_eval
```

Offline verification covers **130 automated tests** and **12 golden replay evaluation cases**.

### 3. Start CLI or Web Workbench

Copy [`.env.example`](./.env.example) to `.env` and configure any OpenAI-compatible API endpoint and key:

```bash
# Streaming CLI (/runs /run /approve /input /signal /cancel /trace)
python main.py

# FastAPI SSE gateway & Web workbench (http://127.0.0.1:8000)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Inspect the latest trace waterfall in the terminal:

```bash
python -m agent.observability.view
```

---

## Minimal Python SDK Example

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

---

## HTTP / SSE Endpoints

- **V2 unified run API**: `POST /v2/runs` (sync / `background=true` `202` / `stream=true` SSE), `GET /v2/runs/{run_id}`, `GET /v2/runs/{run_id}/result`, `GET /v2/sessions/{session_id}/runs`, `POST /v2/runs/{run_id}/resume`, `/input`, `/signal`, `/cancel`
- **V1 compatible routes**: `POST /v1/chat/stream`, `POST /v1/chat`, `POST /v1/chat/approve`, `GET/DELETE /v1/sessions/{session_id}`, `GET /v1/sessions`
- **UI & Health**: `GET /` (Web workbench), `GET /healthz` (version & contract metadata)

---

## License

Licensed under the [Apache License 2.0](./LICENSE).
