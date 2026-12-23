# agent-core

> Lightweight, zero-heavy-framework Python AI Agent runtime core with durable runs, controlled tool execution, human approval, workflows, evaluation, and auditability.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](./pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.0-informational)](./pyproject.toml)
[![CI](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml/badge.svg)](https://github.com/ssauuuuuu/agent-core/actions/workflows/ci.yml)

[中文](./README.md) | [English](./README_EN.md) | [License](./LICENSE) | [Contributing](./CONTRIBUTING.md) | [Security](./SECURITY.md)

<!-- TODO: Record a 30-second GIF of the Web Workbench streaming + approval flow, save it to docs/assets/demo.gif, and uncomment below
![agent-core Web Workbench Demo](./docs/assets/demo.gif)
-->

---

## Why `agent-core`?

Most agent prototypes hit the same runtime failure modes once they touch real state:

- **Broken streams and duplicate side effects**: A tool timeout, transient drop, or process restart can easily lose run progress or fire the same write twice on retry/resume. `agent-core` tracks every task under a durable `run_id` state machine and guards side-effecting tools with write-ahead `ActionReceipt` claims plus pluggable `reconciler` checks.
- **Unbounded tool access, data leakage, and false-success claims**: Production workloads cannot hand raw tools and sensitive fields straight to an LLM. The kernel enforces dual-gate `ToolPolicy` authorization (visibility + execution), unified 4-path `DataEgressPolicy` redaction/blocking, mandatory `APPROVAL` suspension for high-risk writes, and `TaskSuccessCriteria` checks that flag replies claiming success when underlying tool results or receipts failed.
- **Avoiding opaque framework lock-in**: Many teams want a readable, testable runtime foundation rather than deep framework abstractions. `agent-core` wires LLM providers, memory, stores, policies, evaluators, and hooks through explicit `Protocol` interfaces, with deterministic offline verification for the entire runtime.

> **Minimal runtime dependencies (zero LangChain / LlamaIndex)**: Per [`pyproject.toml`](./pyproject.toml), the core runtime installs only **5 packages** — `openai>=1.40`, `pydantic>=2.7`, `fastapi>=0.110`, `uvicorn>=0.29`, and `python-dotenv>=1.0` (`tiktoken` is optional under `[tokens]`).

| Project | Design Focus & Trade-offs | Best Fit |
| :--- | :--- | :--- |
| **`agent-core`** | Zero-heavy-framework single-node Python runtime kernel centered on durable `run_id` checkpoints, RBAC/egress controls, `ActionReceipt` idempotency, offline evals, and audit trails | Teams that want full control over execution semantics, strict side-effect safety, and a clean base for custom MCP/RAG/domain integrations |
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

Optional: `pip install -e ".[tokens]"` enables exact token counting with `tiktoken` (falls back to a heuristic character estimator when absent).

### 2. Offline Verification (No API Key Required)

```bash
python check_env.py
python -m pytest -q
python -m eval.run_eval
```

Offline checks run **130 automated tests** and **12 golden replay evaluation cases** (gating trajectory recall, hallucinated tool rate, faithfulness, and fault-recovery resilience). The acceptance suite explicitly verifies 6 end-to-end operational patterns plus cross-entrypoint coordination:

1. **Direct Q&A + per-reply evaluation**: Each request receives an isolated `run_id`, emits a typed `TaskResult`, and persists a linked per-reply evaluation record.
2. **Read-only tools + self-healing retry + tracing**: Invalid tool arguments feed structured errors back to the model, outputs validate against Pydantic schemas, transient `503`/timeout errors retry only for `READ_ONLY` tools, and full `Trace → Span` trees are recorded.
3. **Mid-run user input + restart-safe resume**: Runs suspend with `USER_INPUT`, reject incomplete payloads after restart, and resume the same `run_id` while reusing already completed steps.
4. **High-risk write approval + consistent RBAC + idempotent receipts**: High-risk writes pause for `APPROVAL`, re-verify caller permissions on resume (denying revoked callers), record approve/reject decisions in audit bundles, and deduplicate replays via `ActionReceipt` so only one visible write occurs.
5. **External async signals + deadlines + cancellation**: Runs wait on external callbacks keyed by `signal_key` (rejecting mismatched keys with `409`), honor `deadline_at` cutoffs, and support cancellation in both waiting and active background states.
6. **Multi-agent specs + swappable components**: Multiple `AgentSpec` definitions share one runtime kernel and `Hook` pipeline while independently swapping LLMs, tool registries, stores, and evaluators via `Protocol` contracts — alongside **HTTP submit → CLI `/approve` → HTTP result/score fetch** cross-entrypoint execution.

### 3. Run the CLI or Web Workbench

Copy [`.env.example`](./.env.example) to `.env` and set any OpenAI-compatible API key, base URL, and model name:

```bash
# Streaming CLI (/runs /run /approve /input /signal /cancel /trace)
python main.py

# FastAPI HTTP/SSE gateway & single-page Web workbench (http://127.0.0.1:8000)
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

| Area | Included Out of the Box | Explicit Boundaries (Planned Extensions) |
| :--- | :--- | :--- |
| **Runtime Core** | Async streaming ReAct + composable `Workflow`, durable `run_id` lifecycle, cross-restart suspend/resume (`APPROVAL` / `USER_INPUT` / `EXTERNAL_SIGNAL`), cancellation & deadlines | **Single-node kernel** (atomic local JSON stores + in-process locks); multi-worker clusters require PostgreSQL / Redis and distributed lease locks |
| **Tools & Safety** | Declarative `@registry.tool`, strict Pydantic input/output validation, 3-state results (`SUCCEEDED`/`FAILED`/`UNKNOWN`), dual-gate RBAC, unified 4-path egress redaction/blocking, read-only retries, budgets & loop guards, write-ahead `ActionReceipt` reconciliation | Built-in sample tools (time, AST safe calculator, sandboxed file write, long-term memory); external **MCP Server** adapter & container sandboxing next |
| **Memory & Knowledge** | L1 token-budget turn window + pairing sanitizer, L2 optimistic-lock async rolling summary, L3 per-user BM25 facts, `KnowledgeStore` governance (scope / expiry / revocation / budget / citations) | Local BM25 + in-memory knowledge contract today; **vector / Hybrid RAG / Rerank** and **PDF/image multimodal parsing** via optional extras |
| **Quality & Observability** | `contextvars` `Trace → Span` tree + ASCII waterfall viewer, structured logs, false-success claim detection, strict `ReplyEvaluationRecord`, rule-first + pluggable model judge + human calibration, sanitized replay & correction impact tracing | Offline deterministic replay + `--live` runner included; OpenTelemetry / Prometheus exporters planned |
| **Entrypoints** | Unified Python SDK (`AgentClient` / `RunHandle`), FastAPI `/v2/runs/*` (sync / async `202` / SSE, `/v1/*` compat), streaming CLI, single-page Web workbench | Configurable API keys + injectable `identity_resolver`; enterprise SSO/JWT, tenant rate limits, and cost quotas belong at the gateway layer |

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

### Eight Core Modules

| Module | Capabilities | Key Files |
| :--- | :--- | :--- |
| **1. Async Streaming LLM** | `AsyncOpenAI` token streaming, reasoning passthrough, indexed `tool_calls` chunk assembly, pre-emission exponential backoff + fallback model failover, pre-call capability checks | [`agent/llm/provider.py`](./agent/llm/provider.py) · [`agent/llm/capabilities.py`](./agent/llm/capabilities.py) |
| **2. Tiered Memory & Knowledge** | L1 token-budget turn trimming + `sanitize()` tool-call pairing repair, L2 async rolling summary (optimistic concurrency), L3 user-scoped BM25 memory, governed `KnowledgeStore` with scope/expiry/revocation/budget/citations | [`agent/memory/`](./agent/memory/) |
| **3. Controlled Tool Gateway** | `@registry.tool` schema generation, Pydantic input/output contracts, AST safe calculator, concurrency & read/write timeout split, dual-gate RBAC, 4-path egress redaction/blocking, write-ahead `ActionReceipt` + reconciliation | [`agent/tools/`](./agent/tools/) · [`agent/data_policy.py`](./agent/data_policy.py) · [`agent/execution_policy.py`](./agent/execution_policy.py) |
| **4. Durable Runs & Resume** | Per-task atomic `run_id` persistence, guarded state transitions, unified `APPROVAL` / `USER_INPUT` / `EXTERNAL_SIGNAL` suspension across restarts, cancellation, deadlines, and concurrency locks | [`agent/run_state.py`](./agent/run_state.py) · [`agent/run_store.py`](./agent/run_store.py) · [`agent/run_lifecycle.py`](./agent/run_lifecycle.py) · [`agent/run_wait.py`](./agent/run_wait.py) · [`agent/run_control.py`](./agent/run_control.py) |
| **5. Specs, Hooks & Workflows** | `AgentSpec` with `config_hash` fingerprinting, `AgentCatalog` conflict guards, 7-stage `HookManager` (`fail_open`/`fail_closed` + policy blocks), composable `Workflow` (`FunctionStep`/`ToolStep`/`BranchStep`/`ParallelStep`/`SubWorkflowStep`/`ReActStep`) | [`agent/agent_spec.py`](./agent/agent_spec.py) · [`agent/hooks.py`](./agent/hooks.py) · [`agent/workflow.py`](./agent/workflow.py) |
| **6. Quality, Eval & Audit** | Grounded success criteria & false-success detection, strict `ReplyEvaluationRecord`, rule-first + pluggable model judge + human calibration, cross-store redacted `AuditBundle`, sanitized replay & downstream correction tracing | [`agent/success_criteria.py`](./agent/success_criteria.py) · [`agent/evaluation_record.py`](./agent/evaluation_record.py) · [`agent/evaluators.py`](./agent/evaluators.py) · [`agent/audit.py`](./agent/audit.py) · [`agent/replay.py`](./agent/replay.py) |
| **7. Observability** | `contextvars`-propagated `Trace → Span` trees, TTFT & token usage tracking, daily redacted JSONL export, structured logs with `trace_id`/`session_id`, terminal ASCII waterfall viewer | [`agent/observability/`](./agent/observability/) |
| **8. Unified Entrypoints** | Python SDK, FastAPI `/v2/runs/*` & `/v1/*` routes, async streaming CLI (`/runs` `/approve` `/input` `/signal` `/cancel` `/trace`), single-page Web workbench | [`agent/client.py`](./agent/client.py) · [`app/main.py`](./app/main.py) · [`app/static/index.html`](./app/static/index.html) · [`main.py`](./main.py) |

---

## HTTP / SSE Endpoints

The FastAPI server exposes the unified **`/v2/runs/*`** API alongside backward-compatible **`/v1/*`** routes:

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Single-page Web workbench (streaming chat, run inspector, wait controls, evaluation scores) |
| `GET /healthz` | Health check and version contract metadata |
| `POST /v2/runs` | Submit a task (sync `200`, `background=true` `202`, or `stream=true` SSE) |
| `GET /v2/runs/{run_id}` | Inspect run phase, wait record, checkpoints, and evaluations |
| `GET /v2/runs/{run_id}/result` | Read terminal `TaskResult` (`409 run_not_ready` if still active or waiting) |
| `GET /v2/sessions/{session_id}/runs` | List all runs under a session |
| `POST /v2/runs/{run_id}/resume` | Resume `APPROVAL` wait (re-validating caller identity and permissions) |
| `POST /v2/runs/{run_id}/input` | Resume `USER_INPUT` wait |
| `POST /v2/runs/{run_id}/signal` | Resume `EXTERNAL_SIGNAL` wait |
| `POST /v2/runs/{run_id}/cancel` | Cancel a waiting or running execution |
| `POST /v1/chat/stream` · `POST /v1/chat` · `POST /v1/chat/approve` · `GET/DELETE /v1/sessions/{session_id}` · `GET /v1/sessions` | V1 compatible routes |

---

## Versioning & Compatibility

| Dimension | Current Value | Policy |
| :--- | :--- | :--- |
| Package version | `0.2.0` | Unified `agent` entrypoint with PEP 562 lazy exports |
| SDK & contract version | `SDK_VERSION=2.0.0` / `SDK_CONTRACT_VERSION=1` | Exposed via `/healthz` and SSE response headers |
| Event stream protocol | `EVENT_PROTOCOL_VERSION=1` | Additive-only event schema changes |
| Persisted records | `SESSION_STATE_VERSION=2` / `RUN_RECORD_VERSION=1` / `EVALUATION_RECORD_VERSION=1` / `AUDIT_BUNDLE_VERSION=1` | Reads legacy valid versions; explicitly rejects unknown future schema versions |

> **Why is the package `0.2.0` while `SDK_VERSION` is `2.0.0`?** Package version `0.2.0` reflects the library's pre-1.0 single-node release maturity; `SDK_VERSION=2.0.0` and `/v2/runs/*` denote the **API contract generation** — moving from the original session-centric `/v1/chat*` routes to the run-centric `TaskRequest → RunHandle → TaskResult` contract while maintaining `/v1/*` compatibility.

---

## Roadmap

Standard `Protocol` slots, `HookStage` points, and `WorkflowStep` primitives are already in place for:

- **Tool Ecosystem**: MCP (Model Context Protocol) client adapter, namespaced tool registration, SSRF guards, and container sandboxing
- **Retrieval & Multimodality**: Clause-level chunking pipelines, Embedding + BM25 Hybrid RAG, Rerank, `ArtifactStore`, and image/PDF multimodal inputs
- **Advanced Orchestration & Triggers**: Dynamic `Plan` / `Todo` replanning, progressive skill loading, remote A2A multi-agent collaboration, and Cron/Webhook triggers
- **Cluster Production Deployment**: PostgreSQL / Redis shared stores, distributed TTL lease locks, async queues & multi-worker execution, tenant rate/cost quotas, OpenTelemetry / Prometheus exporters, and canary / kill-switch controls

---

## Project Structure

```text
agent-core/
├── agent/
│   ├── client.py              # Unified Python SDK (AgentClient / RunHandle / RunStatusView)
│   ├── factory.py             # Assembly factory (build_agent / build_agent_from_spec)
│   ├── engine/                # Async streaming ReAct engine, events, and loop guardrails
│   ├── llm/                   # OpenAI-compatible streaming provider, fallback, capabilities
│   ├── memory/                # L1 window, L2 async summary, L3 BM25, and KnowledgeStore
│   ├── tools/                 # @registry.tool, RBAC policy, executor, ActionReceipt store
│   ├── observability/         # contextvars Trace/Span tree, logging, ASCII waterfall viewer
│   └── run_*.py · workflow.py · hooks.py · audit.py · evaluators.py
├── app/                       # FastAPI HTTP/SSE gateway (/v2/runs/* + /v1/*) & Web UI
├── eval/                      # Offline replay + --live regression evaluation pipeline
├── examples/                  # Runnable SDK demos (approval suspend & receipt idempotency)
├── tests/                     # 130 offline automated tests & acceptance suite
├── main.py                    # Async streaming interactive CLI entrypoint
└── check_env.py               # Environment, dependency, and contract version verifier
```

---

## Contributing, Security & License

- **Contributing**: Pull requests are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md) and run `check_env.py`, `pytest`, and `eval.run_eval` before opening a PR.
- **Issues**: Report bugs or propose features via [GitHub Issues](https://github.com/ssauuuuuu/agent-core/issues).
- **Security**: Please report vulnerabilities privately following [SECURITY.md](./SECURITY.md).
- **License**: Licensed under the [Apache License 2.0](./LICENSE).
