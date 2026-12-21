# Contributing to agent-core

Thank you for your interest in contributing to **agent-core**!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Verification Checklist

Before opening a Pull Request, please verify all three offline checks pass:

```bash
python check_env.py
python -m pytest -q
python -m eval.run_eval
```

## Design Principles

1. **Zero heavy mandatory dependencies** — optional integrations (MCP, vector stores, multimodal parsers, PostgreSQL/Redis, OpenTelemetry) belong in `[project.optional-dependencies]`.
2. **Protocol-first extensibility** — extend via `Protocol` interfaces (`LLMClient`, `ToolPolicy`, `DataEgressPolicy`, `RunStore`, `SessionStore`, `ActionReceiptStore`, `KnowledgeStore`, `ReplyEvaluator`, `TraceExporter`), `HookStage`, or `WorkflowStep`.
3. **Offline verifiability** — new behaviors should be testable deterministically without network access or live LLM API keys.
4. **Explicit failure semantics** — never silently drop data, downgrade side-effect safety, or fabricate success states when action receipts fail or remain `UNKNOWN`.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](./LICENSE).
