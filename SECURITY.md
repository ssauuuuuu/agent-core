# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **agent-core**, please report it privately rather than opening a public issue (e.g., via GitHub Security Advisories on the repository).

Please include:
- A clear description of the issue and impact
- Minimal steps to reproduce (ideally offline)
- Affected version / commit

## Scope & Single-Node Boundaries

Before exposing **agent-core** to untrusted traffic, note the following architectural boundaries:

- **Secrets management**: Never commit `.env`, API keys, or runtime `data/` files. Production deployments should use a secret manager or KMS.
- **Authentication & multi-tenancy**: The built-in FastAPI gateway supports configurable API keys and an injectable `identity_resolver`. Production deployments should add SSO/JWT, TLS, tenant rate limiting, and token/cost quotas at the gateway layer.
- **Untrusted inputs & prompt injection**: Treat user input, retrieved documents, and third-party tool outputs as untrusted. Configure `ToolPolicy`, `DataEgressPolicy`, and human approval (`RiskLevel.HIGH_RISK`) conservatively.
- **Tool sandboxing**: The included `write_workspace_file` tool restricts writes to a configured workspace directory. Arbitrary code execution, shell commands, or external network tools should run inside isolated containers/sandboxes with SSRF protections.
- **Persistence & locking**: Default JSON stores and in-process locks are intended for single-node deployments; multi-worker production clusters require shared transactional storage and distributed locks.
