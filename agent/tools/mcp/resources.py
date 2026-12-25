"""MCP 资源接入与受控连接凭证装配：将远端 resources 映射为带 uri/version 溯源的只读 KnowledgeItem。"""
from __future__ import annotations

import copy
import hashlib
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from agent.data_policy import (
    AllowAllDataPolicy,
    DataEgressPolicy,
    DataPurpose,
    EgressContext,
)
from agent.memory.knowledge import (
    AccessScope,
    KnowledgeItem,
    KnowledgeSource,
    KnowledgeStore,
)
from agent.observability.tracer import span
from agent.tools.base import ToolContext
from agent.tools.mcp.client import (
    MCPClient,
    MCPError,
    MCPResourceDefinition,
    MCPServerConfig,
)
from agent.tools.sandbox import (
    CredentialProvider,
    SecretScrubber,
)

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^A-Za-z0-9_\-]")


class MCPResourceError(MCPError):
    """MCP 资源读取、过滤或入库转换失败时抛出。"""

    default_code = "mcp_resource_error"
    default_retryable = False


def format_mcp_resource_source_id(
    namespace: str,
    uri: str,
) -> str:
    """按 (namespace, uri) 生成稳定可溯源的 KnowledgeSource.source_id。"""
    ns = (namespace or "").strip()
    cleaned_uri = (uri or "").strip()
    if not ns or not cleaned_uri:
        raise ValueError("namespace 与 uri 均不能为空")
    digest = hashlib.sha256(
        f"{ns}\x00{cleaned_uri}".encode("utf-8")
    ).hexdigest()[:12]
    safe_ns = _SLUG_RE.sub("_", ns)
    return f"mcp:{safe_ns}:{digest}"


def compute_resource_version(
    content: str,
    *,
    explicit_version: str | None = None,
) -> str:
    """优先使用远端声明的 version/etag，否则按文本内容计算确定性内容版本指纹。"""
    if explicit_version is not None and str(explicit_version).strip():
        return str(explicit_version).strip()
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    return f"v_{digest}"


def apply_credentials_to_server_config(
    config: MCPServerConfig,
    provider: CredentialProvider,
    *,
    header_bindings: dict[str, tuple[str, str]] | dict[str, str] | None = None,
    env_bindings: dict[str, str] | None = None,
    ctx: ToolContext | None = None,
    scrubber: SecretScrubber | None = None,
) -> MCPServerConfig:
    """从受控 CredentialProvider 动态注入 MCPServerConfig 的 headers / env（不落明文配置与日志）。

    header_bindings 支持两种写法：
    - `{"Authorization": ("wms_token", "Bearer {secret}")}`：带模板格式化注入；
    - `{"X-API-Key": "wms_api_key"}`：直接以凭证原文作为 Header 值。
    """
    new_headers = dict(config.headers)
    new_env = dict(config.env)

    if header_bindings:
        for header_name, binding in header_bindings.items():
            if isinstance(binding, tuple):
                cred_name, template = binding
            else:
                cred_name, template = str(binding), "{secret}"
            secret = provider.resolve(
                cred_name,
                server_name=config.name,
                tool_name=f"mcp.connect:{config.name}",
                ctx=ctx,
            )
            if scrubber is not None:
                scrubber.register(secret)
            new_headers[str(header_name)] = template.format(
                secret=secret.reveal()
            )

    if env_bindings:
        for env_name, cred_name in env_bindings.items():
            secret = provider.resolve(
                cred_name,
                server_name=config.name,
                tool_name=f"mcp.connect:{config.name}",
                ctx=ctx,
            )
            if scrubber is not None:
                scrubber.register(secret)
            new_env[str(env_name)] = secret.reveal()

    return replace(
        config,
        headers=new_headers,
        env=new_env,
    )


@dataclass(frozen=True)
class MCPResourceSyncResult:
    """一次 MCP 资源同步入库的结构化回执。"""

    server_name: str
    namespace: str
    synced_uris: tuple[str, ...]
    added_item_ids: tuple[str, ...]
    superseded_sources: tuple[str, ...]
    revoked_sources: tuple[str, ...]
    skipped_uris: tuple[str, ...]
    versions_by_uri: dict[str, str] = field(default_factory=dict)
    synced_at: float = field(default_factory=time.time)

    def to_record(self) -> dict[str, Any]:
        return {
            "server_name": self.server_name,
            "namespace": self.namespace,
            "synced_uris": list(self.synced_uris),
            "added_item_ids": list(self.added_item_ids),
            "superseded_sources": list(self.superseded_sources),
            "revoked_sources": list(self.revoked_sources),
            "skipped_uris": list(self.skipped_uris),
            "versions_by_uri": dict(self.versions_by_uri),
            "synced_at": self.synced_at,
        }


class MCPResourceBridge:
    """将远端 MCP resources 映射为带 uri/version 溯源、访问范围隔离与入上下文脱敏的只读 KnowledgeItem。"""

    def __init__(
        self,
        client: MCPClient,
        *,
        namespace: str | None = None,
        default_scope: AccessScope | None = None,
        allowed_uri_prefixes: Iterable[str] | None = None,
        max_chars_per_resource: int = 20_000,
        data_policy: DataEgressPolicy | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        if (
            isinstance(max_chars_per_resource, bool)
            or not isinstance(max_chars_per_resource, int)
            or max_chars_per_resource <= 0
        ):
            raise ValueError("max_chars_per_resource 必须是正整数")
        self.client = client
        self.namespace = (namespace or client.config.name).strip()
        self.default_scope = default_scope or AccessScope()
        self.allowed_uri_prefixes: tuple[str, ...] = tuple(
            str(p).strip()
            for p in (allowed_uri_prefixes or ())
            if str(p).strip()
        )
        self.max_chars_per_resource = max_chars_per_resource
        self.data_policy: DataEgressPolicy = data_policy or AllowAllDataPolicy()
        self.scrubber = scrubber or SecretScrubber()
        # 记录已同步资源：uri -> (source_id, version)
        self._synced_versions: dict[str, tuple[str, str]] = {}

    @property
    def server_name(self) -> str:
        return self.client.config.name

    def _is_uri_allowed(self, uri: str) -> bool:
        if not self.allowed_uri_prefixes:
            return True
        return any(uri.startswith(prefix) for prefix in self.allowed_uri_prefixes)

    def _sanitize_text(
        self,
        text: str,
        *,
        uri: str,
        scope: AccessScope,
    ) -> tuple[str | None, list[str]]:
        scrubbed = self.scrubber.scrub_text(text)
        decision = self.data_policy.inspect(
            {"text": scrubbed},
            EgressContext(
                recipient=f"mcp_resource:{self.namespace}",
                purpose=DataPurpose.GENERATION,
                tenant_id=scope.tenant_id or "default",
                user_id=scope.user_id or "default",
            ),
        )
        if not decision.allowed:
            return None, list(decision.redacted_fields)
        cleaned = str((decision.payload or {}).get("text", "")).strip()
        if len(cleaned) > self.max_chars_per_resource:
            cleaned = cleaned[: self.max_chars_per_resource].rstrip()
        return cleaned or None, list(decision.redacted_fields)

    def _build_item(
        self,
        resource_def: MCPResourceDefinition,
        contents: list[dict[str, Any]],
        *,
        scope: AccessScope,
        expires_at: float | None,
    ) -> KnowledgeItem | None:
        text_parts: list[str] = []
        explicit_version: str | None = None
        mime_type = resource_def.mime_type

        for block in contents:
            if not isinstance(block, dict):
                continue
            if explicit_version is None:
                for key in ("version", "etag", "revision"):
                    if block.get(key) is not None and str(block.get(key)).strip():
                        explicit_version = str(block[key]).strip()
                        break
            if block.get("mimeType"):
                mime_type = str(block["mimeType"])
            raw_text = block.get("text")
            if isinstance(raw_text, str) and raw_text.strip():
                text_parts.append(raw_text.strip())

        if not text_parts:
            return None

        joined = "\n\n".join(text_parts)
        sanitized, redacted_fields = self._sanitize_text(
            joined,
            uri=resource_def.uri,
            scope=scope,
        )
        if sanitized is None:
            return None

        source_id = format_mcp_resource_source_id(
            self.namespace,
            resource_def.uri,
        )
        version = compute_resource_version(
            sanitized,
            explicit_version=explicit_version,
        )
        item_digest = hashlib.sha256(
            f"{source_id}\x00{version}".encode("utf-8")
        ).hexdigest()[:12]

        source = KnowledgeSource(
            source_id=source_id,
            kind="mcp_resource",
            title=resource_def.name or resource_def.uri,
            uri=resource_def.uri,
            version=version,
        )
        return KnowledgeItem(
            item_id=f"mcp_res_{item_digest}",
            content=sanitized,
            source=source,
            scope=scope,
            expires_at=expires_at,
            metadata={
                "source": "mcp_resource",
                "read_only": True,
                "mcp_server": self.server_name,
                "mcp_namespace": self.namespace,
                "mime_type": mime_type,
                "description": resource_def.description,
                "redacted_fields": redacted_fields,
            },
        )

    async def fetch_items(
        self,
        *,
        uris: Iterable[str] | None = None,
        scope: AccessScope | None = None,
        ttl_seconds: float | None = None,
    ) -> list[KnowledgeItem]:
        """从远端读取只读 MCP 资源并转为带 uri/version 的 KnowledgeItem 列表。"""
        effective_scope = scope or self.default_scope
        expires_at = (
            time.time() + float(ttl_seconds)
            if ttl_seconds is not None
            else None
        )
        if ttl_seconds is not None and float(ttl_seconds) <= 0:
            raise ValueError("ttl_seconds 必须是正数或 None")

        wanted = {str(u).strip() for u in uris} if uris is not None else None
        resources = await self.client.list_resources()
        items: list[KnowledgeItem] = []

        with span(
            "mcp",
            f"fetch_resources:{self.server_name}",
            server=self.server_name,
            namespace=self.namespace,
        ) as sp:
            for res_def in resources:
                if wanted is not None and res_def.uri not in wanted:
                    continue
                if not self._is_uri_allowed(res_def.uri):
                    continue
                contents = await self.client.read_resource(res_def.uri)
                item = self._build_item(
                    res_def,
                    contents,
                    scope=effective_scope,
                    expires_at=expires_at,
                )
                if item is not None:
                    items.append(item)
            sp.update(fetched_count=len(items))
        return items

    async def sync_to_store(
        self,
        store: KnowledgeStore,
        *,
        uris: Iterable[str] | None = None,
        scope: AccessScope | None = None,
        ttl_seconds: float | None = None,
        revoke_removed: bool = True,
    ) -> MCPResourceSyncResult:
        """同步远端只读 MCP 资源进 KnowledgeStore：新版自动撤回旧版，下线资源可自动撤回。"""
        effective_scope = scope or self.default_scope
        expires_at = (
            time.time() + float(ttl_seconds)
            if ttl_seconds is not None
            else None
        )
        if ttl_seconds is not None and float(ttl_seconds) <= 0:
            raise ValueError("ttl_seconds 必须是正数或 None")

        wanted = {str(u).strip() for u in uris} if uris is not None else None
        resources = await self.client.list_resources()

        synced_uris: list[str] = []
        added_item_ids: list[str] = []
        superseded_sources: list[str] = []
        revoked_sources: list[str] = []
        skipped_uris: list[str] = []
        versions_by_uri: dict[str, str] = {}
        current_uris: set[str] = set()

        with span(
            "mcp",
            f"sync_resources:{self.server_name}",
            server=self.server_name,
            namespace=self.namespace,
        ) as sp:
            for res_def in resources:
                if wanted is not None and res_def.uri not in wanted:
                    continue
                if not self._is_uri_allowed(res_def.uri):
                    skipped_uris.append(res_def.uri)
                    continue
                contents = await self.client.read_resource(res_def.uri)
                item = self._build_item(
                    res_def,
                    contents,
                    scope=effective_scope,
                    expires_at=expires_at,
                )
                if item is None:
                    skipped_uris.append(res_def.uri)
                    continue

                current_uris.add(res_def.uri)
                source_id = item.source.source_id
                version = item.source.version
                prev = self._synced_versions.get(res_def.uri)
                if prev is not None and prev[1] != version:
                    store.revoke_source(
                        source_id,
                        reason=f"superseded_by:{version}",
                    )
                    superseded_sources.append(source_id)

                store.add(item)
                self._synced_versions[res_def.uri] = (source_id, version)
                synced_uris.append(res_def.uri)
                added_item_ids.append(item.item_id)
                versions_by_uri[res_def.uri] = version

            if revoke_removed and wanted is None:
                removed_uris = sorted(set(self._synced_versions) - current_uris)
                for gone_uri in removed_uris:
                    gone_source_id, _ = self._synced_versions.pop(gone_uri)
                    store.revoke_source(
                        gone_source_id,
                        reason="mcp_resource_removed",
                    )
                    revoked_sources.append(gone_source_id)

            sp.update(
                synced_count=len(synced_uris),
                superseded_count=len(superseded_sources),
                revoked_count=len(revoked_sources),
                skipped_count=len(skipped_uris),
            )

        return MCPResourceSyncResult(
            server_name=self.server_name,
            namespace=self.namespace,
            synced_uris=tuple(synced_uris),
            added_item_ids=tuple(added_item_ids),
            superseded_sources=tuple(superseded_sources),
            revoked_sources=tuple(revoked_sources),
            skipped_uris=tuple(skipped_uris),
            versions_by_uri=versions_by_uri,
        )
