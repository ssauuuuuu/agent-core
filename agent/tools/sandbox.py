"""工具安全沙箱：受控凭证注入与脱敏、出网 SSRF 拦截、目录白名单及子进程/容器隔离适配器。"""
from __future__ import annotations

import asyncio
import copy
import fnmatch
import ipaddress
import logging
import os
import re
import socket
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urljoin, urlsplit

from agent.observability.tracer import span
from agent.tools.base import ToolContext

logger = logging.getLogger(__name__)

SECRET_PLACEHOLDER = "[SECRET_REDACTED]"
_CREDENTIAL_NAME_RE = re.compile(r"^[A-Za-z0-9_\-.:]{1,128}$")
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_DEFAULT_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
    }
)
_DEFAULT_BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
)
_DEFAULT_BLOCKED_FILE_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa",
    "id_ed25519",
    ".git",
)
_DEFAULT_SAFE_ENV_KEYS = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "PYTHONIOENCODING",
)


# ================================================================== 统一沙箱与凭证异常


class SandboxViolationError(PermissionError):
    """工具或外部请求触发沙箱安全边界拦截时抛出。"""

    default_code = "sandbox_violation"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code or self.default_code
        self.details = copy.deepcopy(details or {})
        super().__init__(message)


class SSRFBlockedError(SandboxViolationError):
    """出网请求命中内网地址、元数据地址、非法协议或未授权域名时抛出。"""

    default_code = "ssrf_blocked"


class PathEscapeError(SandboxViolationError):
    """文件操作越出目录白名单、发生符号链接逃逸或访问禁止文件时抛出。"""

    default_code = "path_escape_blocked"


class SubprocessSandboxError(SandboxViolationError):
    """子进程或容器隔离策略拒绝执行（命令未授权、超限或配置非法）时抛出。"""

    default_code = "subprocess_sandbox_blocked"


class CredentialError(PermissionError):
    """受控凭证层基础异常（绝不在消息中携带明文凭证）。"""

    default_code = "credential_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        credential_name: str = "",
    ) -> None:
        self.code = code or self.default_code
        self.credential_name = credential_name
        super().__init__(message)


class CredentialNotFoundError(CredentialError):
    """请求注入的凭证名称未注册或对应环境变量缺失时抛出。"""

    default_code = "credential_not_found"


class CredentialAccessError(CredentialError):
    """当前服务、工具、租户或角色无权读取目标凭证时抛出。"""

    default_code = "credential_access_denied"


# ================================================================== 受控凭证注入与防泄漏脱敏器


class SecretValue:
    """防意外打印/序列化泄漏的密钥封装：str/repr 恒返回脱敏占位符，仅 reveal() 返回原文。"""

    __slots__ = ("_raw",)

    def __init__(self, raw: str) -> None:
        if not isinstance(raw, str) or not raw:
            raise ValueError("SecretValue 必须是非空字符串")
        self._raw = raw

    def reveal(self) -> str:
        """显式解封明文密钥（仅限底层传输/子进程注入点调用）。"""
        return self._raw

    def __str__(self) -> str:
        return SECRET_PLACEHOLDER

    def __repr__(self) -> str:
        return f"SecretValue({SECRET_PLACEHOLDER!r})"

    def __bool__(self) -> bool:
        return bool(self._raw)

    def __len__(self) -> int:
        return len(self._raw)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SecretValue):
            return self._raw == other._raw
        return False


class SecretScrubber:
    """线程安全的运行期敏感值清洗器：对文本、嵌套 JSON 与日志记录执行明文密钥擦除。"""

    def __init__(
        self,
        secrets: Iterable[str | SecretValue] = (),
        *,
        placeholder: str = SECRET_PLACEHOLDER,
        min_length: int = 4,
    ) -> None:
        self.placeholder = placeholder
        self.min_length = max(1, int(min_length))
        self._lock = threading.Lock()
        self._secrets: set[str] = set()
        for item in secrets:
            self.register(item)

    def register(self, secret: str | SecretValue | None) -> None:
        if secret is None:
            return
        raw = secret.reveal() if isinstance(secret, SecretValue) else str(secret)
        if len(raw) < self.min_length:
            return
        with self._lock:
            self._secrets.add(raw)

    def register_many(self, secrets: Iterable[str | SecretValue | None]) -> None:
        for item in secrets:
            self.register(item)

    def _snapshot_sorted(self) -> list[str]:
        with self._lock:
            # 按长度降序替换，防止短子串先破坏长密钥匹配
            return sorted(
                self._secrets,
                key=len,
                reverse=True,
            )

    def scrub_text(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return text
        secrets = self._snapshot_sorted()
        if not secrets:
            return text
        cleaned = text
        for raw in secrets:
            if raw in cleaned:
                cleaned = cleaned.replace(
                    raw,
                    self.placeholder,
                )
        return cleaned

    def scrub_obj(self, value: Any) -> Any:
        if isinstance(value, SecretValue):
            return self.placeholder
        if isinstance(value, str):
            return self.scrub_text(value)
        if isinstance(value, dict):
            return {
                self.scrub_text(str(k)) if isinstance(k, str) else k: self.scrub_obj(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.scrub_obj(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.scrub_obj(item) for item in value)
        return value


class SecretRedactingLogFilter(logging.Filter):
    """logging.Filter 适配器：拦截并脱敏日志消息与参数中的已注册凭证。"""

    def __init__(self, scrubber: SecretScrubber) -> None:
        super().__init__()
        self.scrubber = scrubber

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        cleaned = self.scrubber.scrub_text(rendered)
        if cleaned != rendered:
            record.msg = cleaned
            record.args = ()
        return True


def _clean_scope_set(items: Iterable[str] | None) -> frozenset[str]:
    if not items:
        return frozenset()
    if isinstance(items, (str, bytes)):
        raise ValueError("凭证授权范围必须是集合或列表，不能传单个字符串")
    return frozenset(
        str(x).strip()
        for x in items
        if str(x).strip()
    )


@dataclass(frozen=True)
class CredentialScope:
    """凭证最小权限访问边界（空集合表示不限制该维度；多维度同时满足才放行）。"""

    allowed_servers: frozenset[str] = field(default_factory=frozenset)
    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    allowed_tenants: frozenset[str] = field(default_factory=frozenset)
    required_roles: frozenset[str] = field(default_factory=frozenset)
    required_permissions: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "allowed_servers",
            _clean_scope_set(self.allowed_servers),
        )
        object.__setattr__(
            self,
            "allowed_tools",
            _clean_scope_set(self.allowed_tools),
        )
        object.__setattr__(
            self,
            "allowed_tenants",
            _clean_scope_set(self.allowed_tenants),
        )
        object.__setattr__(
            self,
            "required_roles",
            _clean_scope_set(self.required_roles),
        )
        object.__setattr__(
            self,
            "required_permissions",
            _clean_scope_set(self.required_permissions),
        )

    def check(
        self,
        *,
        credential_name: str,
        server_name: str = "",
        tool_name: str = "",
        ctx: ToolContext | None = None,
    ) -> None:
        if self.allowed_servers and server_name not in self.allowed_servers:
            raise CredentialAccessError(
                f"服务 '{server_name}' 无权读取凭证 '{credential_name}'",
                credential_name=credential_name,
            )
        if self.allowed_tools and tool_name not in self.allowed_tools:
            raise CredentialAccessError(
                f"工具 '{tool_name}' 无权读取凭证 '{credential_name}'",
                credential_name=credential_name,
            )
        tenant_id = ctx.tenant_id if ctx is not None else "default"
        if self.allowed_tenants and tenant_id not in self.allowed_tenants:
            raise CredentialAccessError(
                f"租户 '{tenant_id}' 无权读取凭证 '{credential_name}'",
                credential_name=credential_name,
            )
        roles = set(ctx.roles) if ctx is not None else set()
        if self.required_roles and not (self.required_roles & roles):
            raise CredentialAccessError(
                f"读取凭证 '{credential_name}' 缺少必要角色",
                credential_name=credential_name,
            )
        perms = set(ctx.permissions) if ctx is not None else set()
        if self.required_permissions and not self.required_permissions.issubset(perms):
            raise CredentialAccessError(
                f"读取凭证 '{credential_name}' 缺少必要权限",
                credential_name=credential_name,
            )


class CredentialProvider(Protocol):
    """受控凭证提供协议（可替换为 Vault / KMS / 环境变量存储）。"""

    def resolve(
        self,
        name: str,
        *,
        server_name: str = "",
        tool_name: str = "",
        ctx: ToolContext | None = None,
    ) -> SecretValue:
        """在权限校验通过后返回 SecretValue；绝不将凭证写入日志或 Prompt。"""


@dataclass(frozen=True)
class _StoredCredential:
    value: SecretValue
    scope: CredentialScope


class InMemoryCredentialProvider:
    """线程安全的内存受控凭证库（离线测试与单机运行使用，repr 不暴露任何密钥）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, _StoredCredential] = {}

    def put(
        self,
        name: str,
        secret: str | SecretValue,
        *,
        scope: CredentialScope | None = None,
    ) -> None:
        if not isinstance(name, str) or not _CREDENTIAL_NAME_RE.match(name.strip()):
            raise ValueError(f"非法凭证名称: {name!r}")
        cleaned = name.strip()
        wrapped = secret if isinstance(secret, SecretValue) else SecretValue(secret)
        with self._lock:
            self._entries[cleaned] = _StoredCredential(
                value=wrapped,
                scope=scope or CredentialScope(),
            )

    def remove(self, name: str) -> bool:
        with self._lock:
            return self._entries.pop(name, None) is not None

    def list_names(self) -> list[str]:
        with self._lock:
            return sorted(self._entries)

    def resolve(
        self,
        name: str,
        *,
        server_name: str = "",
        tool_name: str = "",
        ctx: ToolContext | None = None,
    ) -> SecretValue:
        with self._lock:
            entry = self._entries.get(name)
        if entry is None:
            raise CredentialNotFoundError(
                f"未找到受控凭证: '{name}'",
                credential_name=name,
            )
        entry.scope.check(
            credential_name=name,
            server_name=server_name,
            tool_name=tool_name,
            ctx=ctx,
        )
        return entry.value

    def __repr__(self) -> str:
        return f"InMemoryCredentialProvider(names={self.list_names()!r})"


class EnvCredentialProvider:
    """基于受控白名单映射的环境变量凭证提供器（拒绝任意读取无关宿主机环境变量）。"""

    def __init__(
        self,
        bindings: dict[str, str],
        *,
        scopes: dict[str, CredentialScope] | None = None,
        environ: dict[str, str] | None = None,
    ) -> None:
        self._bindings: dict[str, str] = {}
        for cred_name, env_var in bindings.items():
            if not isinstance(cred_name, str) or not _CREDENTIAL_NAME_RE.match(
                cred_name.strip()
            ):
                raise ValueError(f"非法凭证名称: {cred_name!r}")
            if not isinstance(env_var, str) or not env_var.strip():
                raise ValueError(f"凭证 '{cred_name}' 对应的环境变量名不能为空")
            self._bindings[cred_name.strip()] = env_var.strip()
        self._scopes: dict[str, CredentialScope] = dict(scopes or {})
        self._environ = environ

    def resolve(
        self,
        name: str,
        *,
        server_name: str = "",
        tool_name: str = "",
        ctx: ToolContext | None = None,
    ) -> SecretValue:
        env_var = self._bindings.get(name)
        if env_var is None:
            raise CredentialNotFoundError(
                f"凭证 '{name}' 未在环境变量映射白名单中声明",
                credential_name=name,
            )
        scope = self._scopes.get(name)
        if scope is not None:
            scope.check(
                credential_name=name,
                server_name=server_name,
                tool_name=tool_name,
                ctx=ctx,
            )
        source = os.environ if self._environ is None else self._environ
        raw = source.get(env_var)
        if not raw:
            raise CredentialNotFoundError(
                f"凭证 '{name}' 对应的环境变量 '{env_var}' 未设置或为空",
                credential_name=name,
            )
        return SecretValue(raw)

    def __repr__(self) -> str:
        return f"EnvCredentialProvider(names={sorted(self._bindings)!r})"


# ================================================================== 出网 SSRF 防护


DNSResolver = Callable[[str, int], list[str]]


def _default_dns_resolver(host: str, port: int) -> list[str]:
    infos = socket.getaddrinfo(
        host,
        port,
        type=socket.SOCK_STREAM,
    )
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            ip = str(sockaddr[0]).split("%", 1)[0]
            if ip not in ips:
                ips.append(ip)
    return ips


def is_private_or_reserved_ip(ip_text: str) -> bool:
    """判定 IP（含 IPv4 映射 IPv6、6to4、Teredo 与 CGNAT/云元数据段）是否属于禁止访问地址。"""
    cleaned = ip_text.strip().strip("[]").split("%", 1)[0]
    addr = ipaddress.ip_address(cleaned)

    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None and is_private_or_reserved_ip(
            str(addr.ipv4_mapped)
        ):
            return True
        if addr.sixtofour is not None and is_private_or_reserved_ip(
            str(addr.sixtofour)
        ):
            return True
        if addr.teredo is not None:
            server_ip, client_ip = addr.teredo
            if is_private_or_reserved_ip(str(server_ip)) or is_private_or_reserved_ip(
                str(client_ip)
            ):
                return True

    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NETWORK:
        return True

    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _try_parse_ip_literal(host: str) -> str | None:
    stripped = host.strip().strip("[]")
    try:
        return str(ipaddress.ip_address(stripped))
    except ValueError:
        pass
    # 拦截十进制/十六进制/缩写 IPv4 绕过（例如 2130706433 / 0x7f000001 / 127.1）
    if re.fullmatch(r"(?:0x[0-9a-fA-F]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-fA-F]+|0[0-7]+|\d+)){0,3}", stripped):
        try:
            packed = socket.inet_aton(stripped)
            return str(ipaddress.IPv4Address(packed))
        except OSError:
            return None
    return None


@dataclass(frozen=True)
class NetworkSandboxPolicy:
    """出网 SSRF 拦截策略（默认拒绝私网、回环、链路本地、云元数据、非 http(s) 与高危端口）。"""

    allowed_schemes: tuple[str, ...] = ("https", "http")
    allowed_ports: tuple[int, ...] = (80, 443)
    allowed_hosts: tuple[str, ...] = ()
    denied_hosts: tuple[str, ...] = ()
    block_private_ips: bool = True
    allow_userinfo: bool = False
    fail_closed_on_dns_error: bool = True

    def __post_init__(self) -> None:
        schemes = tuple(
            str(s).strip().lower()
            for s in self.allowed_schemes
            if str(s).strip()
        )
        if not schemes:
            raise ValueError("allowed_schemes 不能为空")
        ports = tuple(int(p) for p in self.allowed_ports)
        if any(p <= 0 or p > 65535 for p in ports):
            raise ValueError("allowed_ports 必须在 1~65535 之间")
        object.__setattr__(self, "allowed_schemes", schemes)
        object.__setattr__(self, "allowed_ports", ports)
        object.__setattr__(
            self,
            "allowed_hosts",
            tuple(str(h).strip().lower() for h in self.allowed_hosts if str(h).strip()),
        )
        object.__setattr__(
            self,
            "denied_hosts",
            tuple(str(h).strip().lower() for h in self.denied_hosts if str(h).strip()),
        )


@dataclass(frozen=True)
class ValidatedUrl:
    """通过 SSRF 校验后的规范化目标地址快照。"""

    url: str
    scheme: str
    host: str
    port: int
    resolved_ips: tuple[str, ...]


def _host_matches_pattern(host: str, pattern: str) -> bool:
    if pattern.startswith("*."):
        suffix = pattern[1:]  # ".example.com"
        return host.endswith(suffix) and len(host) > len(suffix)
    return host == pattern


class SSRFGuard:
    """出网 URL 安全守卫：协议/端口/域名白黑名单 + DNS 解析后全 IP 复检 + 重定向校验。"""

    def __init__(
        self,
        policy: NetworkSandboxPolicy | None = None,
        *,
        dns_resolver: DNSResolver | None = None,
    ) -> None:
        self.policy = policy or NetworkSandboxPolicy()
        self.dns_resolver: DNSResolver = dns_resolver or _default_dns_resolver

    def validate_url(self, url: str) -> ValidatedUrl:
        if not isinstance(url, str) or not url.strip():
            raise SSRFBlockedError(
                "目标 URL 不能为空",
                code="invalid_url",
            )
        cleaned_url = url.strip()
        if any(ord(ch) < 32 for ch in cleaned_url):
            raise SSRFBlockedError(
                "目标 URL 包含非法控制字符",
                code="invalid_url",
            )
        parsed = urlsplit(cleaned_url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in self.policy.allowed_schemes:
            raise SSRFBlockedError(
                f"禁止访问协议 {scheme!r}，仅允许 {list(self.policy.allowed_schemes)}",
                code="scheme_not_allowed",
                details={"scheme": scheme},
            )
        if not self.policy.allow_userinfo and (
            parsed.username is not None or parsed.password is not None
        ):
            raise SSRFBlockedError(
                "禁止在出网 URL 中携带用户信息（user:pass@host）",
                code="userinfo_not_allowed",
            )
        if not parsed.hostname:
            raise SSRFBlockedError(
                "目标 URL 缺少合法主机名",
                code="missing_host",
            )
        host = parsed.hostname.strip().lower().rstrip(".")
        try:
            port = parsed.port or (443 if scheme == "https" else 80)
        except ValueError as exc:
            raise SSRFBlockedError(
                f"目标 URL 端口非法: {exc}",
                code="invalid_port",
            ) from exc

        if self.policy.allowed_ports and port not in self.policy.allowed_ports:
            raise SSRFBlockedError(
                f"禁止访问端口 {port}，仅允许 {list(self.policy.allowed_ports)}",
                code="port_not_allowed",
                details={"host": host, "port": port},
            )

        if self.policy.block_private_ips:
            if host in _DEFAULT_BLOCKED_HOSTNAMES or any(
                host.endswith(suffix) for suffix in _DEFAULT_BLOCKED_HOST_SUFFIXES
            ):
                raise SSRFBlockedError(
                    f"禁止访问本地或内网元数据主机: {host}",
                    code="private_host_blocked",
                    details={"host": host},
                )

        if any(_host_matches_pattern(host, pat) for pat in self.policy.denied_hosts):
            raise SSRFBlockedError(
                f"主机 '{host}' 命中出网黑名单",
                code="host_denied",
                details={"host": host},
            )

        if self.policy.allowed_hosts and not any(
            _host_matches_pattern(host, pat) for pat in self.policy.allowed_hosts
        ):
            raise SSRFBlockedError(
                f"主机 '{host}' 不在允许出网白名单中",
                code="host_not_in_allowlist",
                details={"host": host},
            )

        literal_ip = _try_parse_ip_literal(host)
        if literal_ip is not None:
            resolved_ips = [literal_ip]
        else:
            try:
                resolved_ips = list(self.dns_resolver(host, port))
            except Exception as exc:
                if self.policy.fail_closed_on_dns_error:
                    raise SSRFBlockedError(
                        f"无法解析目标主机 '{host}' 的 IP（按安全失败闭合拦截）: {exc}",
                        code="dns_resolution_failed",
                        details={"host": host},
                    ) from exc
                resolved_ips = []
            if not resolved_ips and self.policy.fail_closed_on_dns_error:
                raise SSRFBlockedError(
                    f"目标主机 '{host}' 未解析到任何 IP 地址",
                    code="dns_empty_result",
                    details={"host": host},
                )

        if self.policy.block_private_ips:
            for ip in resolved_ips:
                try:
                    blocked = is_private_or_reserved_ip(ip)
                except ValueError as exc:
                    raise SSRFBlockedError(
                        f"主机 '{host}' 解析出非法 IP '{ip}'",
                        code="invalid_resolved_ip",
                        details={"host": host, "ip": ip},
                    ) from exc
                if blocked:
                    raise SSRFBlockedError(
                        f"拦截 SSRF：目标 '{host}' 解析到禁止访问的内网/保留地址 {ip}",
                        code="private_ip_blocked",
                        details={"host": host, "ip": ip},
                    )

        return ValidatedUrl(
            url=cleaned_url,
            scheme=scheme,
            host=host,
            port=port,
            resolved_ips=tuple(resolved_ips),
        )

    def validate_redirect(
        self,
        current_url: str,
        location: str,
    ) -> ValidatedUrl:
        """校验 HTTP 3xx 重定向目标，防止公网地址重定向到内网元数据接口。"""
        if not isinstance(location, str) or not location.strip():
            raise SSRFBlockedError(
                "重定向 Location 不能为空",
                code="invalid_redirect",
            )
        next_url = urljoin(current_url, location.strip())
        return self.validate_url(next_url)


def validate_outbound_url(
    url: str,
    *,
    policy: NetworkSandboxPolicy | None = None,
    dns_resolver: DNSResolver | None = None,
) -> ValidatedUrl:
    """一次性校验出网 URL 的快捷函数。"""
    return SSRFGuard(
        policy=policy,
        dns_resolver=dns_resolver,
    ).validate_url(url)


# ================================================================== 目录白名单与文件沙箱


@dataclass(frozen=True)
class PathSandboxPolicy:
    """目录白名单沙箱策略：严格分离只读与可写根目录，防穿越、防符号链接逃逸与敏感文件拦截。"""

    read_roots: tuple[Path, ...] = ()
    write_roots: tuple[Path, ...] = ()
    allow_symlinks: bool = False
    blocked_patterns: tuple[str, ...] = _DEFAULT_BLOCKED_FILE_PATTERNS
    max_read_bytes: int = 1_048_576
    max_write_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        r_roots = tuple(Path(p).resolve() for p in self.read_roots)
        w_roots = tuple(Path(p).resolve() for p in self.write_roots)
        # 可写工作目录优先排在读白名单首位，确保相对路径读写指向同一个默认工作区
        merged_read: list[Path] = list(w_roots)
        for root in r_roots:
            if root not in merged_read:
                merged_read.append(root)
        if not merged_read:
            raise ValueError("PathSandboxPolicy 至少需要配置一个 read_roots 或 write_roots")
        if self.max_read_bytes <= 0 or self.max_write_bytes <= 0:
            raise ValueError("max_read_bytes 与 max_write_bytes 必须是正整数")
        object.__setattr__(self, "read_roots", tuple(merged_read))
        object.__setattr__(self, "write_roots", w_roots)
        object.__setattr__(
            self,
            "blocked_patterns",
            tuple(str(p).strip() for p in self.blocked_patterns if str(p).strip()),
        )


class PathSandbox:
    """目录白名单文件沙箱：校验所有相对/绝对路径，拦截越界、符号链接逃逸与敏感文件。"""

    def __init__(self, policy: PathSandboxPolicy) -> None:
        self.policy = policy

    @classmethod
    def for_workspace(
        cls,
        workspace_dir: str | Path,
        *,
        extra_read_roots: Iterable[str | Path] = (),
        allow_symlinks: bool = False,
        blocked_patterns: tuple[str, ...] = _DEFAULT_BLOCKED_FILE_PATTERNS,
    ) -> PathSandbox:
        ws = Path(workspace_dir)
        return cls(
            PathSandboxPolicy(
                read_roots=tuple(Path(p) for p in extra_read_roots),
                write_roots=(ws,),
                allow_symlinks=allow_symlinks,
                blocked_patterns=blocked_patterns,
            )
        )

    def _default_base(self, *, write: bool) -> Path:
        roots = self.policy.write_roots if write else self.policy.read_roots
        if not roots:
            raise PathEscapeError(
                "当前沙箱未配置可写目录，拒绝写操作",
                code="sandbox_read_only",
            )
        return roots[0]

    def _find_containing_root(
        self,
        resolved: Path,
        roots: tuple[Path, ...],
    ) -> Path | None:
        for root in roots:
            try:
                if resolved == root or resolved.is_relative_to(root):
                    return root
            except ValueError:
                continue
        return None

    def _check_symlink_chain(
        self,
        raw_path: Path,
        root: Path,
    ) -> None:
        if self.policy.allow_symlinks:
            return
        # 逐层检查从候选路径到根目录之间是否经过符号链接
        current = raw_path
        checked: set[Path] = set()
        while current not in checked:
            checked.add(current)
            if current.is_symlink():
                raise PathEscapeError(
                    f"禁止通过符号链接访问路径: {raw_path}",
                    code="symlink_blocked",
                    details={"path": str(raw_path)},
                )
            if current == root or current.parent == current:
                break
            current = current.parent

    def _check_blocked_patterns(
        self,
        resolved: Path,
        root: Path,
    ) -> None:
        if not self.policy.blocked_patterns:
            return
        try:
            rel = resolved.relative_to(root)
            parts = rel.parts
        except ValueError:
            parts = (resolved.name,)
        for part in parts:
            part_low = part.lower()
            for pat in self.policy.blocked_patterns:
                if fnmatch.fnmatchcase(part_low, pat.lower()):
                    raise PathEscapeError(
                        f"路径命中禁止访问的敏感文件模式 '{pat}': {part}",
                        code="sensitive_path_blocked",
                        details={"pattern": pat, "segment": part},
                    )

    def resolve_path(
        self,
        path: str | Path,
        *,
        write: bool = False,
        base_dir: str | Path | None = None,
    ) -> Path:
        """将路径规范化并验证其严格落在允许的目录白名单内。"""
        raw_str = str(path)
        if not raw_str.strip():
            raise PathEscapeError(
                "目标路径不能为空",
                code="empty_path",
            )
        if "\x00" in raw_str:
            raise PathEscapeError(
                "目标路径包含非法空字节",
                code="invalid_path",
            )
        # 拦截 Windows NTFS 备用数据流（如 secret.txt:stream），保留正常盘符（C:\...）
        colon_check = raw_str[2:] if (len(raw_str) >= 2 and raw_str[1] == ":") else raw_str
        if ":" in colon_check:
            raise PathEscapeError(
                f"路径包含非法冒号/备用数据流标记: {raw_str}",
                code="invalid_path",
            )

        candidate = Path(raw_str)
        if not candidate.is_absolute():
            anchor = (
                Path(base_dir).resolve()
                if base_dir is not None
                else self._default_base(write=write)
            )
            candidate = anchor / candidate

        resolved = candidate.resolve(strict=False)
        allowed_roots = (
            self.policy.write_roots if write else self.policy.read_roots
        )
        matched_root = self._find_containing_root(
            resolved,
            allowed_roots,
        )
        if matched_root is None:
            if write and self._find_containing_root(
                resolved,
                self.policy.read_roots,
            ):
                raise PathEscapeError(
                    f"目标路径位于只读白名单目录中，禁止写入: {path}",
                    code="sandbox_read_only_root",
                    details={"path": str(path)},
                )
            raise PathEscapeError(
                f"拒绝访问：路径 '{path}' 越出允许的沙箱目录白名单",
                code="path_escape_blocked",
                details={"path": str(path)},
            )

        self._check_symlink_chain(
            candidate,
            matched_root,
        )
        self._check_blocked_patterns(
            resolved,
            matched_root,
        )
        return resolved

    def read_text(
        self,
        path: str | Path,
        *,
        encoding: str = "utf-8",
        base_dir: str | Path | None = None,
    ) -> str:
        target = self.resolve_path(
            path,
            write=False,
            base_dir=base_dir,
        )
        if not target.is_file():
            raise FileNotFoundError(f"沙箱内未找到文件: {path}")
        size = target.stat().st_size
        if size > self.policy.max_read_bytes:
            raise PathEscapeError(
                f"文件大小 ({size} bytes) 超出沙箱读取上限 ({self.policy.max_read_bytes} bytes)",
                code="file_too_large",
                details={"size": size, "limit": self.policy.max_read_bytes},
            )
        return target.read_text(encoding=encoding)

    def write_text(
        self,
        path: str | Path,
        content: str,
        *,
        encoding: str = "utf-8",
        base_dir: str | Path | None = None,
    ) -> Path:
        raw_bytes = content.encode(encoding)
        if len(raw_bytes) > self.policy.max_write_bytes:
            raise PathEscapeError(
                f"写入大小 ({len(raw_bytes)} bytes) 超出沙箱写入上限 ({self.policy.max_write_bytes} bytes)",
                code="write_too_large",
                details={"size": len(raw_bytes), "limit": self.policy.max_write_bytes},
            )
        target = self.resolve_path(
            path,
            write=True,
            base_dir=base_dir,
        )
        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        target.write_bytes(raw_bytes)
        return target


# ================================================================== 子进程与容器隔离适配器


@dataclass(frozen=True)
class SandboxExecutionPolicy:
    """子进程隔离策略（默认最小权限：仅允许白名单可执行文件、清空无关环境变量与硬超时）。"""

    allowed_executables: tuple[str, ...] = ()
    timeout: float = 10.0
    max_output_bytes: int = 65_536
    inherit_env_vars: tuple[str, ...] = _DEFAULT_SAFE_ENV_KEYS
    allow_network: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.timeout, bool) or not isinstance(
            self.timeout,
            (int, float),
        ) or float(self.timeout) <= 0:
            raise ValueError("timeout 必须是正数")
        if (
            isinstance(self.max_output_bytes, bool)
            or not isinstance(self.max_output_bytes, int)
            or self.max_output_bytes <= 0
        ):
            raise ValueError("max_output_bytes 必须是正整数")
        object.__setattr__(self, "timeout", float(self.timeout))
        object.__setattr__(
            self,
            "allowed_executables",
            tuple(
                str(exe).strip()
                for exe in self.allowed_executables
                if str(exe).strip()
            ),
        )
        object.__setattr__(
            self,
            "inherit_env_vars",
            tuple(
                str(k).strip()
                for k in self.inherit_env_vars
                if str(k).strip()
            ),
        )


@dataclass(frozen=True)
class SandboxExecutionResult:
    """沙箱执行结果（stdout/stderr 与 redacted_command 均已擦除所有受控凭证）。"""

    returncode: int
    stdout: str
    stderr: str
    duration_ms: float
    timed_out: bool = False
    truncated: bool = False
    redacted_command: tuple[str, ...] = ()
    backend: str = "subprocess"

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


class ExecutionSandbox(Protocol):
    """隔离执行适配器协议（可无缝切换本地受限子进程或 Docker/Podman 容器）。"""

    async def run(
        self,
        command: Iterable[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        credential_env: dict[str, str] | None = None,
        timeout: float | None = None,
        ctx: ToolContext | None = None,
    ) -> SandboxExecutionResult:
        """在隔离环境中运行命令并返回已脱敏结果。"""


def _normalize_exe_name(executable: str) -> str:
    name = Path(executable).name
    if os.name == "nt":
        name = name.lower()
        if name.endswith(".exe"):
            name = name[:-4]
    return name


def _truncate_and_decode(
    raw: bytes,
    max_bytes: int,
    scrubber: SecretScrubber,
) -> tuple[str, bool]:
    truncated = len(raw) > max_bytes
    sliced = raw[:max_bytes] if truncated else raw
    text = sliced.decode(
        "utf-8",
        errors="replace",
    )
    return scrubber.scrub_text(text), truncated


class SubprocessSandbox:
    """受限子进程沙箱：命令白名单、目录白名单、最小环境变量、受控凭证注入与输出擦敏。"""

    def __init__(
        self,
        path_sandbox: PathSandbox,
        policy: SandboxExecutionPolicy,
        *,
        credential_provider: CredentialProvider | None = None,
        scrubber: SecretScrubber | None = None,
        server_name: str = "sandbox",
    ) -> None:
        self.path_sandbox = path_sandbox
        self.policy = policy
        self.credential_provider = credential_provider
        self.scrubber = scrubber or SecretScrubber()
        self.server_name = server_name

    def _validate_command(self, command: Iterable[str]) -> tuple[str, ...]:
        if isinstance(command, (str, bytes)):
            raise SubprocessSandboxError(
                "command 必须是参数序列，严禁以 shell 字符串执行",
                code="shell_string_forbidden",
            )
        argv = tuple(str(arg) for arg in command)
        if not argv or not argv[0].strip():
            raise SubprocessSandboxError(
                "command 不能为空",
                code="empty_command",
            )
        if not self.policy.allowed_executables:
            raise SubprocessSandboxError(
                "未配置 allowed_executables 白名单，默认拒绝执行任何子进程",
                code="executable_not_allowed",
            )
        exe_norm = _normalize_exe_name(argv[0])
        allowed_norm = {
            _normalize_exe_name(item) for item in self.policy.allowed_executables
        }
        if exe_norm not in allowed_norm:
            raise SubprocessSandboxError(
                f"可执行文件 '{argv[0]}' 不在允许白名单 {list(self.policy.allowed_executables)} 中",
                code="executable_not_allowed",
                details={"executable": Path(argv[0]).name},
            )
        return argv

    def _build_env_and_scrubber(
        self,
        *,
        extra_env: dict[str, str] | None,
        credential_env: dict[str, str] | None,
        ctx: ToolContext | None,
    ) -> tuple[dict[str, str], SecretScrubber]:
        call_scrubber = SecretScrubber(self.scrubber._snapshot_sorted())
        clean_env: dict[str, str] = {}
        for key in self.policy.inherit_env_vars:
            if key in os.environ:
                clean_env[key] = os.environ[key]
        clean_env.setdefault("PYTHONIOENCODING", "utf-8")
        if extra_env:
            for k, v in extra_env.items():
                clean_env[str(k)] = str(v)
        if credential_env:
            if self.credential_provider is None:
                raise CredentialNotFoundError(
                    "配置了 credential_env，但沙箱未绑定 CredentialProvider"
                )
            for env_key, cred_name in credential_env.items():
                secret = self.credential_provider.resolve(
                    cred_name,
                    server_name=self.server_name,
                    tool_name="sandbox.subprocess",
                    ctx=ctx,
                )
                call_scrubber.register(secret)
                clean_env[str(env_key)] = secret.reveal()
        return clean_env, call_scrubber

    async def run(
        self,
        command: Iterable[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        credential_env: dict[str, str] | None = None,
        timeout: float | None = None,
        ctx: ToolContext | None = None,
    ) -> SandboxExecutionResult:
        argv = self._validate_command(command)
        effective_cwd = (
            self.path_sandbox.resolve_path(
                cwd,
                write=False,
            )
            if cwd is not None
            else self.path_sandbox.policy.read_roots[0]
        )
        if not effective_cwd.is_dir():
            raise PathEscapeError(
                f"工作目录不存在或不是目录: {effective_cwd}",
                code="invalid_cwd",
            )

        effective_timeout = self.policy.timeout if timeout is None else float(timeout)
        if effective_timeout <= 0:
            raise ValueError("timeout 必须是正数")

        child_env, call_scrubber = self._build_env_and_scrubber(
            extra_env=env,
            credential_env=credential_env,
            ctx=ctx,
        )
        redacted_cmd = tuple(call_scrubber.scrub_text(arg) for arg in argv)

        started = time.perf_counter()
        with span(
            "sandbox",
            f"subprocess:{Path(argv[0]).name}",
            executable=Path(argv[0]).name,
            backend="subprocess",
        ) as sp:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(effective_cwd),
                env=child_env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            timed_out = False
            try:
                out_bytes, err_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=effective_timeout,
                )
            except asyncio.TimeoutError:
                timed_out = True
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                out_bytes, err_bytes = await proc.communicate()

            stdout_text, out_trunc = _truncate_and_decode(
                out_bytes or b"",
                self.policy.max_output_bytes,
                call_scrubber,
            )
            stderr_text, err_trunc = _truncate_and_decode(
                err_bytes or b"",
                self.policy.max_output_bytes,
                call_scrubber,
            )
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            rc = -1 if timed_out else int(proc.returncode or 0)
            sp.update(
                returncode=rc,
                timed_out=timed_out,
                truncated=out_trunc or err_trunc,
                duration_ms=duration_ms,
            )
            if timed_out or rc != 0:
                sp.set_error("timeout" if timed_out else f"exit_{rc}")

        return SandboxExecutionResult(
            returncode=rc,
            stdout=stdout_text,
            stderr=stderr_text,
            duration_ms=duration_ms,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            redacted_command=redacted_cmd,
            backend="subprocess",
        )


ContainerRunner = Callable[
    [tuple[str, ...], float],
    Awaitable[tuple[int, bytes, bytes, bool]],
]


@dataclass(frozen=True)
class ContainerMount:
    """容器绑定挂载声明（宿主机路径必须通过 PathSandbox 校验）。"""

    host_path: Path
    container_path: str
    read_only: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.container_path, str) or not self.container_path.startswith("/"):
            raise ValueError("container_path 必须是以 '/' 开头的容器内绝对路径")
        object.__setattr__(self, "host_path", Path(self.host_path))


@dataclass(frozen=True)
class ContainerSandboxConfig:
    """容器隔离配置（Docker / Podman）：默认无网、只读根文件系统、去全部 Linux Capabilities。"""

    image: str
    runtime: str = "docker"
    workdir: str = "/workspace"
    network_mode: str = "none"
    read_only_rootfs: bool = True
    drop_all_caps: bool = True
    no_new_privileges: bool = True
    memory_limit: str = "256m"
    cpu_limit: str = "1.0"
    pids_limit: int = 64
    tmpfs_spec: str = "/tmp:rw,noexec,nosuid,size=64m"
    user: str | None = None
    timeout: float = 15.0
    max_output_bytes: int = 65_536

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image.strip():
            raise ValueError("容器 image 不能为空")
        if self.runtime not in ("docker", "podman"):
            raise ValueError("runtime 仅支持 'docker' 或 'podman'")
        if not isinstance(self.workdir, str) or not self.workdir.startswith("/"):
            raise ValueError("workdir 必须是以 '/' 开头的容器内绝对路径")
        if self.pids_limit <= 0 or self.timeout <= 0 or self.max_output_bytes <= 0:
            raise ValueError("pids_limit / timeout / max_output_bytes 必须是正数")


async def _default_container_runner(
    argv: tuple[str, ...],
    timeout: float,
) -> tuple[int, bytes, bytes, bool]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    timed_out = False
    try:
        out_b, err_b = await asyncio.wait_for(
            proc.communicate(),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        timed_out = True
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        out_b, err_b = await proc.communicate()
    rc = -1 if timed_out else int(proc.returncode or 0)
    return rc, out_b or b"", err_b or b"", timed_out


class ContainerSandboxAdapter:
    """容器隔离执行适配器：挂载路径走 PathSandbox 校验，凭证仅注入子进程且全链路脱敏。"""

    def __init__(
        self,
        config: ContainerSandboxConfig,
        path_sandbox: PathSandbox,
        *,
        mounts: Iterable[ContainerMount] = (),
        credential_provider: CredentialProvider | None = None,
        scrubber: SecretScrubber | None = None,
        runner: ContainerRunner | None = None,
        server_name: str = "container_sandbox",
    ) -> None:
        self.config = config
        self.path_sandbox = path_sandbox
        self.mounts = tuple(mounts)
        self.credential_provider = credential_provider
        self.scrubber = scrubber or SecretScrubber()
        self.runner: ContainerRunner = runner or _default_container_runner
        self.server_name = server_name

    def build_command(
        self,
        command: Iterable[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        credential_env: dict[str, str] | None = None,
        ctx: ToolContext | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], SecretScrubber]:
        """构造完整容器启动命令与脱敏展示命令（绝不暴露明文凭证）。"""
        if isinstance(command, (str, bytes)):
            raise SubprocessSandboxError(
                "command 必须是参数序列，不能传单个字符串",
                code="shell_string_forbidden",
            )
        inner_cmd = tuple(str(arg) for arg in command)
        if not inner_cmd:
            raise SubprocessSandboxError(
                "容器内执行命令不能为空",
                code="empty_command",
            )

        call_scrubber = SecretScrubber(self.scrubber._snapshot_sorted())
        argv: list[str] = [self.config.runtime, "run", "--rm"]
        redacted: list[str] = [self.config.runtime, "run", "--rm"]

        def _append(*parts: str) -> None:
            argv.extend(parts)
            redacted.extend(parts)

        _append("--network", self.config.network_mode)
        if self.config.read_only_rootfs:
            _append("--read-only")
        if self.config.drop_all_caps:
            _append("--cap-drop", "ALL")
        if self.config.no_new_privileges:
            _append("--security-opt", "no-new-privileges")
        _append("--pids-limit", str(self.config.pids_limit))
        _append("--memory", self.config.memory_limit)
        _append("--cpus", self.config.cpu_limit)
        if self.config.tmpfs_spec:
            _append("--tmpfs", self.config.tmpfs_spec)
        if self.config.user:
            _append("--user", self.config.user)

        workdir = str(cwd) if cwd is not None else self.config.workdir
        if not workdir.startswith("/"):
            raise SubprocessSandboxError(
                "容器内 workdir 必须是以 '/' 开头的绝对路径",
                code="invalid_container_workdir",
            )
        _append("-w", workdir)

        for mount in self.mounts:
            safe_host = self.path_sandbox.resolve_path(
                mount.host_path,
                write=not mount.read_only,
            )
            mode = "ro" if mount.read_only else "rw"
            _append("-v", f"{safe_host}:{mount.container_path}:{mode}")

        if env:
            for k, v in sorted(env.items()):
                _append("-e", f"{k}={v}")

        if credential_env:
            if self.credential_provider is None:
                raise CredentialNotFoundError(
                    "配置了 credential_env，但容器适配器未绑定 CredentialProvider"
                )
            for env_key, cred_name in sorted(credential_env.items()):
                secret = self.credential_provider.resolve(
                    cred_name,
                    server_name=self.server_name,
                    tool_name="sandbox.container",
                    ctx=ctx,
                )
                call_scrubber.register(secret)
                argv.extend(["-e", f"{env_key}={secret.reveal()}"])
                redacted.extend(["-e", f"{env_key}={SECRET_PLACEHOLDER}"])

        _append(self.config.image)
        argv.extend(inner_cmd)
        redacted.extend(call_scrubber.scrub_text(part) for part in inner_cmd)
        return tuple(argv), tuple(redacted), call_scrubber

    async def run(
        self,
        command: Iterable[str],
        *,
        cwd: str | Path | None = None,
        env: dict[str, str] | None = None,
        credential_env: dict[str, str] | None = None,
        timeout: float | None = None,
        ctx: ToolContext | None = None,
    ) -> SandboxExecutionResult:
        argv, redacted_cmd, call_scrubber = self.build_command(
            command,
            cwd=cwd,
            env=env,
            credential_env=credential_env,
            ctx=ctx,
        )
        effective_timeout = self.config.timeout if timeout is None else float(timeout)
        if effective_timeout <= 0:
            raise ValueError("timeout 必须是正数")

        started = time.perf_counter()
        with span(
            "sandbox",
            f"container:{self.config.image}",
            image=self.config.image,
            network_mode=self.config.network_mode,
            backend=self.config.runtime,
        ) as sp:
            rc, out_b, err_b, timed_out = await self.runner(
                argv,
                effective_timeout,
            )
            stdout_text, out_trunc = _truncate_and_decode(
                out_b,
                self.config.max_output_bytes,
                call_scrubber,
            )
            stderr_text, err_trunc = _truncate_and_decode(
                err_b,
                self.config.max_output_bytes,
                call_scrubber,
            )
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            sp.update(
                returncode=rc,
                timed_out=timed_out,
                truncated=out_trunc or err_trunc,
                duration_ms=duration_ms,
            )
            if timed_out or rc != 0:
                sp.set_error("timeout" if timed_out else f"exit_{rc}")

        return SandboxExecutionResult(
            returncode=rc,
            stdout=stdout_text,
            stderr=stderr_text,
            duration_ms=duration_ms,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            redacted_command=redacted_cmd,
            backend=self.config.runtime,
        )
