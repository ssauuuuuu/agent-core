"""MCP 客户端与传输层：协议契约、传输抽象、连接生命周期、健康检查与断连重连。"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import math
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from agent.execution_policy import TransientToolError
from agent.observability.tracer import span

logger = logging.getLogger(__name__)

MCP_PROTOCOL_VERSION = "2025-03-26"
_SERVER_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


class MCPTransportType(str, Enum):
    """MCP 传输协议类型。"""

    STDIO = "stdio"
    SSE = "sse"
    STREAMABLE_HTTP = "streamable_http"
    IN_MEMORY = "in_memory"


class MCPConnectionState(str, Enum):
    """MCP 客户端连接生命周期状态。"""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    READY = "ready"
    DEGRADED = "degraded"
    CLOSED = "closed"


class MCPError(RuntimeError):
    """MCP 结构化基础异常：携带错误码、可重试标记与服务来源。"""

    default_code = "mcp_error"
    default_retryable = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        server_name: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        self.code = code or self.default_code
        self.retryable = (
            self.default_retryable if retryable is None else retryable
        )
        self.server_name = server_name
        self.details = copy.deepcopy(details or {})
        super().__init__(message)


class MCPConnectionError(MCPError, TransientToolError):
    """传输断连、超时或握手失败：同时继承 TransientToolError 对接只读重试。"""

    default_code = "mcp_connection_error"
    default_retryable = True


class MCPProtocolError(MCPError):
    """JSON-RPC 协议格式错误或远端返回非临时协议错误。"""

    default_code = "mcp_protocol_error"
    default_retryable = False


class MCPToolExecutionError(MCPError):
    """远端 MCP 工具返回 isError=True 时的业务执行异常。"""

    default_code = "mcp_tool_error"
    default_retryable = False


def _require_pos_float(
    value: Any,
    field_name: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是正数")
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise ValueError(f"{field_name} 必须是有限正数")
    return num


@dataclass(frozen=True)
class MCPServerConfig:
    """单个 MCP Server 的不可变连接配置（凭证字段隐藏于 repr 防日志泄漏）。"""

    name: str
    transport: MCPTransportType = MCPTransportType.STDIO
    command: tuple[str, ...] = ()
    url: str | None = None
    headers: dict[str, str] = field(
        default_factory=dict,
        repr=False,
    )
    env: dict[str, str] = field(
        default_factory=dict,
        repr=False,
    )
    connect_timeout: float = 10.0
    request_timeout: float = 15.0
    max_reconnect_attempts: int = 2
    reconnect_delay: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _SERVER_NAME_RE.match(
            self.name.strip()
        ):
            raise ValueError("MCP 服务名只允许字母、数字、下划线和短横线，长度 1~64")
        cleaned_name = self.name.strip()
        transport = (
            self.transport
            if isinstance(self.transport, MCPTransportType)
            else MCPTransportType(self.transport)
        )
        if isinstance(self.command, (str, bytes)):
            raise ValueError("command 必须是参数序列，不能传单个字符串")
        cleaned_cmd = tuple(str(x) for x in self.command if str(x).strip())
        cleaned_url = (self.url or "").strip() or None

        if transport is MCPTransportType.STDIO and not cleaned_cmd:
            raise ValueError("STDIO 传输必须提供非空 command")
        if transport in (MCPTransportType.SSE, MCPTransportType.STREAMABLE_HTTP):
            if not cleaned_url or not cleaned_url.startswith(("http://", "https://")):
                raise ValueError(f"{transport.value} 传输必须提供合法 http(s) url")
        if (
            isinstance(self.max_reconnect_attempts, bool)
            or not isinstance(self.max_reconnect_attempts, int)
            or self.max_reconnect_attempts < 0
        ):
            raise ValueError("max_reconnect_attempts 必须是 >= 0 的整数")
        if (
            isinstance(self.reconnect_delay, bool)
            or not isinstance(self.reconnect_delay, (int, float))
            or not math.isfinite(float(self.reconnect_delay))
            or float(self.reconnect_delay) < 0
        ):
            raise ValueError("reconnect_delay 必须是 >= 0 的有限数字")

        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "transport", transport)
        object.__setattr__(self, "command", cleaned_cmd)
        object.__setattr__(self, "url", cleaned_url)
        object.__setattr__(
            self,
            "headers",
            {str(k): str(v) for k, v in dict(self.headers).items()},
        )
        object.__setattr__(
            self,
            "env",
            {str(k): str(v) for k, v in dict(self.env).items()},
        )
        object.__setattr__(
            self,
            "connect_timeout",
            _require_pos_float(
                self.connect_timeout,
                "connect_timeout",
            ),
        )
        object.__setattr__(
            self,
            "request_timeout",
            _require_pos_float(
                self.request_timeout,
                "request_timeout",
            ),
        )
        object.__setattr__(self, "reconnect_delay", float(self.reconnect_delay))


@dataclass(frozen=True)
class MCPToolDefinition:
    """远端 MCP Server 暴露的单条工具定义。"""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MCPResourceDefinition:
    """远端 MCP Server 暴露的单条只读资源定义。"""

    uri: str
    name: str
    description: str = ""
    mime_type: str = "text/plain"


@dataclass(frozen=True)
class MCPCallResult:
    """远端 tools/call 返回的结构化结果。"""

    content: list[dict[str, Any]] = field(default_factory=list)
    is_error: bool = False
    structured_content: Any = None

    def text(self) -> str:
        parts = [
            str(item.get("text", ""))
            for item in self.content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)


@dataclass(frozen=True)
class MCPHealthStatus:
    """MCP 连接健康检查快照。"""

    server_name: str
    state: MCPConnectionState
    healthy: bool
    latency_ms: float | None = None
    error: str | None = None


class MCPTransport(Protocol):
    """MCP 底层 JSON-RPC 2.0 传输协议（屏蔽 stdio / HTTP / SSE / 内存差异）。"""

    @property
    def is_open(self) -> bool:
        """当前传输通道是否处于可用打开状态。"""

    async def open(self) -> None:
        """建立底层传输连接。"""

    async def request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        """发送一条 JSON-RPC 请求并等待对应的 JSON-RPC 响应。"""

    async def notify(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> None:
        """发送一条无需响应的 JSON-RPC 通知。"""

    async def close(self) -> None:
        """关闭并回收底层连接或子进程资源（幂等）。"""


def _parse_sse_json_messages(raw_text: str) -> list[dict[str, Any]]:
    """从 SSE (text/event-stream) 响应体提取所有 JSON-RPC 数据事件。"""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        body = "\n".join(data_lines).strip()
        data_lines.clear()
        if not body or body == "[DONE]":
            return
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            messages.append(parsed)

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            _flush()
            continue
        if stripped.startswith(":"):
            continue
        if stripped.startswith("data:"):
            data_lines.append(stripped[5:].lstrip())
    _flush()
    return messages


class StdioMCPTransport:
    """基于异步子进程 stdin/stdout 换行 JSON-RPC 2.0 的本地 MCP 传输。"""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._io_lock = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        return (
            self._proc is not None
            and self._proc.returncode is None
            and self._proc.stdin is not None
            and self._proc.stdout is not None
        )

    _SAFE_STDIO_ENV_KEYS: frozenset[str] = frozenset(
        {
            "PATH",
            "PATHEXT",
            "SYSTEMROOT",
            "COMSPEC",
            "WINDIR",
            "TEMP",
            "TMP",
            "HOME",
            "USERPROFILE",
            "LANG",
            "LC_ALL",
            "PYTHONPATH",
            "PYTHONUTF8",
            "PYTHONIOENCODING",
        }
    )

    async def open(self) -> None:
        if self.is_open:
            return
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in self._SAFE_STDIO_ENV_KEYS
        }
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.update(self.config.env)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *self.config.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            self._proc = None
            raise MCPConnectionError(
                f"无法启动 MCP STDIO 子进程: {exc}",
                code="mcp_spawn_failed",
                server_name=self.config.name,
            ) from exc

    async def _write_line(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> None:
        if not self.is_open or self._proc is None or self._proc.stdin is None:
            raise MCPConnectionError(
                "MCP STDIO 子进程未连接或已退出",
                code="mcp_disconnected",
                server_name=self.config.name,
            )
        raw = (
            json.dumps(
                payload,
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
        try:
            self._proc.stdin.write(raw)
            await asyncio.wait_for(
                self._proc.stdin.drain(),
                timeout=timeout,
            )
        except asyncio.TimeoutError as exc:
            raise MCPConnectionError(
                "向 MCP STDIO 子进程写入超时",
                code="mcp_timeout",
                server_name=self.config.name,
            ) from exc
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            await self.close()
            raise MCPConnectionError(
                f"MCP STDIO 管道写入失败: {exc}",
                code="mcp_disconnected",
                server_name=self.config.name,
            ) from exc

    async def request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        req_id = payload.get("id")
        deadline = time.monotonic() + timeout
        async with self._io_lock:
            await self._write_line(
                payload,
                timeout=timeout,
            )
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MCPConnectionError(
                        f"MCP STDIO 请求超时 ({timeout:.2f}s)",
                        code="mcp_timeout",
                        server_name=self.config.name,
                    )
                if self._proc is None or self._proc.stdout is None:
                    raise MCPConnectionError(
                        "MCP STDIO 子进程输出流不可用",
                        code="mcp_disconnected",
                        server_name=self.config.name,
                    )
                try:
                    raw_line = await asyncio.wait_for(
                        self._proc.stdout.readline(),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError as exc:
                    raise MCPConnectionError(
                        f"MCP STDIO 等待响应超时 ({timeout:.2f}s)",
                        code="mcp_timeout",
                        server_name=self.config.name,
                    ) from exc

                if not raw_line:
                    stderr_hint = ""
                    if self._proc.stderr is not None:
                        try:
                            err_bytes = await asyncio.wait_for(
                                self._proc.stderr.read(512),
                                timeout=0.2,
                            )
                            stderr_hint = err_bytes.decode(
                                "utf-8",
                                errors="replace",
                            ).strip()
                        except Exception:
                            stderr_hint = ""
                    await self.close()
                    msg = "MCP STDIO 子进程已断开连接（EOF）"
                    if stderr_hint:
                        msg = f"{msg}: {stderr_hint}"
                    raise MCPConnectionError(
                        msg,
                        code="mcp_disconnected",
                        server_name=self.config.name,
                    )

                text = raw_line.decode(
                    "utf-8",
                    errors="replace",
                ).strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise MCPProtocolError(
                        f"MCP STDIO 返回非法 JSON: {text[:120]!r}",
                        server_name=self.config.name,
                    ) from exc
                if not isinstance(parsed, dict):
                    raise MCPProtocolError(
                        "MCP STDIO 响应必须是 JSON 对象",
                        server_name=self.config.name,
                    )
                if "id" not in parsed:
                    continue
                if parsed.get("id") == req_id:
                    return parsed

    async def notify(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> None:
        async with self._io_lock:
            await self._write_line(
                payload,
                timeout=timeout,
            )

    async def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc.returncode is None:
            try:
                await asyncio.wait_for(
                    proc.wait(),
                    timeout=min(1.0, self.config.connect_timeout),
                )
            except asyncio.TimeoutError:
                try:
                    proc.terminate()
                    await asyncio.wait_for(
                        proc.wait(),
                        timeout=1.0,
                    )
                except Exception:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass


class StreamableHttpMCPTransport:
    """基于 HTTP JSON / SSE 的 MCP 远程传输（惰性导入 httpx，支持 MockTransport 注入）。"""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        http_client: Any | None = None,
    ) -> None:
        self.config = config
        self._injected_client = http_client
        self._client: Any | None = http_client
        self._owns_client = http_client is None
        self._opened = False
        self._session_id: str | None = None

    @property
    def is_open(self) -> bool:
        return self._opened and self._client is not None

    async def open(self) -> None:
        if self.is_open:
            return
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:
                raise MCPConnectionError(
                    "使用 HTTP/SSE MCP 传输需要安装 httpx",
                    code="mcp_missing_dependency",
                    retryable=False,
                    server_name=self.config.name,
                ) from exc
            self._client = httpx.AsyncClient(
                timeout=self.config.request_timeout,
            )
            self._owns_client = True
        self._opened = True

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        headers.update(self.config.headers)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    async def _post(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> Any:
        if not self.is_open or self._client is None or not self.config.url:
            raise MCPConnectionError(
                "MCP HTTP 传输未打开",
                code="mcp_disconnected",
                server_name=self.config.name,
            )
        try:
            resp = await self._client.post(
                self.config.url,
                json=payload,
                headers=self._build_headers(),
                timeout=timeout,
            )
        except Exception as exc:
            name = type(exc).__name__
            if "Timeout" in name or isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                raise MCPConnectionError(
                    f"MCP HTTP 请求超时: {exc}",
                    code="mcp_timeout",
                    server_name=self.config.name,
                ) from exc
            raise MCPConnectionError(
                f"MCP HTTP 网络错误 ({name}): {exc}",
                code="mcp_disconnected",
                server_name=self.config.name,
            ) from exc

        sid = resp.headers.get("mcp-session-id")
        if sid:
            self._session_id = sid

        status = int(resp.status_code)
        if status in (408, 429) or status >= 500:
            raise MCPConnectionError(
                f"MCP 远端服务临时不可用 (HTTP {status})",
                code=f"http_{status}",
                retryable=True,
                server_name=self.config.name,
                details={"status_code": status},
            )
        if status >= 400:
            raise MCPProtocolError(
                f"MCP HTTP 请求被拒绝 (HTTP {status}): {resp.text[:200]}",
                code=f"http_{status}",
                server_name=self.config.name,
                details={"status_code": status},
            )
        return resp

    async def request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        resp = await self._post(
            payload,
            timeout=timeout,
        )
        ctype = (resp.headers.get("content-type") or "").lower()
        req_id = payload.get("id")
        try:
            if "text/event-stream" in ctype:
                events = _parse_sse_json_messages(resp.text)
                for msg in events:
                    if msg.get("id") == req_id:
                        return msg
                if events:
                    return events[-1]
                raise MCPProtocolError(
                    "MCP SSE 响应未包含有效的 JSON-RPC 消息",
                    server_name=self.config.name,
                )
            parsed = resp.json()
        except MCPProtocolError:
            raise
        except Exception as exc:
            raise MCPProtocolError(
                f"MCP HTTP 响应解析失败: {exc}",
                server_name=self.config.name,
            ) from exc

        if not isinstance(parsed, dict):
            raise MCPProtocolError(
                "MCP HTTP 响应必须是 JSON 对象",
                server_name=self.config.name,
            )
        return parsed

    async def notify(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> None:
        await self._post(
            payload,
            timeout=timeout,
        )

    async def close(self) -> None:
        self._opened = False
        self._session_id = None
        if self._owns_client and self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None


MockToolHandler = Callable[[dict[str, Any]], Any | Awaitable[Any]]


class MockMCPTransport:
    """可控离线 Mock MCP Server 传输：支持工具/资源注册、延迟、断连与协议错误注入。"""

    def __init__(
        self,
        server_name: str = "mock_mcp",
        *,
        server_version: str = "1.0.0",
    ) -> None:
        self.server_name = server_name
        self.server_version = server_version
        self._tools: dict[str, tuple[MCPToolDefinition, MockToolHandler]] = {}
        self._resources: dict[str, tuple[MCPResourceDefinition, str]] = {}
        self._opened = False
        self.disconnected = False
        self.fail_next_requests = 0
        self.fail_next_opens = 0
        self.latency = 0.0
        self.protocol_error_methods: set[str] = set()
        self.open_count = 0
        self.close_count = 0
        self.request_history: list[dict[str, Any]] = []
        self.notification_history: list[dict[str, Any]] = []

    @property
    def is_open(self) -> bool:
        return self._opened and not self.disconnected

    def register_tool(
        self,
        definition: MCPToolDefinition,
        handler: MockToolHandler,
    ) -> None:
        self._tools[definition.name] = (definition, handler)

    def register_resource(
        self,
        definition: MCPResourceDefinition,
        text: str,
    ) -> None:
        self._resources[definition.uri] = (definition, text)

    async def open(self) -> None:
        self.open_count += 1
        if self.fail_next_opens > 0:
            self.fail_next_opens -= 1
            raise MCPConnectionError(
                "模拟 MCP 建连失败",
                code="mcp_connect_failed",
                server_name=self.server_name,
            )
        self.disconnected = False
        self._opened = True

    async def notify(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> None:
        if not self.is_open:
            raise MCPConnectionError(
                "Mock MCP 传输已断开",
                code="mcp_disconnected",
                server_name=self.server_name,
            )
        self.notification_history.append(copy.deepcopy(payload))

    async def request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float,
    ) -> dict[str, Any]:
        self.request_history.append(copy.deepcopy(payload))
        if not self.is_open:
            raise MCPConnectionError(
                "Mock MCP 传输未连接或已断开",
                code="mcp_disconnected",
                server_name=self.server_name,
            )
        if self.fail_next_requests > 0:
            self.fail_next_requests -= 1
            self.disconnected = True
            raise MCPConnectionError(
                "模拟 MCP 请求过程中连接中断",
                code="mcp_disconnected",
                server_name=self.server_name,
            )
        if self.latency > 0:
            if self.latency > timeout:
                await asyncio.sleep(timeout)
                raise MCPConnectionError(
                    f"Mock MCP 请求超时 ({timeout:.2f}s)",
                    code="mcp_timeout",
                    server_name=self.server_name,
                )
            await asyncio.sleep(self.latency)

        req_id = payload.get("id")
        method = str(payload.get("method", ""))
        params = payload.get("params") or {}

        if method in self.protocol_error_methods:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32603,
                    "message": f"模拟协议错误: {method}",
                },
            }

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {},
                        "resources": {},
                    },
                    "serverInfo": {
                        "name": self.server_name,
                        "version": self.server_version,
                    },
                },
            }

        if method == "ping":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {},
            }

        if method == "tools/list":
            tools_payload = [
                {
                    "name": td.name,
                    "description": td.description,
                    "inputSchema": copy.deepcopy(td.input_schema),
                    "annotations": copy.deepcopy(td.annotations),
                }
                for td, _ in self._tools.values()
            ]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": tools_payload},
            }

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            args = params.get("arguments") or {}
            entry = self._tools.get(tool_name)
            if entry is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": f"未知 MCP 工具: {tool_name}",
                    },
                }
            _, handler = entry
            try:
                raw = handler(dict(args))
                if inspect.isawaitable(raw):
                    raw = await raw
            except MCPToolExecutionError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": str(exc)}],
                        "isError": True,
                    },
                }
            except MCPError:
                raise
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": f"{type(exc).__name__}: {exc}"}
                        ],
                        "isError": True,
                    },
                }

            if isinstance(raw, MCPCallResult):
                result_body: dict[str, Any] = {
                    "content": copy.deepcopy(raw.content),
                    "isError": raw.is_error,
                }
                if raw.structured_content is not None:
                    result_body["structuredContent"] = copy.deepcopy(
                        raw.structured_content
                    )
            elif isinstance(raw, dict):
                result_body = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(raw, ensure_ascii=False),
                        }
                    ],
                    "structuredContent": copy.deepcopy(raw),
                    "isError": False,
                }
            else:
                result_body = {
                    "content": [{"type": "text", "text": str(raw)}],
                    "isError": False,
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": result_body,
            }

        if method == "resources/list":
            res_payload = [
                {
                    "uri": rd.uri,
                    "name": rd.name,
                    "description": rd.description,
                    "mimeType": rd.mime_type,
                }
                for rd, _ in self._resources.values()
            ]
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"resources": res_payload},
            }

        if method == "resources/read":
            uri = str(params.get("uri", ""))
            entry = self._resources.get(uri)
            if entry is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32002,
                        "message": f"未找到 MCP 资源: {uri}",
                    },
                }
            rd, text = entry
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": rd.uri,
                            "mimeType": rd.mime_type,
                            "text": text,
                        }
                    ]
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": f"不支持的 MCP 方法: {method}",
            },
        }

    async def close(self) -> None:
        self.close_count += 1
        self._opened = False


def build_mcp_transport(
    config: MCPServerConfig,
    *,
    http_client: Any | None = None,
) -> MCPTransport:
    """按配置创建默认 MCP 传输实例。"""
    if config.transport is MCPTransportType.STDIO:
        return StdioMCPTransport(config)
    if config.transport in (
        MCPTransportType.SSE,
        MCPTransportType.STREAMABLE_HTTP,
    ):
        return StreamableHttpMCPTransport(
            config,
            http_client=http_client,
        )
    raise ValueError(
        f"传输类型 {config.transport.value} 需要显式传入 transport 实例"
    )


class MCPClient:
    """MCP 客户端：管理连接握手、健康检查、工具/资源调用、受控重连与 Trace 埋点。"""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        transport: MCPTransport | None = None,
        http_client: Any | None = None,
    ) -> None:
        self.config = config
        self.transport: MCPTransport = (
            transport
            if transport is not None
            else build_mcp_transport(
                config,
                http_client=http_client,
            )
        )
        self.state: MCPConnectionState = MCPConnectionState.DISCONNECTED
        self.server_info: dict[str, Any] = {}
        self.server_capabilities: dict[str, Any] = {}
        self.protocol_version: str = MCP_PROTOCOL_VERSION
        self._req_seq = 0
        self._reconnect_lock = asyncio.Lock()
        self._reconnect_count = 0

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    def _next_id(self) -> int:
        self._req_seq += 1
        return self._req_seq

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: Any,
        exc: Any,
        tb: Any,
    ) -> None:
        await self.close()

    async def _handshake(self) -> None:
        """打开底层传输并执行 MCP initialize + notifications/initialized 握手。"""
        self.state = MCPConnectionState.CONNECTING
        try:
            await asyncio.wait_for(
                self.transport.open(),
                timeout=self.config.connect_timeout,
            )
            init_payload = {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "agent-core",
                        "version": "0.2.0",
                    },
                },
            }
            resp = await self.transport.request(
                init_payload,
                timeout=self.config.connect_timeout,
            )
            result = self._unwrap_result(
                resp,
                method="initialize",
            )
            self.protocol_version = str(
                result.get("protocolVersion") or MCP_PROTOCOL_VERSION
            )
            self.server_info = copy.deepcopy(result.get("serverInfo") or {})
            self.server_capabilities = copy.deepcopy(
                result.get("capabilities") or {}
            )
            await self.transport.notify(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized",
                    "params": {},
                },
                timeout=self.config.connect_timeout,
            )
            self.state = MCPConnectionState.READY
        except asyncio.TimeoutError as exc:
            await self._mark_degraded()
            raise MCPConnectionError(
                f"MCP 服务 {self.config.name} 握手超时",
                code="mcp_connect_timeout",
                server_name=self.config.name,
            ) from exc
        except MCPError:
            await self._mark_degraded()
            raise
        except Exception as exc:
            await self._mark_degraded()
            raise MCPConnectionError(
                f"MCP 服务 {self.config.name} 握手失败: {exc}",
                code="mcp_connect_failed",
                server_name=self.config.name,
            ) from exc

    async def _mark_degraded(self) -> None:
        if self.state is not MCPConnectionState.CLOSED:
            self.state = MCPConnectionState.DEGRADED
        try:
            await self.transport.close()
        except Exception:
            pass

    async def connect(self) -> dict[str, Any]:
        """建立连接并完成 MCP 协议握手；已就绪时幂等返回。"""
        if self.state is MCPConnectionState.CLOSED:
            raise MCPConnectionError(
                f"MCP 客户端 {self.config.name} 已关闭，不能再次连接",
                code="mcp_closed",
                retryable=False,
                server_name=self.config.name,
            )
        if self.state is MCPConnectionState.READY and self.transport.is_open:
            return copy.deepcopy(self.server_info)
        with span(
            "mcp",
            f"connect:{self.config.name}",
            server=self.config.name,
            transport=self.config.transport.value,
        ) as sp:
            try:
                await self._handshake()
                sp.update(
                    output=self.server_info,
                    protocol_version=self.protocol_version,
                )
            except Exception as exc:
                sp.set_error(str(exc))
                raise
        return copy.deepcopy(self.server_info)

    async def reconnect(self) -> None:
        """在互斥锁保护下执行受控退避重连，防止并发请求触发重连风暴。"""
        if self.state is MCPConnectionState.CLOSED:
            raise MCPConnectionError(
                f"MCP 客户端 {self.config.name} 已关闭，无法重连",
                code="mcp_closed",
                retryable=False,
                server_name=self.config.name,
            )
        async with self._reconnect_lock:
            if self.state is MCPConnectionState.READY and self.transport.is_open:
                return
            attempts = max(1, self.config.max_reconnect_attempts)
            last_error: Exception | None = None
            with span(
                "mcp",
                f"reconnect:{self.config.name}",
                server=self.config.name,
                max_attempts=attempts,
            ) as sp:
                for attempt in range(1, attempts + 1):
                    try:
                        await self.transport.close()
                    except Exception:
                        pass
                    try:
                        await self._handshake()
                        self._reconnect_count += 1
                        sp.update(
                            attempt=attempt,
                            reconnect_count=self._reconnect_count,
                        )
                        return
                    except MCPConnectionError as exc:
                        last_error = exc
                        if attempt < attempts and self.config.reconnect_delay > 0:
                            await asyncio.sleep(
                                self.config.reconnect_delay * (2 ** (attempt - 1))
                            )
                sp.set_error(str(last_error))
            assert last_error is not None
            raise last_error

    def _unwrap_result(
        self,
        resp: dict[str, Any],
        *,
        method: str,
    ) -> dict[str, Any]:
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            if isinstance(err, dict):
                err_code = err.get("code", "unknown")
                err_msg = str(err.get("message") or "远端返回 JSON-RPC 错误")
                raise MCPProtocolError(
                    f"MCP {method} 返回错误 ({err_code}): {err_msg}",
                    code=f"jsonrpc_{err_code}",
                    server_name=self.config.name,
                    details=err,
                )
            raise MCPProtocolError(
                f"MCP {method} 返回错误: {err}",
                server_name=self.config.name,
            )
        result = resp.get("result")
        if not isinstance(result, dict):
            raise MCPProtocolError(
                f"MCP {method} 缺少对象类型的 result 字段",
                server_name=self.config.name,
            )
        return result

    async def _send_rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        auto_reconnect_before: bool = True,
        retry_after_midflight_disconnect: bool = False,
    ) -> dict[str, Any]:
        """统一 JSON-RPC 调用：只读发现可断连重连，写/工具调用中段断连绝不盲重。"""
        if self.state is MCPConnectionState.CLOSED:
            raise MCPConnectionError(
                f"MCP 客户端 {self.config.name} 已关闭",
                code="mcp_closed",
                retryable=False,
                server_name=self.config.name,
            )
        effective_timeout = (
            self.config.request_timeout if timeout is None else timeout
        )
        if self.state is not MCPConnectionState.READY or not self.transport.is_open:
            if not auto_reconnect_before:
                raise MCPConnectionError(
                    f"MCP 服务 {self.config.name} 当前未就绪 ({self.state.value})",
                    code="mcp_not_ready",
                    server_name=self.config.name,
                )
            if self.state is MCPConnectionState.DISCONNECTED:
                await self.connect()
            else:
                await self.reconnect()

        max_tries = (
            1 + self.config.max_reconnect_attempts
            if retry_after_midflight_disconnect
            else 1
        )
        with span(
            "mcp",
            f"{method}:{self.config.name}",
            server=self.config.name,
            method=method,
        ) as sp:
            for attempt in range(1, max_tries + 1):
                payload: dict[str, Any] = {
                    "jsonrpc": "2.0",
                    "id": self._next_id(),
                    "method": method,
                }
                if params is not None:
                    payload["params"] = params
                try:
                    resp = await self.transport.request(
                        payload,
                        timeout=effective_timeout,
                    )
                    result = self._unwrap_result(
                        resp,
                        method=method,
                    )
                    sp.update(attempt=attempt)
                    return result
                except MCPConnectionError as exc:
                    await self._mark_degraded()
                    if attempt < max_tries:
                        logger.warning(
                            "MCP %s.%s 连接中断，准备第 %d 次重连: %s",
                            self.config.name,
                            method,
                            attempt,
                            exc,
                        )
                        await self.reconnect()
                        continue
                    sp.set_error(str(exc))
                    raise
                except Exception as exc:
                    sp.set_error(str(exc))
                    raise
        raise MCPConnectionError(
            f"MCP {self.config.name}.{method} 请求失败",
            server_name=self.config.name,
        )

    async def ping(
        self,
        *,
        timeout: float | None = None,
        allow_reconnect: bool = False,
    ) -> float:
        """发送 MCP ping 并返回往返耗时（毫秒）。"""
        started = time.perf_counter()
        await self._send_rpc(
            "ping",
            timeout=timeout,
            auto_reconnect_before=allow_reconnect,
            retry_after_midflight_disconnect=allow_reconnect,
        )
        return round((time.perf_counter() - started) * 1000, 2)

    async def health_check(
        self,
        *,
        timeout: float | None = None,
    ) -> MCPHealthStatus:
        """执行非侵入健康探测（不静默重连，如实暴露降级或断连状态）。"""
        if self.state is MCPConnectionState.CLOSED:
            return MCPHealthStatus(
                server_name=self.config.name,
                state=self.state,
                healthy=False,
                error="client_closed",
            )
        if self.state is not MCPConnectionState.READY or not self.transport.is_open:
            return MCPHealthStatus(
                server_name=self.config.name,
                state=self.state,
                healthy=False,
                error=f"state={self.state.value}",
            )
        try:
            latency = await self.ping(
                timeout=timeout,
                allow_reconnect=False,
            )
            return MCPHealthStatus(
                server_name=self.config.name,
                state=self.state,
                healthy=True,
                latency_ms=latency,
            )
        except MCPError as exc:
            return MCPHealthStatus(
                server_name=self.config.name,
                state=self.state,
                healthy=False,
                error=f"{exc.code}: {exc}",
            )

    async def list_tools(self) -> list[MCPToolDefinition]:
        """列举远端工具定义（支持游标分页与只读断连重连）。"""
        tools: list[MCPToolDefinition] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = {"cursor": cursor} if cursor else {}
            result = await self._send_rpc(
                "tools/list",
                params,
                auto_reconnect_before=True,
                retry_after_midflight_disconnect=True,
            )
            raw_tools = result.get("tools")
            if not isinstance(raw_tools, list):
                raise MCPProtocolError(
                    "tools/list 返回的 tools 字段必须是列表",
                    server_name=self.config.name,
                )
            for item in raw_tools:
                if not isinstance(item, dict) or not item.get("name"):
                    raise MCPProtocolError(
                        f"tools/list 包含非法工具项: {item!r}",
                        server_name=self.config.name,
                    )
                schema = item.get("inputSchema") or {
                    "type": "object",
                    "properties": {},
                }
                tools.append(
                    MCPToolDefinition(
                        name=str(item["name"]),
                        description=str(item.get("description") or ""),
                        input_schema=copy.deepcopy(schema),
                        annotations=copy.deepcopy(item.get("annotations") or {}),
                    )
                )
            next_cursor = result.get("nextCursor")
            if not next_cursor or str(next_cursor) in seen_cursors:
                break
            seen_cursors.add(str(next_cursor))
            cursor = str(next_cursor)
        return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> MCPCallResult:
        """调用远端工具；中段断连直接抛可重试 MCPConnectionError，由上层按风险与回执决定重试。"""
        result = await self._send_rpc(
            "tools/call",
            {
                "name": name,
                "arguments": dict(arguments or {}),
            },
            timeout=timeout,
            auto_reconnect_before=True,
            retry_after_midflight_disconnect=False,
        )
        content = result.get("content")
        if content is None:
            content = []
        if not isinstance(content, list):
            raise MCPProtocolError(
                "tools/call 返回的 content 必须是列表",
                server_name=self.config.name,
            )
        return MCPCallResult(
            content=copy.deepcopy(content),
            is_error=bool(result.get("isError", False)),
            structured_content=copy.deepcopy(result.get("structuredContent")),
        )

    async def list_resources(self) -> list[MCPResourceDefinition]:
        """列举远端只读资源列表（支持分页与只读断连重连）。"""
        resources: list[MCPResourceDefinition] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = {"cursor": cursor} if cursor else {}
            result = await self._send_rpc(
                "resources/list",
                params,
                auto_reconnect_before=True,
                retry_after_midflight_disconnect=True,
            )
            raw_items = result.get("resources")
            if not isinstance(raw_items, list):
                raise MCPProtocolError(
                    "resources/list 返回的 resources 字段必须是列表",
                    server_name=self.config.name,
                )
            for item in raw_items:
                if not isinstance(item, dict) or not item.get("uri"):
                    raise MCPProtocolError(
                        f"resources/list 包含非法资源项: {item!r}",
                        server_name=self.config.name,
                    )
                resources.append(
                    MCPResourceDefinition(
                        uri=str(item["uri"]),
                        name=str(item.get("name") or item["uri"]),
                        description=str(item.get("description") or ""),
                        mime_type=str(item.get("mimeType") or "text/plain"),
                    )
                )
            next_cursor = result.get("nextCursor")
            if not next_cursor or str(next_cursor) in seen_cursors:
                break
            seen_cursors.add(str(next_cursor))
            cursor = str(next_cursor)
        return resources

    async def read_resource(self, uri: str) -> list[dict[str, Any]]:
        """读取指定 URI 的远端只读资源内容。"""
        result = await self._send_rpc(
            "resources/read",
            {"uri": uri},
            auto_reconnect_before=True,
            retry_after_midflight_disconnect=True,
        )
        contents = result.get("contents")
        if not isinstance(contents, list):
            raise MCPProtocolError(
                "resources/read 返回的 contents 必须是列表",
                server_name=self.config.name,
            )
        return copy.deepcopy(contents)

    async def close(self) -> None:
        """优雅关闭连接与底层传输（幂等）。"""
        if self.state is MCPConnectionState.CLOSED:
            return
        self.state = MCPConnectionState.CLOSED
        try:
            await self.transport.close()
        except Exception:
            logger.exception(
                "关闭 MCP 传输 %s 时出现异常",
                self.config.name,
            )
