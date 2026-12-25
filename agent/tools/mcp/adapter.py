"""MCP 动态工具发现与命名空间注册：Schema→ToolSpec、保守风险分级、异常归类与远端漂移检测。"""
from __future__ import annotations

import copy
import hashlib
import json
import keyword
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    create_model,
    model_validator,
)

from agent.observability.tracer import span
from agent.tools.base import RiskLevel, ToolContext, ToolRegistry, ToolSpec
from agent.tools.contracts import (
    ToolErrorCategory,
    ToolErrorDetail,
    ToolOutputEnvelope,
    ToolResultStatus,
)
from agent.tools.mcp.client import (
    MCPCallResult,
    MCPClient,
    MCPConnectionError,
    MCPError,
    MCPProtocolError,
    MCPToolDefinition,
    MCPToolExecutionError,
)
from agent.tools.receipts import ActionReconciler
from agent.tools.sandbox import (
    CredentialAccessError,
    CredentialError,
    CredentialProvider,
    SecretScrubber,
)

logger = logging.getLogger(__name__)

_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_RAW_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_\-:.]{1,128}$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_RESERVED_PYDANTIC_ATTRS = frozenset(dir(BaseModel)) | frozenset(
    {
        "model_config",
        "model_fields",
        "model_computed_fields",
        "model_extra",
        "model_fields_set",
        "model_post_init",
        "model_dump",
        "model_dump_json",
        "model_validate",
        "model_json_schema",
        "copy",
        "dict",
        "json",
        "schema",
    }
)
# 在未向远端发送调用前即可确认无副作用的建连类错误码
_PREFLIGHT_CONNECTION_CODES = frozenset(
    {
        "mcp_closed",
        "mcp_not_ready",
        "mcp_spawn_failed",
        "mcp_connect_failed",
        "mcp_connect_timeout",
        "mcp_missing_dependency",
    }
)


class MCPAdapterError(MCPError):
    """MCP 工具适配与注册层异常基类。"""

    default_code = "mcp_adapter_error"
    default_retryable = False


class MCPNamespaceConflictError(MCPAdapterError, ValueError):
    """命名空间或同名工具冲突时抛出（拒绝静默覆盖其他来源工具）。"""

    default_code = "mcp_namespace_conflict"
    default_retryable = False


class MCPSchemaError(MCPAdapterError, ValueError):
    """远端 MCP 工具的 JSON Schema 非法或无法严格编码时抛出。"""

    default_code = "mcp_invalid_schema"
    default_retryable = False


class MCPDriftKind(str, Enum):
    """远端工具 Schema 漂移类型。"""

    ADDED = "added"
    REMOVED = "removed"
    CHANGED = "changed"


class MCPDriftPolicy(str, Enum):
    """检测到远端工具 Schema 漂移时的处置策略。"""

    RECORD_AND_UPDATE = "record_and_update"  # 记录漂移并同步更新注册表
    DETECT_ONLY = "detect_only"              # 仅上报漂移，不修改已注册 ToolSpec
    FAIL_CLOSED = "fail_closed"              # 抛出 MCPSchemaDriftError 阻断更新


@dataclass(frozen=True)
class MCPToolOverride:
    """本机运维人员对单个 MCP 工具的显式治理覆盖（优先级高于远端声明）。"""

    risk_level: RiskLevel | None = None
    supports_idempotency: bool | None = None
    timeout: float | None = None
    output_model: type[BaseModel] | None = None
    required_roles: frozenset[str] = field(default_factory=frozenset)
    required_permissions: frozenset[str] = field(default_factory=frozenset)
    reconciler: ActionReconciler | None = None
    idempotency_key_param: str | None = None
    credential_bindings: dict[str, str] = field(default_factory=dict)
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.risk_level is not None and not isinstance(
            self.risk_level,
            RiskLevel,
        ):
            object.__setattr__(
                self,
                "risk_level",
                RiskLevel(self.risk_level),
            )
        if self.supports_idempotency is not None and not isinstance(
            self.supports_idempotency,
            bool,
        ):
            raise ValueError("supports_idempotency 必须是 bool 或 None")
        if self.timeout is not None:
            if (
                isinstance(self.timeout, bool)
                or not isinstance(self.timeout, (int, float))
                or float(self.timeout) <= 0
            ):
                raise ValueError("timeout 必须是正数或 None")
            object.__setattr__(self, "timeout", float(self.timeout))
        if self.output_model is not None and not (
            isinstance(self.output_model, type)
            and issubclass(self.output_model, BaseModel)
        ):
            raise TypeError("output_model 必须是 Pydantic BaseModel 子类或 None")
        object.__setattr__(
            self,
            "required_roles",
            frozenset(
                str(r).strip()
                for r in self.required_roles
                if str(r).strip()
            ),
        )
        object.__setattr__(
            self,
            "required_permissions",
            frozenset(
                str(p).strip()
                for p in self.required_permissions
                if str(p).strip()
            ),
        )
        if self.idempotency_key_param is not None:
            cleaned = self.idempotency_key_param.strip()
            if not cleaned:
                raise ValueError("idempotency_key_param 不能为空白字符串")
            object.__setattr__(self, "idempotency_key_param", cleaned)
        cleaned_creds: dict[str, str] = {}
        for param_name, cred_name in dict(self.credential_bindings).items():
            p = str(param_name).strip()
            c = str(cred_name).strip()
            if not p or not c:
                raise ValueError("credential_bindings 的参数名与凭证名均不能为空")
            cleaned_creds[p] = c
        object.__setattr__(self, "credential_bindings", cleaned_creds)


@dataclass(frozen=True)
class MCPToolSnapshot:
    """单条已发现 MCP 工具的不可变契约快照（含 Schema 指纹与治理来源）。"""

    server_name: str
    namespace: str
    raw_name: str
    qualified_name: str
    schema_hash: str
    input_schema_hash: str
    description_hash: str
    annotations_hash: str
    risk_level: RiskLevel
    risk_source: str
    supports_idempotency: bool
    definition: MCPToolDefinition
    discovered_at: float = field(default_factory=time.time)

    def to_record(self) -> dict[str, Any]:
        return {
            "server_name": self.server_name,
            "namespace": self.namespace,
            "raw_name": self.raw_name,
            "qualified_name": self.qualified_name,
            "schema_hash": self.schema_hash,
            "input_schema_hash": self.input_schema_hash,
            "description_hash": self.description_hash,
            "annotations_hash": self.annotations_hash,
            "risk_level": self.risk_level.value,
            "risk_source": self.risk_source,
            "supports_idempotency": self.supports_idempotency,
            "discovered_at": self.discovered_at,
        }


@dataclass(frozen=True)
class MCPToolDriftItem:
    """单条工具的远端 Schema 漂移记录。"""

    server_name: str
    raw_name: str
    qualified_name: str
    kind: MCPDriftKind
    previous_hash: str | None = None
    current_hash: str | None = None
    changed_fields: tuple[str, ...] = ()

    def to_record(self) -> dict[str, Any]:
        return {
            "server_name": self.server_name,
            "raw_name": self.raw_name,
            "qualified_name": self.qualified_name,
            "kind": self.kind.value,
            "previous_hash": self.previous_hash,
            "current_hash": self.current_hash,
            "changed_fields": list(self.changed_fields),
        }


@dataclass(frozen=True)
class MCPDriftReport:
    """单个 MCP Server 的一次远端工具契约漂移检测报告。"""

    server_name: str
    items: tuple[MCPToolDriftItem, ...] = ()
    checked_at: float = field(default_factory=time.time)

    @property
    def has_drift(self) -> bool:
        return bool(self.items)

    @property
    def added(self) -> list[MCPToolDriftItem]:
        return [i for i in self.items if i.kind is MCPDriftKind.ADDED]

    @property
    def removed(self) -> list[MCPToolDriftItem]:
        return [i for i in self.items if i.kind is MCPDriftKind.REMOVED]

    @property
    def changed(self) -> list[MCPToolDriftItem]:
        return [i for i in self.items if i.kind is MCPDriftKind.CHANGED]

    def to_record(self) -> dict[str, Any]:
        return {
            "server_name": self.server_name,
            "has_drift": self.has_drift,
            "checked_at": self.checked_at,
            "added": [i.qualified_name for i in self.added],
            "removed": [i.qualified_name for i in self.removed],
            "changed": [i.qualified_name for i in self.changed],
            "items": [i.to_record() for i in self.items],
        }


class MCPSchemaDriftError(MCPAdapterError):
    """FAIL_CLOSED 模式下检测到远端工具 Schema 漂移时抛出。"""

    default_code = "mcp_schema_drift"
    default_retryable = False

    def __init__(
        self,
        report: MCPDriftReport,
        message: str | None = None,
    ) -> None:
        self.report = report
        summary = ", ".join(
            f"{item.qualified_name}({item.kind.value})"
            for item in report.items
        )
        super().__init__(
            message
            or f"检测到 MCP 服务 {report.server_name} 远端工具 Schema 漂移: {summary}",
            code=self.default_code,
            retryable=False,
            server_name=report.server_name,
            details=report.to_record(),
        )


@dataclass(frozen=True)
class MCPDiscoveryResult:
    """一次发现并注册/刷新 MCP 工具的结构化结果。"""

    server_name: str
    namespace: str
    registered: tuple[str, ...]
    updated: tuple[str, ...]
    removed: tuple[str, ...]
    snapshots: dict[str, MCPToolSnapshot]
    drift: MCPDriftReport

    def to_record(self) -> dict[str, Any]:
        return {
            "server_name": self.server_name,
            "namespace": self.namespace,
            "registered": list(self.registered),
            "updated": list(self.updated),
            "removed": list(self.removed),
            "schema_hashes": {
                qname: snap.schema_hash
                for qname, snap in self.snapshots.items()
            },
            "drift": self.drift.to_record(),
        }


def format_namespaced_tool_name(
    server_name: str,
    tool_name: str,
    *,
    separator: str = ".",
) -> str:
    """生成带命名空间前缀的唯一工具名（默认 <server>.<tool>）。"""
    if not isinstance(server_name, str) or not _NAMESPACE_RE.match(
        server_name.strip()
    ):
        raise MCPAdapterError(
            "MCP 命名空间只允许字母、数字、下划线和短横线，长度 1~64",
            code="invalid_namespace",
        )
    if not isinstance(tool_name, str) or not _RAW_TOOL_NAME_RE.match(
        tool_name.strip()
    ):
        raise MCPAdapterError(
            f"MCP 工具名非法: {tool_name!r}",
            code="invalid_tool_name",
            server_name=server_name.strip(),
        )
    if not isinstance(separator, str) or not separator or any(
        ch.isspace() for ch in separator
    ):
        raise ValueError("separator 必须是非空且不含空白字符的字符串")
    return f"{server_name.strip()}{separator}{tool_name.strip()}"


def split_namespaced_tool_name(
    qualified_name: str,
    *,
    separator: str = ".",
) -> tuple[str, str]:
    """拆分 <server>.<tool> 为 (server, tool)。"""
    if not isinstance(qualified_name, str) or separator not in qualified_name:
        raise ValueError(
            f"工具名 {qualified_name!r} 不包含命名空间分隔符 {separator!r}"
        )
    server, raw_tool = qualified_name.split(separator, 1)
    if not server or not raw_tool:
        raise ValueError(f"非法命名空间工具名: {qualified_name!r}")
    return server, raw_tool


def _canonical_json_hash(
    value: Any,
    *,
    prefix: str = "mcp_",
    field_name: str = "schema",
    server_name: str = "",
) -> str:
    try:
        canonical = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise MCPSchemaError(
            f"{field_name} 包含无法严格 JSON 编码的值: {exc}",
            server_name=server_name,
        ) from exc
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}{digest}"


def compute_tool_schema_hash(
    definition: MCPToolDefinition,
    *,
    server_name: str = "",
) -> str:
    """对 MCP 工具的完整契约（名称、描述、入参 Schema、注解）计算确定性指纹。"""
    payload = {
        "name": definition.name.strip(),
        "description": definition.description.strip(),
        "input_schema": definition.input_schema,
        "annotations": definition.annotations,
    }
    return _canonical_json_hash(
        payload,
        prefix="mcp_",
        field_name=f"tool:{definition.name}",
        server_name=server_name,
    )


def _compute_component_hashes(
    definition: MCPToolDefinition,
    *,
    server_name: str = "",
) -> tuple[str, str, str, str]:
    full_hash = compute_tool_schema_hash(
        definition,
        server_name=server_name,
    )
    input_hash = _canonical_json_hash(
        definition.input_schema,
        prefix="in_",
        field_name=f"tool:{definition.name}.input_schema",
        server_name=server_name,
    )
    desc_hash = _canonical_json_hash(
        definition.description.strip(),
        prefix="desc_",
        field_name=f"tool:{definition.name}.description",
        server_name=server_name,
    )
    ann_hash = _canonical_json_hash(
        definition.annotations,
        prefix="ann_",
        field_name=f"tool:{definition.name}.annotations",
        server_name=server_name,
    )
    return full_hash, input_hash, desc_hash, ann_hash


def _safe_python_field_name(
    prop_name: str,
    used: set[str],
    index: int,
) -> tuple[str, bool]:
    """返回 (合法 Python 字段名, 是否需要使用 Pydantic alias)。"""
    if (
        _SAFE_IDENT_RE.match(prop_name)
        and not keyword.iskeyword(prop_name)
        and prop_name not in _RESERVED_PYDANTIC_ATTRS
        and prop_name not in used
    ):
        used.add(prop_name)
        return prop_name, False

    sanitized = re.sub(r"[^A-Za-z0-9_]", "_", prop_name).lstrip("_")
    if not sanitized or not sanitized[0].isalpha():
        sanitized = f"f_{sanitized}" if sanitized else f"f_{index}"
    candidate = f"p_{index}_{sanitized}"
    suffix = 1
    while (
        candidate in used
        or keyword.iskeyword(candidate)
        or candidate in _RESERVED_PYDANTIC_ATTRS
    ):
        candidate = f"p_{index}_{sanitized}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate, True


def _resolve_json_ref(
    ref: str,
    root_schema: dict[str, Any],
    *,
    server_name: str = "",
) -> dict[str, Any]:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise MCPSchemaError(
            f"仅支持文档内本地 JSON Pointer $ref，收到: {ref!r}",
            server_name=server_name,
        )
    node: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise MCPSchemaError(
                f"无法解析 $ref 引用: {ref!r}",
                server_name=server_name,
            )
        node = node[part]
    if not isinstance(node, dict):
        raise MCPSchemaError(
            f"$ref {ref!r} 指向的目标不是 Schema 对象",
            server_name=server_name,
        )
    return node


def _schema_allows_null(
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> bool:
    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref = schema["$ref"]
        if ref in seen_refs:
            return False
        target = _resolve_json_ref(ref, root_schema)
        return _schema_allows_null(
            target,
            root_schema,
            seen_refs | {ref},
        )
    raw_type = schema.get("type")
    if raw_type == "null":
        return True
    if isinstance(raw_type, list) and "null" in raw_type:
        return True
    if "const" in schema and schema["const"] is None:
        return True
    if "enum" in schema and isinstance(schema["enum"], list):
        if any(v is None for v in schema["enum"]):
            return True
    for key in ("anyOf", "oneOf"):
        variants = schema.get(key)
        if isinstance(variants, list):
            for variant in variants:
                if isinstance(variant, dict) and _schema_allows_null(
                    variant,
                    root_schema,
                    seen_refs,
                ):
                    return True
    return False


class _MCPArgsBase(BaseModel):
    """MCP 动态入参校验基类：禁止非空可选字段显式传 null，且导出时省略未传的可选字段。"""

    model_config = ConfigDict(extra="forbid")

    _non_nullable_optional_keys: ClassVar[frozenset[str]] = frozenset()
    _omittable_optional_fields: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_null_for_non_nullable(cls, data: Any) -> Any:
        if isinstance(data, dict) and cls._non_nullable_optional_keys:
            for key in cls._non_nullable_optional_keys:
                if key in data and data[key] is None:
                    raise ValueError(f"参数 '{key}' 不允许为 null")
        return data

    def model_dump(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.setdefault("by_alias", True)
        omitted = {
            fname
            for fname in type(self)._omittable_optional_fields
            if fname not in self.model_fields_set
        }
        if omitted:
            existing_exclude = kwargs.get("exclude")
            if existing_exclude is None:
                kwargs["exclude"] = omitted
            elif isinstance(existing_exclude, set):
                kwargs["exclude"] = existing_exclude | omitted
            elif isinstance(existing_exclude, (list, tuple, frozenset)):
                kwargs["exclude"] = set(existing_exclude) | omitted
        return super().model_dump(*args, **kwargs)


def _json_schema_to_python_type(
    schema: dict[str, Any],
    *,
    root_schema: dict[str, Any],
    name_hint: str,
    server_name: str = "",
    seen_refs: frozenset[str] = frozenset(),
) -> Any:
    if not isinstance(schema, dict):
        raise MCPSchemaError(
            f"Schema 节点 {name_hint} 必须是字典对象",
            server_name=server_name,
        )
    if "$ref" in schema:
        ref = schema["$ref"]
        if ref in seen_refs:
            return Any
        target = _resolve_json_ref(
            ref,
            root_schema,
            server_name=server_name,
        )
        return _json_schema_to_python_type(
            target,
            root_schema=root_schema,
            name_hint=name_hint,
            server_name=server_name,
            seen_refs=seen_refs | {ref},
        )

    if "const" in schema:
        const_val = schema["const"]
        if isinstance(const_val, (str, int, bool, type(None))):
            return Literal[const_val]  # type: ignore[valid-type]
        return Any

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not enum_vals:
            raise MCPSchemaError(
                f"字段 {name_hint} 的 enum 必须是非空列表",
                server_name=server_name,
            )
        if all(
            isinstance(v, (str, int, bool, type(None)))
            and not (isinstance(v, float))
            for v in enum_vals
        ):
            return Literal[tuple(enum_vals)]  # type: ignore[valid-type]
        return Any

    for combo_key in ("anyOf", "oneOf"):
        variants = schema.get(combo_key)
        if isinstance(variants, list) and variants:
            sub_types = tuple(
                _json_schema_to_python_type(
                    v,
                    root_schema=root_schema,
                    name_hint=f"{name_hint}_{idx}",
                    server_name=server_name,
                    seen_refs=seen_refs,
                )
                for idx, v in enumerate(variants)
            )
            return Union[sub_types]  # type: ignore[valid-type]

    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        if not raw_type:
            return Any
        sub_types = []
        for idx, sub_t in enumerate(raw_type):
            sub_schema = dict(schema)
            sub_schema["type"] = sub_t
            sub_types.append(
                _json_schema_to_python_type(
                    sub_schema,
                    root_schema=root_schema,
                    name_hint=f"{name_hint}_{idx}",
                    server_name=server_name,
                    seen_refs=seen_refs,
                )
            )
        return Union[tuple(sub_types)]  # type: ignore[valid-type]

    if raw_type is None:
        if "properties" in schema:
            raw_type = "object"
        elif "items" in schema:
            raw_type = "array"
        else:
            return Any

    if raw_type == "string":
        return StrictStr
    if raw_type == "integer":
        return StrictInt
    if raw_type == "number":
        return Union[StrictInt, StrictFloat]
    if raw_type == "boolean":
        return StrictBool
    if raw_type == "null":
        return type(None)
    if raw_type == "array":
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            item_type = _json_schema_to_python_type(
                items_schema,
                root_schema=root_schema,
                name_hint=f"{name_hint}_item",
                server_name=server_name,
                seen_refs=seen_refs,
            )
            return list[item_type]  # type: ignore[valid-type]
        return list[Any]
    if raw_type == "object":
        props = schema.get("properties")
        if isinstance(props, dict) and props:
            return _build_object_model(
                model_name=f"{name_hint}_Obj",
                object_schema=schema,
                root_schema=root_schema,
                server_name=server_name,
                seen_refs=seen_refs,
                default_forbid_extra=False,
            )
        add_props = schema.get("additionalProperties")
        if isinstance(add_props, dict):
            val_type = _json_schema_to_python_type(
                add_props,
                root_schema=root_schema,
                name_hint=f"{name_hint}_val",
                server_name=server_name,
                seen_refs=seen_refs,
            )
            return dict[str, val_type]  # type: ignore[valid-type]
        return dict[str, Any]

    raise MCPSchemaError(
        f"字段 {name_hint} 包含不支持的 JSON Schema type: {raw_type!r}",
        server_name=server_name,
    )


def _extract_field_kwargs(
    prop_schema: dict[str, Any],
    *,
    effective_type: Any,
    alias: str | None,
    has_default: bool,
    default_value: Any,
    is_required: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if alias is not None:
        kwargs["alias"] = alias
    desc = prop_schema.get("description")
    if isinstance(desc, str) and desc.strip():
        kwargs["description"] = desc.strip()

    raw_type = prop_schema.get("type")
    if isinstance(raw_type, list):
        non_null_types = [t for t in raw_type if t != "null"]
        primary_type = non_null_types[0] if len(non_null_types) == 1 else None
    else:
        primary_type = raw_type

    if primary_type == "string":
        if isinstance(prop_schema.get("minLength"), int):
            kwargs["min_length"] = prop_schema["minLength"]
        if isinstance(prop_schema.get("maxLength"), int):
            kwargs["max_length"] = prop_schema["maxLength"]
        if isinstance(prop_schema.get("pattern"), str):
            kwargs["pattern"] = prop_schema["pattern"]
    elif primary_type in ("integer", "number"):
        if isinstance(prop_schema.get("minimum"), (int, float)) and not isinstance(
            prop_schema.get("minimum"),
            bool,
        ):
            kwargs["ge"] = prop_schema["minimum"]
        if isinstance(
            prop_schema.get("exclusiveMinimum"),
            (int, float),
        ) and not isinstance(prop_schema.get("exclusiveMinimum"), bool):
            kwargs["gt"] = prop_schema["exclusiveMinimum"]
        if isinstance(prop_schema.get("maximum"), (int, float)) and not isinstance(
            prop_schema.get("maximum"),
            bool,
        ):
            kwargs["le"] = prop_schema["maximum"]
        if isinstance(
            prop_schema.get("exclusiveMaximum"),
            (int, float),
        ) and not isinstance(prop_schema.get("exclusiveMaximum"), bool):
            kwargs["lt"] = prop_schema["exclusiveMaximum"]
        if primary_type == "number":
            kwargs["allow_inf_nan"] = False
    elif primary_type == "array":
        if isinstance(prop_schema.get("minItems"), int):
            kwargs["min_length"] = prop_schema["minItems"]
        if isinstance(prop_schema.get("maxItems"), int):
            kwargs["max_length"] = prop_schema["maxItems"]

    if is_required:
        kwargs["default"] = ...
    elif has_default:
        if isinstance(default_value, (dict, list, set)):
            snapshot = copy.deepcopy(default_value)
            kwargs["default_factory"] = lambda v=snapshot: copy.deepcopy(v)
        else:
            kwargs["default"] = default_value
    else:
        kwargs["default"] = None
    return kwargs


def _build_object_model(
    *,
    model_name: str,
    object_schema: dict[str, Any],
    root_schema: dict[str, Any],
    server_name: str = "",
    seen_refs: frozenset[str] = frozenset(),
    default_forbid_extra: bool = True,
) -> type[BaseModel]:
    if not isinstance(object_schema, dict):
        raise MCPSchemaError(
            f"模型 {model_name} 的 Schema 必须是对象",
            server_name=server_name,
        )
    raw_type = object_schema.get("type", "object")
    if raw_type != "object":
        raise MCPSchemaError(
            f"MCP 工具入参根 Schema 的 type 必须为 'object'，收到: {raw_type!r}",
            server_name=server_name,
        )
    properties = object_schema.get("properties")
    if properties is None:
        properties = {}
    if not isinstance(properties, dict):
        raise MCPSchemaError(
            f"模型 {model_name} 的 properties 必须是对象",
            server_name=server_name,
        )
    required_raw = object_schema.get("required") or []
    if not isinstance(required_raw, list) or not all(
        isinstance(k, str) for k in required_raw
    ):
        raise MCPSchemaError(
            f"模型 {model_name} 的 required 必须是字符串列表",
            server_name=server_name,
        )
    required_set = set(required_raw)

    add_props = object_schema.get("additionalProperties")
    if add_props is False:
        extra_mode = "forbid"
    elif add_props is True or isinstance(add_props, dict):
        extra_mode = "allow"
    else:
        extra_mode = "forbid" if default_forbid_extra else "allow"

    used_names: set[str] = set()
    field_defs: dict[str, Any] = {}
    non_nullable_optional_keys: set[str] = set()
    omittable_optional_fields: set[str] = set()

    for idx, (prop_name, prop_schema) in enumerate(properties.items()):
        if not isinstance(prop_schema, dict):
            raise MCPSchemaError(
                f"属性 {prop_name!r} 的 Schema 必须是对象",
                server_name=server_name,
            )
        py_name, needs_alias = _safe_python_field_name(
            prop_name,
            used_names,
            idx,
        )
        base_type = _json_schema_to_python_type(
            prop_schema,
            root_schema=root_schema,
            name_hint=f"{model_name}_{py_name}",
            server_name=server_name,
            seen_refs=seen_refs,
        )
        is_required = prop_name in required_set
        has_default = "default" in prop_schema
        allows_null = _schema_allows_null(
            prop_schema,
            root_schema,
            seen_refs,
        )

        effective_type = base_type
        if not is_required and not has_default:
            omittable_optional_fields.add(py_name)
            if not allows_null:
                non_nullable_optional_keys.add(prop_name)
                if effective_type is not Any:
                    effective_type = Union[effective_type, None]

        f_kwargs = _extract_field_kwargs(
            prop_schema,
            effective_type=effective_type,
            alias=prop_name if needs_alias else None,
            has_default=has_default,
            default_value=prop_schema.get("default"),
            is_required=is_required,
        )
        field_defs[py_name] = (effective_type, Field(**f_kwargs))

    for extra_idx, req_name in enumerate(required_raw, start=len(properties)):
        if req_name in properties:
            continue
        py_name, needs_alias = _safe_python_field_name(
            req_name,
            used_names,
            extra_idx,
        )
        f_kwargs: dict[str, Any] = {"default": ...}
        if needs_alias:
            f_kwargs["alias"] = req_name
        field_defs[py_name] = (Any, Field(**f_kwargs))

    safe_model_name = re.sub(r"[^A-Za-z0-9_]", "_", model_name)
    if not safe_model_name or not safe_model_name[0].isalpha():
        safe_model_name = f"MCP_{safe_model_name}"

    base_cls = type(
        f"_{safe_model_name}_Base",
        (_MCPArgsBase,),
        {
            "model_config": ConfigDict(extra=extra_mode),
            "_non_nullable_optional_keys": frozenset(non_nullable_optional_keys),
            "_omittable_optional_fields": frozenset(omittable_optional_fields),
        },
    )
    return create_model(
        safe_model_name,
        __base__=base_cls,
        **field_defs,
    )


def build_args_model_from_json_schema(
    model_name: str,
    input_schema: dict[str, Any],
    *,
    server_name: str = "",
) -> type[BaseModel]:
    """将远端 MCP inputSchema（JSON Schema）编译为严格校验的 Pydantic BaseModel。"""
    if not isinstance(input_schema, dict):
        raise MCPSchemaError(
            "MCP inputSchema 必须是 JSON 对象",
            server_name=server_name,
        )
    # 先校验整体可严格 JSON 编码，防止 NaN / 非法对象混入契约
    _canonical_json_hash(
        input_schema,
        prefix="chk_",
        field_name=f"{model_name}.input_schema",
        server_name=server_name,
    )
    normalized = copy.deepcopy(input_schema)
    normalized.setdefault("type", "object")
    normalized.setdefault("properties", {})
    return _build_object_model(
        model_name=model_name,
        object_schema=normalized,
        root_schema=normalized,
        server_name=server_name,
        default_forbid_extra=True,
    )


def resolve_mcp_tool_governance(
    definition: MCPToolDefinition,
    *,
    default_risk_level: RiskLevel = RiskLevel.HIGH_RISK,
    trust_remote_annotations: bool = False,
    override: MCPToolOverride | None = None,
) -> tuple[RiskLevel, str, bool]:
    """按保守安全原则解析工具风险等级与幂等性标记。

    规则：
    1. 严禁默认把未声明风险的外部 MCP 工具标为 READ_ONLY；
    2. 本机 MCPToolOverride 优先级最高；
    3. 远端 annotations 仅在 trust_remote_annotations=True 时才允许下调风险或声明幂等，
       但 destructiveHint=True 无论是否信任远端都会把默认 WRITE 升级为 HIGH_RISK；
    4. 未显式声明幂等性的 WRITE/HIGH_RISK 工具强制 supports_idempotency=False。
    """
    if default_risk_level is RiskLevel.READ_ONLY:
        raise ValueError("外部 MCP 工具的 default_risk_level 严禁设为 READ_ONLY")

    annotations = definition.annotations if isinstance(definition.annotations, dict) else {}
    read_only_hint = annotations.get("readOnlyHint")
    destructive_hint = annotations.get("destructiveHint")
    idempotent_hint = annotations.get("idempotentHint")

    if override is not None and override.risk_level is not None:
        risk_level = override.risk_level
        risk_source = "local_override"
    elif destructive_hint is True:
        risk_level = RiskLevel.HIGH_RISK
        risk_source = "remote_destructive_hint"
    elif trust_remote_annotations:
        if read_only_hint is True and destructive_hint is not True:
            risk_level = RiskLevel.READ_ONLY
            risk_source = "remote_annotation"
        elif read_only_hint is False and destructive_hint is False:
            risk_level = RiskLevel.WRITE
            risk_source = "remote_annotation"
        else:
            risk_level = default_risk_level
            risk_source = "default_conservative"
    else:
        risk_level = default_risk_level
        risk_source = "default_conservative"

    if override is not None and override.supports_idempotency is not None:
        supports_idempotency = override.supports_idempotency
    elif risk_level is RiskLevel.READ_ONLY:
        supports_idempotency = bool(idempotent_hint is True)
    elif trust_remote_annotations and idempotent_hint is True:
        supports_idempotency = True
    else:
        supports_idempotency = False

    return risk_level, risk_source, supports_idempotency


def classify_mcp_exception(
    exc: MCPError,
    *,
    risk_level: RiskLevel,
    server_name: str,
    raw_tool_name: str,
) -> ToolOutputEnvelope | None:
    """将 MCP 协议/执行/连接异常归类为标准 ToolErrorCategory 信封。

    返回 None 表示应把异常原样抛给 ToolExecutor（如只读工具遇到 MCPConnectionError，
    以便复用阶段 15.4 RetryPolicy 有限重试并最终落 TRANSIENT）。
    """
    base_details: dict[str, Any] = {
        "mcp_server": server_name,
        "mcp_tool": raw_tool_name,
        "mcp_code": exc.code,
    }
    if exc.details:
        base_details["remote_details"] = copy.deepcopy(exc.details)

    if isinstance(exc, MCPConnectionError):
        if risk_level is RiskLevel.READ_ONLY and exc.retryable:
            # 交还给 ToolExecutor 走 RetryPolicy 只读重试与 TRANSIENT 归类
            return None
        if exc.code in _PREFLIGHT_CONNECTION_CODES:
            category = (
                ToolErrorCategory.TRANSIENT
                if exc.retryable
                else ToolErrorCategory.EXECUTION_ERROR
            )
            err = ToolErrorDetail(
                category=category,
                code=exc.code,
                message=f"MCP 服务 '{server_name}' 调用前不可用: {exc}",
                retryable=False,
                details=base_details,
            )
            return ToolOutputEnvelope(
                status=ToolResultStatus.FAILED,
                text=f"[MCP 连接不可用] {err.message}",
                error=err,
            )
        # 副作用工具在发送或等待响应中段超时/断连/5xx：远端状态未知，严禁盲目重试
        err = ToolErrorDetail(
            category=ToolErrorCategory.STATE_UNKNOWN,
            code="mcp_state_unknown",
            message=(
                f"MCP 副作用工具 '{server_name}.{raw_tool_name}' 调用中途异常({exc.code})，"
                f"远端是否已生效未知，需核对后再决定后续动作: {exc}"
            ),
            retryable=False,
            details=base_details,
        )
        return ToolOutputEnvelope(
            status=ToolResultStatus.UNKNOWN,
            text=f"[MCP 状态未知] {err.message}",
            error=err,
            needs_verification=True,
        )

    if isinstance(exc, MCPProtocolError):
        code = exc.code
        if code in ("jsonrpc_-32602", "http_400", "http_422"):
            err = ToolErrorDetail(
                category=ToolErrorCategory.INVALID_ARGUMENTS,
                code="mcp_invalid_arguments",
                message=f"MCP 远端拒绝参数({code}): {exc}",
                retryable=False,
                details=base_details,
            )
            return ToolOutputEnvelope(
                status=ToolResultStatus.FAILED,
                text=f"[远端参数校验失败] {err.message}",
                error=err,
            )
        if code in ("http_401", "http_403"):
            err = ToolErrorDetail(
                category=ToolErrorCategory.UNAUTHORIZED,
                code=code,
                message=f"MCP 远端鉴权拒绝({code}): {exc}",
                retryable=False,
                details=base_details,
            )
            return ToolOutputEnvelope(
                status=ToolResultStatus.FAILED,
                text=f"[远端鉴权失败] {err.message}",
                error=err,
            )
        if code == "mcp_protocol_error":
            err = ToolErrorDetail(
                category=ToolErrorCategory.INVALID_OUTPUT,
                code="mcp_invalid_output",
                message=f"MCP 远端返回了非法协议输出: {exc}",
                retryable=False,
                details=base_details,
            )
            return ToolOutputEnvelope(
                status=ToolResultStatus.FAILED,
                text=f"[远端输出协议异常] {err.message}",
                error=err,
            )
        err = ToolErrorDetail(
            category=ToolErrorCategory.EXECUTION_ERROR,
            code=code,
            message=f"MCP 远端协议报错({code}): {exc}",
            retryable=False,
            details=base_details,
        )
        return ToolOutputEnvelope(
            status=ToolResultStatus.FAILED,
            text=f"[MCP 协议报错] {err.message}",
            error=err,
        )

    if isinstance(exc, MCPToolExecutionError):
        err = ToolErrorDetail(
            category=ToolErrorCategory.EXECUTION_ERROR,
            code=exc.code or "mcp_tool_error",
            message=str(exc),
            retryable=False,
            details=base_details,
        )
        return ToolOutputEnvelope(
            status=ToolResultStatus.FAILED,
            text=f"[MCP 工具报错] {err.message}",
            error=err,
        )

    err = ToolErrorDetail(
        category=ToolErrorCategory.EXECUTION_ERROR,
        code=exc.code,
        message=str(exc),
        retryable=False,
        details=base_details,
    )
    return ToolOutputEnvelope(
        status=ToolResultStatus.FAILED,
        text=f"[MCP 异常] {err.message}",
        error=err,
    )


def _convert_call_result_to_envelope(
    call_result: MCPCallResult,
    *,
    server_name: str,
    raw_tool_name: str,
    output_model: type[BaseModel] | None,
) -> ToolOutputEnvelope:
    """将远端 MCPCallResult 校验并转换为 ToolOutputEnvelope（异常输出归类为 INVALID_OUTPUT）。"""
    if not isinstance(call_result, MCPCallResult) or not isinstance(
        call_result.content,
        list,
    ):
        err = ToolErrorDetail(
            category=ToolErrorCategory.INVALID_OUTPUT,
            code="mcp_invalid_output",
            message=f"MCP 工具 '{server_name}.{raw_tool_name}' 返回了非法的 MCPCallResult 结构",
            retryable=False,
            details={
                "mcp_server": server_name,
                "mcp_tool": raw_tool_name,
            },
        )
        return ToolOutputEnvelope(
            status=ToolResultStatus.FAILED,
            text=f"[远端输出异常] {err.message}",
            error=err,
        )

    for idx, item in enumerate(call_result.content):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("type"), str)
            or not item["type"].strip()
        ):
            err = ToolErrorDetail(
                category=ToolErrorCategory.INVALID_OUTPUT,
                code="mcp_invalid_content_item",
                message=(
                    f"MCP 工具 '{server_name}.{raw_tool_name}' 返回的 content[{idx}] "
                    "缺少合法的 type 字段"
                ),
                retryable=False,
                details={
                    "mcp_server": server_name,
                    "mcp_tool": raw_tool_name,
                    "index": idx,
                },
            )
            return ToolOutputEnvelope(
                status=ToolResultStatus.FAILED,
                text=f"[远端输出异常] {err.message}",
                error=err,
            )

    text_body = call_result.text()

    if call_result.is_error:
        err_msg = text_body
        if not err_msg and call_result.structured_content is not None:
            try:
                err_msg = json.dumps(
                    call_result.structured_content,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            except (TypeError, ValueError):
                err_msg = str(call_result.structured_content)
        err_msg = err_msg or f"远端 MCP 工具 '{server_name}.{raw_tool_name}' 返回 isError=True"
        err = ToolErrorDetail(
            category=ToolErrorCategory.EXECUTION_ERROR,
            code="mcp_tool_error",
            message=err_msg,
            retryable=False,
            details={
                "mcp_server": server_name,
                "mcp_tool": raw_tool_name,
            },
        )
        safe_err_data = None
        if call_result.structured_content is not None:
            try:
                json.dumps(
                    call_result.structured_content,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                safe_err_data = copy.deepcopy(call_result.structured_content)
            except (TypeError, ValueError):
                safe_err_data = None
        return ToolOutputEnvelope(
            status=ToolResultStatus.FAILED,
            data=safe_err_data,
            text=f"[MCP 工具报错] {err_msg}",
            error=err,
        )

    if call_result.structured_content is not None:
        raw_data: Any = call_result.structured_content
        display_text = text_body if text_body else None
    elif output_model is not None:
        raw_data = text_body
        display_text = None
    elif text_body:
        raw_data = text_body
        display_text = text_body
    elif call_result.content:
        raw_data = {"content": copy.deepcopy(call_result.content)}
        display_text = None
    else:
        raw_data = ""
        display_text = ""

    try:
        return ToolOutputEnvelope(
            status=ToolResultStatus.SUCCEEDED,
            data=raw_data,
            text=display_text,
        )
    except (ValueError, TypeError) as exc:
        err = ToolErrorDetail(
            category=ToolErrorCategory.INVALID_OUTPUT,
            code="mcp_invalid_output",
            message=(
                f"MCP 工具 '{server_name}.{raw_tool_name}' 返回的数据无法严格 JSON 编码: {exc}"
            ),
            retryable=False,
            details={
                "mcp_server": server_name,
                "mcp_tool": raw_tool_name,
            },
        )
        return ToolOutputEnvelope(
            status=ToolResultStatus.FAILED,
            text=f"[远端输出异常] {err.message}",
            error=err,
        )


def _scrub_envelope(
    envelope: ToolOutputEnvelope,
    scrubber: SecretScrubber,
) -> ToolOutputEnvelope:
    """对 ToolOutputEnvelope 内的正文、结构化数据与错误详情执行受控凭证擦敏。"""
    scrubbed_error = None
    if envelope.error is not None:
        scrubbed_error = ToolErrorDetail(
            category=envelope.error.category,
            code=envelope.error.code,
            message=scrubber.scrub_text(envelope.error.message),
            retryable=envelope.error.retryable,
            details=scrubber.scrub_obj(envelope.error.details),
        )
    return ToolOutputEnvelope(
        status=envelope.status,
        data=scrubber.scrub_obj(envelope.data),
        text=(
            scrubber.scrub_text(envelope.text)
            if envelope.text is not None
            else None
        ),
        error=scrubbed_error,
        needs_verification=envelope.needs_verification,
    )


def _pick_context_param(input_schema: dict[str, Any]) -> str:
    props = input_schema.get("properties")
    prop_names = set(props.keys()) if isinstance(props, dict) else set()
    candidate = "__mcp_tool_context__"
    idx = 1
    while candidate in prop_names:
        candidate = f"__mcp_tool_context_{idx}__"
        idx += 1
    return candidate


class MCPToolAdapter:
    """将单个 MCPClient 发现的远端工具适配为 V2.0 ToolSpec 并安全注册进 ToolRegistry。"""

    def __init__(
        self,
        client: MCPClient,
        *,
        namespace: str | None = None,
        separator: str = ".",
        default_risk_level: RiskLevel = RiskLevel.HIGH_RISK,
        trust_remote_annotations: bool = False,
        drift_policy: MCPDriftPolicy = MCPDriftPolicy.RECORD_AND_UPDATE,
        tool_overrides: dict[str, MCPToolOverride] | None = None,
        default_required_roles: Iterable[str] | None = None,
        default_required_permissions: Iterable[str] | None = None,
        default_timeout: float | None = None,
        credential_provider: CredentialProvider | None = None,
        secret_scrubber: SecretScrubber | None = None,
    ) -> None:
        if not isinstance(default_risk_level, RiskLevel):
            default_risk_level = RiskLevel(default_risk_level)
        if default_risk_level is RiskLevel.READ_ONLY:
            raise ValueError(
                "安全边界禁止将外部 MCP 工具的 default_risk_level 设为 READ_ONLY，"
                "请使用 HIGH_RISK/WRITE 并按需通过 tool_overrides 单独授权只读工具"
            )
        if not isinstance(drift_policy, MCPDriftPolicy):
            drift_policy = MCPDriftPolicy(drift_policy)
        ns = (namespace or client.config.name).strip()
        if not _NAMESPACE_RE.match(ns):
            raise MCPAdapterError(
                "MCP 命名空间只允许字母、数字、下划线和短横线，长度 1~64",
                code="invalid_namespace",
                server_name=client.config.name,
            )
        if not isinstance(separator, str) or not separator or any(
            ch.isspace() for ch in separator
        ):
            raise ValueError("separator 必须是非空且不含空白字符的字符串")
        if default_timeout is not None and (
            isinstance(default_timeout, bool)
            or not isinstance(default_timeout, (int, float))
            or float(default_timeout) <= 0
        ):
            raise ValueError("default_timeout 必须是正数或 None")

        self.client = client
        self.namespace = ns
        self.separator = separator
        self.default_risk_level = default_risk_level
        self.trust_remote_annotations = bool(trust_remote_annotations)
        self.drift_policy = drift_policy
        self.tool_overrides: dict[str, MCPToolOverride] = dict(tool_overrides or {})
        self.default_required_roles = frozenset(
            str(r).strip()
            for r in (default_required_roles or ())
            if str(r).strip()
        )
        self.default_required_permissions = frozenset(
            str(p).strip()
            for p in (default_required_permissions or ())
            if str(p).strip()
        )
        self.default_timeout = (
            float(default_timeout)
            if default_timeout is not None
            else client.config.request_timeout
        )
        self.credential_provider = credential_provider
        self.secret_scrubber = secret_scrubber or SecretScrubber()
        self._snapshots: dict[str, MCPToolSnapshot] = {}
        self._registered_names: set[str] = set()

    @property
    def server_name(self) -> str:
        return self.client.config.name

    def _resolve_override(
        self,
        raw_name: str,
        qualified_name: str,
    ) -> MCPToolOverride | None:
        if qualified_name in self.tool_overrides:
            return self.tool_overrides[qualified_name]
        return self.tool_overrides.get(raw_name)

    def export_schema_hashes(self) -> dict[str, str]:
        """导出当前已知工具的 {qualified_name: schema_hash} 映射，用于持久化或基线比对。"""
        return {
            qname: snap.schema_hash
            for qname, snap in sorted(self._snapshots.items())
        }

    def get_snapshot(self, qualified_name: str) -> MCPToolSnapshot | None:
        return self._snapshots.get(qualified_name)

    def list_snapshots(self) -> list[MCPToolSnapshot]:
        return [self._snapshots[k] for k in sorted(self._snapshots)]

    async def discover(self) -> list[MCPToolDefinition]:
        """调用远端 tools/list 并校验工具名唯一性。"""
        definitions = await self.client.list_tools()
        seen_raw: set[str] = set()
        validated: list[MCPToolDefinition] = []
        for item in definitions:
            raw_name = item.name.strip()
            format_namespaced_tool_name(
                self.namespace,
                raw_name,
                separator=self.separator,
            )
            if raw_name in seen_raw:
                raise MCPNamespaceConflictError(
                    f"MCP 服务 {self.server_name} 在 tools/list 中返回了重复工具名: {raw_name!r}",
                    server_name=self.server_name,
                )
            seen_raw.add(raw_name)
            validated.append(item)
        return validated

    def build_tool_spec(
        self,
        definition: MCPToolDefinition,
    ) -> tuple[ToolSpec, MCPToolSnapshot]:
        """将单条 MCPToolDefinition 转为 V2.0 ToolSpec 与不可变契约快照。"""
        raw_name = definition.name.strip()
        qualified_name = format_namespaced_tool_name(
            self.namespace,
            raw_name,
            separator=self.separator,
        )
        override = self._resolve_override(
            raw_name,
            qualified_name,
        )
        full_hash, input_hash, desc_hash, ann_hash = _compute_component_hashes(
            definition,
            server_name=self.server_name,
        )
        credential_bindings: dict[str, str] = (
            dict(override.credential_bindings) if override is not None else {}
        )
        if credential_bindings and self.credential_provider is None:
            raise MCPAdapterError(
                f"工具 '{qualified_name}' 配置了 credential_bindings，但未绑定 CredentialProvider",
                code="missing_credential_provider",
                server_name=self.server_name,
            )

        # 受控凭证参数必须从面向大模型的 Schema 中剥离，防止凭证进入 Prompt / 工具参数历史
        llm_input_schema = copy.deepcopy(definition.input_schema)
        if credential_bindings:
            props = llm_input_schema.get("properties")
            if isinstance(props, dict):
                for param_name in credential_bindings:
                    props.pop(param_name, None)
            req = llm_input_schema.get("required")
            if isinstance(req, list):
                llm_input_schema["required"] = [
                    r for r in req if r not in credential_bindings
                ]

        args_model = build_args_model_from_json_schema(
            model_name=f"{self.namespace}_{raw_name}_Args",
            input_schema=llm_input_schema,
            server_name=self.server_name,
        )
        risk_level, risk_source, supports_idempotency = resolve_mcp_tool_governance(
            definition,
            default_risk_level=self.default_risk_level,
            trust_remote_annotations=self.trust_remote_annotations,
            override=override,
        )
        required_roles = set(self.default_required_roles)
        required_permissions = set(self.default_required_permissions)
        timeout = self.default_timeout
        output_model: type[BaseModel] | None = None
        reconciler: ActionReconciler | None = None
        idempotency_key_param: str | None = None

        if override is not None:
            required_roles |= set(override.required_roles)
            required_permissions |= set(override.required_permissions)
            if override.timeout is not None:
                timeout = override.timeout
            output_model = override.output_model
            reconciler = override.reconciler
            idempotency_key_param = override.idempotency_key_param

        context_param = _pick_context_param(llm_input_schema)
        description = (
            definition.description.strip()
            or f"MCP 远端工具 {qualified_name}"
        )

        # 闭包绑定当前版本契约，确保调用期使用确定性的超时、风险分级与异常归类
        client_ref = self.client
        server_name = self.server_name
        cred_provider = self.credential_provider
        adapter_scrubber = self.secret_scrubber

        async def _mcp_tool_wrapper(**kwargs: Any) -> ToolOutputEnvelope:
            ctx = kwargs.pop(context_param, None)
            call_args = dict(kwargs)
            call_scrubber = SecretScrubber(adapter_scrubber._snapshot_sorted())
            if (
                idempotency_key_param is not None
                and isinstance(ctx, ToolContext)
                and ctx.action_key
                and idempotency_key_param not in call_args
            ):
                call_args[idempotency_key_param] = ctx.action_key

            if credential_bindings:
                assert cred_provider is not None
                try:
                    for param_name, cred_name in credential_bindings.items():
                        secret = cred_provider.resolve(
                            cred_name,
                            server_name=server_name,
                            tool_name=qualified_name,
                            ctx=ctx if isinstance(ctx, ToolContext) else None,
                        )
                        call_scrubber.register(secret)
                        call_args[param_name] = secret.reveal()
                except CredentialError as exc:
                    category = (
                        ToolErrorCategory.UNAUTHORIZED
                        if isinstance(exc, CredentialAccessError)
                        else ToolErrorCategory.EXECUTION_ERROR
                    )
                    err = ToolErrorDetail(
                        category=category,
                        code=exc.code,
                        message=str(exc),
                        retryable=False,
                        details={
                            "mcp_server": server_name,
                            "mcp_tool": raw_name,
                            "credential_name": exc.credential_name,
                        },
                    )
                    return ToolOutputEnvelope(
                        status=ToolResultStatus.FAILED,
                        text=f"[受控凭证拒绝] {err.message}",
                        error=err,
                    )

            try:
                call_result = await client_ref.call_tool(
                    raw_name,
                    call_args,
                    timeout=timeout,
                )
            except MCPError as exc:
                envelope = classify_mcp_exception(
                    exc,
                    risk_level=risk_level,
                    server_name=server_name,
                    raw_tool_name=raw_name,
                )
                if envelope is None:
                    scrubbed_msg = call_scrubber.scrub_text(str(exc))
                    if scrubbed_msg != str(exc):
                        raise MCPConnectionError(
                            scrubbed_msg,
                            code=exc.code,
                            retryable=exc.retryable,
                            server_name=exc.server_name,
                            details=call_scrubber.scrub_obj(exc.details),
                        ) from None
                    raise
                return _scrub_envelope(
                    envelope,
                    call_scrubber,
                )

            scrubbed_result = MCPCallResult(
                content=call_scrubber.scrub_obj(call_result.content),
                is_error=call_result.is_error,
                structured_content=call_scrubber.scrub_obj(
                    call_result.structured_content
                ),
            )
            envelope = _convert_call_result_to_envelope(
                scrubbed_result,
                server_name=server_name,
                raw_tool_name=raw_name,
                output_model=output_model,
            )
            return _scrub_envelope(
                envelope,
                call_scrubber,
            )

        _mcp_tool_wrapper.__name__ = re.sub(
            r"[^A-Za-z0-9_]",
            "_",
            qualified_name,
        )
        _mcp_tool_wrapper.__doc__ = description

        normalized_params = copy.deepcopy(llm_input_schema)
        normalized_params.setdefault("type", "object")
        normalized_params.setdefault("properties", {})

        metadata: dict[str, Any] = {
            "source": "mcp",
            "mcp_server": server_name,
            "mcp_namespace": self.namespace,
            "mcp_tool": raw_name,
            "schema_hash": full_hash,
            "input_schema_hash": input_hash,
            "risk_source": risk_source,
            "trust_remote_annotations": self.trust_remote_annotations,
            "annotations": copy.deepcopy(definition.annotations),
            "injected_credential_params": sorted(credential_bindings),
        }

        spec = ToolSpec(
            func=_mcp_tool_wrapper,
            name=qualified_name,
            description=description,
            args_model=args_model,
            risk_level=risk_level,
            timeout=timeout,
            context_param=context_param,
            output_model=output_model,
            required_roles=frozenset(required_roles),
            required_permissions=frozenset(required_permissions),
            supports_idempotency=supports_idempotency,
            reconciler=reconciler,
            parameters_schema=normalized_params,
            metadata=metadata,
        )
        snapshot = MCPToolSnapshot(
            server_name=server_name,
            namespace=self.namespace,
            raw_name=raw_name,
            qualified_name=qualified_name,
            schema_hash=full_hash,
            input_schema_hash=input_hash,
            description_hash=desc_hash,
            annotations_hash=ann_hash,
            risk_level=risk_level,
            risk_source=risk_source,
            supports_idempotency=supports_idempotency,
            definition=copy.deepcopy(definition),
        )
        return spec, snapshot

    def _compute_drift(
        self,
        new_snapshots: dict[str, MCPToolSnapshot],
        *,
        baseline_snapshots: dict[str, MCPToolSnapshot] | None = None,
        expected_schema_hashes: dict[str, str] | None = None,
    ) -> MCPDriftReport:
        items: list[MCPToolDriftItem] = []

        if expected_schema_hashes is not None:
            expected_keys = set(expected_schema_hashes.keys())
            new_keys = set(new_snapshots.keys())
            for qname in sorted(new_keys - expected_keys):
                snap = new_snapshots[qname]
                items.append(
                    MCPToolDriftItem(
                        server_name=self.server_name,
                        raw_name=snap.raw_name,
                        qualified_name=qname,
                        kind=MCPDriftKind.ADDED,
                        previous_hash=None,
                        current_hash=snap.schema_hash,
                    )
                )
            for qname in sorted(expected_keys - new_keys):
                raw_tool = (
                    split_namespaced_tool_name(qname, separator=self.separator)[1]
                    if self.separator in qname
                    else qname
                )
                items.append(
                    MCPToolDriftItem(
                        server_name=self.server_name,
                        raw_name=raw_tool,
                        qualified_name=qname,
                        kind=MCPDriftKind.REMOVED,
                        previous_hash=expected_schema_hashes[qname],
                        current_hash=None,
                    )
                )
            for qname in sorted(expected_keys & new_keys):
                prev_hash = expected_schema_hashes[qname]
                snap = new_snapshots[qname]
                if prev_hash != snap.schema_hash:
                    changed_fields: tuple[str, ...] = ("schema",)
                    if baseline_snapshots and qname in baseline_snapshots:
                        changed_fields = self._diff_snapshot_fields(
                            baseline_snapshots[qname],
                            snap,
                        )
                    items.append(
                        MCPToolDriftItem(
                            server_name=self.server_name,
                            raw_name=snap.raw_name,
                            qualified_name=qname,
                            kind=MCPDriftKind.CHANGED,
                            previous_hash=prev_hash,
                            current_hash=snap.schema_hash,
                            changed_fields=changed_fields,
                        )
                    )
            return MCPDriftReport(
                server_name=self.server_name,
                items=tuple(items),
            )

        if not baseline_snapshots:
            return MCPDriftReport(
                server_name=self.server_name,
                items=(),
            )

        old_keys = set(baseline_snapshots.keys())
        new_keys = set(new_snapshots.keys())
        for qname in sorted(new_keys - old_keys):
            snap = new_snapshots[qname]
            items.append(
                MCPToolDriftItem(
                    server_name=self.server_name,
                    raw_name=snap.raw_name,
                    qualified_name=qname,
                    kind=MCPDriftKind.ADDED,
                    previous_hash=None,
                    current_hash=snap.schema_hash,
                )
            )
        for qname in sorted(old_keys - new_keys):
            old_snap = baseline_snapshots[qname]
            items.append(
                MCPToolDriftItem(
                    server_name=self.server_name,
                    raw_name=old_snap.raw_name,
                    qualified_name=qname,
                    kind=MCPDriftKind.REMOVED,
                    previous_hash=old_snap.schema_hash,
                    current_hash=None,
                )
            )
        for qname in sorted(old_keys & new_keys):
            old_snap = baseline_snapshots[qname]
            new_snap = new_snapshots[qname]
            if old_snap.schema_hash != new_snap.schema_hash:
                items.append(
                    MCPToolDriftItem(
                        server_name=self.server_name,
                        raw_name=new_snap.raw_name,
                        qualified_name=qname,
                        kind=MCPDriftKind.CHANGED,
                        previous_hash=old_snap.schema_hash,
                        current_hash=new_snap.schema_hash,
                        changed_fields=self._diff_snapshot_fields(
                            old_snap,
                            new_snap,
                        ),
                    )
                )
        return MCPDriftReport(
            server_name=self.server_name,
            items=tuple(items),
        )

    @staticmethod
    def _diff_snapshot_fields(
        old_snap: MCPToolSnapshot,
        new_snap: MCPToolSnapshot,
    ) -> tuple[str, ...]:
        changed: list[str] = []
        if old_snap.input_schema_hash != new_snap.input_schema_hash:
            changed.append("input_schema")
        if old_snap.description_hash != new_snap.description_hash:
            changed.append("description")
        if old_snap.annotations_hash != new_snap.annotations_hash:
            changed.append("annotations")
        return tuple(changed) or ("schema",)

    def _build_all_specs(
        self,
        definitions: list[MCPToolDefinition],
    ) -> tuple[dict[str, ToolSpec], dict[str, MCPToolSnapshot]]:
        specs: dict[str, ToolSpec] = {}
        snapshots: dict[str, MCPToolSnapshot] = {}
        for definition in definitions:
            raw_name = definition.name.strip()
            qualified_name = format_namespaced_tool_name(
                self.namespace,
                raw_name,
                separator=self.separator,
            )
            override = self._resolve_override(
                raw_name,
                qualified_name,
            )
            if override is not None and not override.enabled:
                continue
            spec, snap = self.build_tool_spec(definition)
            specs[qualified_name] = spec
            snapshots[qualified_name] = snap
        return specs, snapshots

    async def check_drift(
        self,
        *,
        expected_schema_hashes: dict[str, str] | None = None,
    ) -> MCPDriftReport:
        """探测远端工具契约是否发生漂移（纯只读，不改动本地 ToolRegistry）。"""
        with span(
            "mcp",
            f"check_drift:{self.server_name}",
            server=self.server_name,
            namespace=self.namespace,
        ) as sp:
            definitions = await self.discover()
            _, new_snapshots = self._build_all_specs(definitions)
            report = self._compute_drift(
                new_snapshots,
                baseline_snapshots=self._snapshots,
                expected_schema_hashes=expected_schema_hashes,
            )
            sp.update(
                has_drift=report.has_drift,
                drift_count=len(report.items),
            )
            return report

    async def register_into(
        self,
        registry: ToolRegistry,
        *,
        expected_schema_hashes: dict[str, str] | None = None,
        drift_policy: MCPDriftPolicy | None = None,
    ) -> MCPDiscoveryResult:
        """发现远端工具并按命名空间注册/同步到 ToolRegistry（零冲突、可检测漂移）。"""
        effective_policy = (
            self.drift_policy
            if drift_policy is None
            else (
                drift_policy
                if isinstance(drift_policy, MCPDriftPolicy)
                else MCPDriftPolicy(drift_policy)
            )
        )
        with span(
            "mcp",
            f"register_tools:{self.server_name}",
            server=self.server_name,
            namespace=self.namespace,
            drift_policy=effective_policy.value,
        ) as sp:
            definitions = await self.discover()
            specs, new_snapshots = self._build_all_specs(definitions)
            drift = self._compute_drift(
                new_snapshots,
                baseline_snapshots=self._snapshots,
                expected_schema_hashes=expected_schema_hashes,
            )

            if drift.has_drift:
                logger.warning(
                    "检测到 MCP 服务 %s 远端工具漂移: %s",
                    self.server_name,
                    drift.to_record(),
                )
                if effective_policy is MCPDriftPolicy.FAIL_CLOSED:
                    sp.set_error("mcp_schema_drift")
                    raise MCPSchemaDriftError(drift)
                if effective_policy is MCPDriftPolicy.DETECT_ONLY:
                    sp.update(
                        has_drift=True,
                        applied=False,
                    )
                    return MCPDiscoveryResult(
                        server_name=self.server_name,
                        namespace=self.namespace,
                        registered=(),
                        updated=(),
                        removed=(),
                        snapshots=copy.deepcopy(self._snapshots),
                        drift=drift,
                    )

            # 先做全量冲突预检：严禁覆盖非本适配器拥有的同名工具（如内置工具或其他 MCP Server）
            for qname in specs:
                if qname in registry and qname not in self._registered_names:
                    sp.set_error("mcp_namespace_conflict")
                    raise MCPNamespaceConflictError(
                        f"工具名 {qname!r} 已被其他来源注册，拒绝由 MCP 服务 {self.server_name} 覆盖",
                        server_name=self.server_name,
                    )

            registered: list[str] = []
            updated: list[str] = []
            removed: list[str] = []

            for qname in sorted(self._registered_names - set(specs)):
                registry.unregister(qname)
                self._registered_names.discard(qname)
                removed.append(qname)

            for qname in sorted(specs):
                spec = specs[qname]
                if qname in self._registered_names:
                    old_snap = self._snapshots.get(qname)
                    if (
                        old_snap is None
                        or old_snap.schema_hash != new_snapshots[qname].schema_hash
                        or registry.get(qname) is None
                    ):
                        registry.register_spec(
                            spec,
                            replace=True,
                        )
                        updated.append(qname)
                else:
                    registry.register_spec(
                        spec,
                        replace=False,
                    )
                    self._registered_names.add(qname)
                    registered.append(qname)

            self._snapshots = new_snapshots
            sp.update(
                registered_count=len(registered),
                updated_count=len(updated),
                removed_count=len(removed),
                has_drift=drift.has_drift,
            )
            return MCPDiscoveryResult(
                server_name=self.server_name,
                namespace=self.namespace,
                registered=tuple(registered),
                updated=tuple(updated),
                removed=tuple(removed),
                snapshots=copy.deepcopy(self._snapshots),
                drift=drift,
            )

    async def refresh(
        self,
        registry: ToolRegistry,
        *,
        drift_policy: MCPDriftPolicy | None = None,
    ) -> MCPDiscoveryResult:
        """重新拉取远端 tools/list，检测漂移并按策略刷新注册表。"""
        return await self.register_into(
            registry,
            drift_policy=drift_policy,
        )

    def unregister_from(self, registry: ToolRegistry) -> list[str]:
        """从 ToolRegistry 移除仅由本适配器注册的全部工具，不影响其他来源。"""
        removed: list[str] = []
        for qname in sorted(self._registered_names):
            if registry.unregister(qname) is not None:
                removed.append(qname)
        self._registered_names.clear()
        self._snapshots.clear()
        return removed


class MCPRegistryManager:
    """多 MCP Server 工具发现与命名空间注册协调器。"""

    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry
        self._adapters: dict[str, MCPToolAdapter] = {}

    def add_adapter(self, adapter: MCPToolAdapter) -> MCPToolAdapter:
        if adapter.namespace in self._adapters:
            raise MCPNamespaceConflictError(
                f"命名空间 {adapter.namespace!r} 已存在，不能重复挂载",
                server_name=adapter.server_name,
            )
        self._adapters[adapter.namespace] = adapter
        return adapter

    def get_adapter(self, namespace: str) -> MCPToolAdapter | None:
        return self._adapters.get(namespace)

    def namespaces(self) -> list[str]:
        return sorted(self._adapters)

    async def register_all(
        self,
        *,
        expected_schema_hashes: dict[str, str] | None = None,
        drift_policy: MCPDriftPolicy | None = None,
    ) -> dict[str, MCPDiscoveryResult]:
        results: dict[str, MCPDiscoveryResult] = {}
        for ns in sorted(self._adapters):
            adapter = self._adapters[ns]
            scoped_hashes: dict[str, str] | None = None
            if expected_schema_hashes is not None:
                prefix = f"{ns}{adapter.separator}"
                scoped_hashes = {
                    k: v
                    for k, v in expected_schema_hashes.items()
                    if k.startswith(prefix)
                }
            results[ns] = await adapter.register_into(
                self.registry,
                expected_schema_hashes=scoped_hashes,
                drift_policy=drift_policy,
            )
        return results

    async def refresh_all(
        self,
        *,
        drift_policy: MCPDriftPolicy | None = None,
    ) -> dict[str, MCPDiscoveryResult]:
        results: dict[str, MCPDiscoveryResult] = {}
        for ns in sorted(self._adapters):
            results[ns] = await self._adapters[ns].refresh(
                self.registry,
                drift_policy=drift_policy,
            )
        return results

    async def check_drift_all(self) -> dict[str, MCPDriftReport]:
        reports: dict[str, MCPDriftReport] = {}
        for ns in sorted(self._adapters):
            reports[ns] = await self._adapters[ns].check_drift()
        return reports

    def remove_adapter(self, namespace: str) -> list[str]:
        adapter = self._adapters.pop(namespace, None)
        if adapter is None:
            return []
        return adapter.unregister_from(self.registry)

    def export_schema_hashes(self) -> dict[str, str]:
        merged: dict[str, str] = {}
        for ns in sorted(self._adapters):
            merged.update(self._adapters[ns].export_schema_hashes())
        return merged
