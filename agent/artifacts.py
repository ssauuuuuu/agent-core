"""产物存储与多模态解析：SHA-256 校验、AccessScope 鉴权、前置解析脱敏与 VLM 能力门禁。"""
from __future__ import annotations

import base64
import copy
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from agent.data_policy import (
    AllowAllDataPolicy,
    DataEgressPolicy,
    DataPurpose,
    EgressContext,
)
from agent.llm.capabilities import (
    CapabilityRequirements,
    ModelCapability,
    ModelCapabilityRegistry,
    default_capability_registry,
)
from agent.memory.knowledge import (
    AccessScope,
    KnowledgeItem,
    KnowledgeSource,
)
from agent.observability.tracer import span
from agent.result import ArtifactRef

if TYPE_CHECKING:
    from agent.tools.sandbox import PathSandbox, SecretScrubber

ARTIFACT_META_VERSION = 1
VISION_CAPABILITY = ModelCapability.VISION.value
_ARTIFACT_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")
_DATA_URI_BASE64_RE = re.compile(r"data:[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=]{32,}")


class ArtifactError(RuntimeError):
    """产物存储与多模态解析异常基类。"""

    default_code = "artifact_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        artifact_id: str = "",
    ) -> None:
        self.code = code or self.default_code
        self.artifact_id = artifact_id
        super().__init__(message)


class ArtifactNotFoundError(ArtifactError):
    """查无对应产物标识时抛出。"""

    default_code = "artifact_not_found"


class ArtifactAccessDeniedError(ArtifactError, PermissionError):
    """请求方 AccessScope 不满足产物访问范围时抛出。"""

    default_code = "artifact_access_denied"


class ArtifactIntegrityError(ArtifactError):
    """读取产物时发现字节内容与登记 SHA-256 摘要不匹配（文件损坏或被篡改）时抛出。"""

    default_code = "artifact_integrity_failed"


def _validate_artifact_id(artifact_id: str) -> str:
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID_RE.match(artifact_id):
        raise ArtifactError(
            "artifact_id 只允许字母、数字、下划线和短横线，长度 1~128",
            code="invalid_artifact_id",
        )
    return artifact_id


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class StoredArtifactRecord:
    """持久化产物的安全元数据记录（含 SHA-256 指纹与 AccessScope 权限边界）。"""

    ref: ArtifactRef
    sha256: str
    size_bytes: int
    scope: AccessScope = field(default_factory=AccessScope)
    filename: str = ""
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    version: int = ARTIFACT_META_VERSION

    def to_record(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "ref": self.ref.model_dump(mode="json"),
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "scope": self.scope.to_record(),
            "filename": self.filename,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_record(cls, raw: dict[str, Any]) -> StoredArtifactRecord:
        if not isinstance(raw, dict):
            raise ArtifactIntegrityError("产物元数据必须是 JSON 对象")
        return cls(
            ref=ArtifactRef.model_validate(raw["ref"]),
            sha256=str(raw["sha256"]),
            size_bytes=int(raw["size_bytes"]),
            scope=AccessScope.from_record(raw.get("scope")),
            filename=str(raw.get("filename", "")),
            created_at=float(raw.get("created_at", 0.0)),
            expires_at=raw.get("expires_at"),
            version=int(raw.get("version", ARTIFACT_META_VERSION)),
        )


class ArtifactStore(Protocol):
    """统一产物存储协议（内存 / 本地沙箱 / 对象存储 S3·OSS·GCS 适配器共用）。"""

    def put(
        self,
        data: bytes,
        *,
        kind: str,
        media_type: str = "application/octet-stream",
        scope: AccessScope | None = None,
        filename: str = "",
        artifact_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: float | None = None,
    ) -> ArtifactRef:
        """写入二进制产物并返回 ArtifactRef（metadata 自动附带 sha256 与 size_bytes）。"""

    def get_metadata(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> StoredArtifactRecord:
        """校验 AccessScope 后返回产物元数据。"""

    def read_bytes(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bytes:
        """校验 AccessScope 与 SHA-256 完整性后返回产物原始字节。"""

    def delete(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bool:
        """校验 AccessScope 后删除产物。"""

    def exists(self, artifact_id: str) -> bool:
        """判断产物是否存在。"""


def _check_artifact_access(
    record: StoredArtifactRecord,
    requester: AccessScope | None,
) -> None:
    active_req = requester or AccessScope()
    if not record.scope.allows(active_req):
        raise ArtifactAccessDeniedError(
            f"无权访问产物 '{record.ref.artifact_id}'（AccessScope 校验未通过）",
            artifact_id=record.ref.artifact_id,
        )


def _check_artifact_not_expired(
    record: StoredArtifactRecord,
    *,
    now: float | None = None,
) -> None:
    if record.expires_at is None:
        return
    current = time.time() if now is None else float(now)
    if current >= record.expires_at:
        raise ArtifactNotFoundError(
            f"产物 '{record.ref.artifact_id}' 已过期",
            artifact_id=record.ref.artifact_id,
        )


def _verify_sha256(
    artifact_id: str,
    data: bytes,
    expected_sha256: str,
) -> None:
    actual = _sha256_bytes(data)
    if actual != expected_sha256:
        raise ArtifactIntegrityError(
            f"产物 '{artifact_id}' SHA-256 校验失败: 期望 {expected_sha256[:12]}，实际 {actual[:12]}",
            artifact_id=artifact_id,
        )


class InMemoryArtifactStore:
    """线程安全内存产物存储（离线测试与单机演示用，带 SHA-256 与 AccessScope 鉴权）。"""

    def __init__(self, *, max_bytes: int = 20 * 1024 * 1024) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes 必须是正整数")
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._records: dict[str, StoredArtifactRecord] = {}
        self._blobs: dict[str, bytes] = {}

    def put(
        self,
        data: bytes,
        *,
        kind: str,
        media_type: str = "application/octet-stream",
        scope: AccessScope | None = None,
        filename: str = "",
        artifact_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: float | None = None,
    ) -> ArtifactRef:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("产物 data 必须是 bytes")
        raw = bytes(data)
        if len(raw) > self.max_bytes:
            raise ArtifactError(
                f"产物大小 ({len(raw)} bytes) 超出上限 ({self.max_bytes} bytes)",
                code="artifact_too_large",
            )
        aid = _validate_artifact_id(artifact_id or f"art_{uuid.uuid4().hex[:16]}")
        digest = _sha256_bytes(raw)
        ref_meta = copy.deepcopy(metadata or {})
        ref_meta.update(
            {
                "sha256": digest,
                "size_bytes": len(raw),
                "filename": filename,
            }
        )
        ref = ArtifactRef(
            artifact_id=aid,
            kind=kind,
            locator=f"memory://artifacts/{aid}",
            media_type=media_type,
            metadata=ref_meta,
        )
        rec = StoredArtifactRecord(
            ref=ref,
            sha256=digest,
            size_bytes=len(raw),
            scope=scope or AccessScope(),
            filename=filename,
            expires_at=expires_at,
        )
        with self._lock:
            existing = self._records.get(aid)
            if existing is not None:
                _check_artifact_access(existing, scope or AccessScope())
            self._records[aid] = rec
            self._blobs[aid] = raw
        return ref

    def get_metadata(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> StoredArtifactRecord:
        aid = _validate_artifact_id(artifact_id)
        with self._lock:
            rec = self._records.get(aid)
        if rec is None:
            raise ArtifactNotFoundError(
                f"未找到产物: {aid}",
                artifact_id=aid,
            )
        _check_artifact_access(rec, requester)
        _check_artifact_not_expired(rec)
        return copy.deepcopy(rec)

    def read_bytes(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bytes:
        aid = _validate_artifact_id(artifact_id)
        with self._lock:
            rec = self._records.get(aid)
            blob = self._blobs.get(aid)
        if rec is None or blob is None:
            raise ArtifactNotFoundError(
                f"未找到产物: {aid}",
                artifact_id=aid,
            )
        _check_artifact_access(rec, requester)
        _check_artifact_not_expired(rec)
        _verify_sha256(aid, blob, rec.sha256)
        return bytes(blob)

    def delete(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bool:
        aid = _validate_artifact_id(artifact_id)
        with self._lock:
            rec = self._records.get(aid)
            if rec is None:
                return False
            _check_artifact_access(rec, requester)
            self._records.pop(aid, None)
            self._blobs.pop(aid, None)
            return True

    def exists(self, artifact_id: str) -> bool:
        aid = _validate_artifact_id(artifact_id)
        with self._lock:
            return aid in self._records


class LocalSandboxArtifactStore:
    """本地沙箱原子文件产物存储：blob 与 .meta.json 原子落盘，读取强制校验 AccessScope 与 SHA-256。"""

    def __init__(
        self,
        base_dir: str | Path,
        *,
        max_bytes: int = 20 * 1024 * 1024,
        path_sandbox: PathSandbox | None = None,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes 必须是正整数")
        self.base_dir = Path(base_dir).resolve()
        self.max_bytes = max_bytes
        self.path_sandbox = path_sandbox
        self._lock = threading.Lock()

    def _safe_paths(
        self,
        artifact_id: str,
        *,
        write: bool = False,
    ) -> tuple[Path, Path]:
        aid = _validate_artifact_id(artifact_id)
        blob_path = (self.base_dir / f"{aid}.bin").resolve()
        meta_path = (self.base_dir / f"{aid}.meta.json").resolve()
        if not blob_path.is_relative_to(self.base_dir) or not meta_path.is_relative_to(
            self.base_dir
        ):
            raise ArtifactError("产物路径越界", code="path_escape", artifact_id=aid)
        if self.path_sandbox is not None:
            self.path_sandbox.resolve_path(blob_path, write=write)
            self.path_sandbox.resolve_path(meta_path, write=write)
        return blob_path, meta_path

    def _atomic_write(self, target: Path, raw: bytes) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.base_dir),
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    def put(
        self,
        data: bytes,
        *,
        kind: str,
        media_type: str = "application/octet-stream",
        scope: AccessScope | None = None,
        filename: str = "",
        artifact_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: float | None = None,
    ) -> ArtifactRef:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("产物 data 必须是 bytes")
        raw = bytes(data)
        if len(raw) > self.max_bytes:
            raise ArtifactError(
                f"产物大小 ({len(raw)} bytes) 超出上限 ({self.max_bytes} bytes)",
                code="artifact_too_large",
            )
        aid = _validate_artifact_id(artifact_id or f"art_{uuid.uuid4().hex[:16]}")
        blob_path, meta_path = self._safe_paths(aid, write=True)
        digest = _sha256_bytes(raw)
        ref_meta = copy.deepcopy(metadata or {})
        ref_meta.update(
            {
                "sha256": digest,
                "size_bytes": len(raw),
                "filename": filename,
            }
        )
        ref = ArtifactRef(
            artifact_id=aid,
            kind=kind,
            locator=f"file://{blob_path.as_posix()}",
            media_type=media_type,
            metadata=ref_meta,
        )
        rec = StoredArtifactRecord(
            ref=ref,
            sha256=digest,
            size_bytes=len(raw),
            scope=scope or AccessScope(),
            filename=filename,
            expires_at=expires_at,
        )
        meta_bytes = json.dumps(
            rec.to_record(),
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        with self._lock:
            if meta_path.exists():
                existing = self._read_meta_unlocked(aid)
                _check_artifact_access(existing, scope or AccessScope())
            self._atomic_write(blob_path, raw)
            self._atomic_write(meta_path, meta_bytes)
        return ref

    def _read_meta_unlocked(self, artifact_id: str) -> StoredArtifactRecord:
        _, meta_path = self._safe_paths(artifact_id)
        if not meta_path.exists():
            raise ArtifactNotFoundError(
                f"未找到产物: {artifact_id}",
                artifact_id=artifact_id,
            )
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            return StoredArtifactRecord.from_record(raw)
        except Exception as exc:
            raise ArtifactIntegrityError(
                f"产物元数据损坏({artifact_id}): {exc}",
                artifact_id=artifact_id,
            ) from exc

    def get_metadata(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> StoredArtifactRecord:
        aid = _validate_artifact_id(artifact_id)
        with self._lock:
            rec = self._read_meta_unlocked(aid)
        _check_artifact_access(rec, requester)
        _check_artifact_not_expired(rec)
        return rec

    def read_bytes(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bytes:
        aid = _validate_artifact_id(artifact_id)
        blob_path, _ = self._safe_paths(aid, write=False)
        with self._lock:
            rec = self._read_meta_unlocked(aid)
            _check_artifact_access(rec, requester)
            _check_artifact_not_expired(rec)
            if not blob_path.exists():
                raise ArtifactIntegrityError(
                    f"产物正文文件缺失: {aid}",
                    artifact_id=aid,
                )
            data = blob_path.read_bytes()
        _verify_sha256(aid, data, rec.sha256)
        return data

    def delete(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bool:
        aid = _validate_artifact_id(artifact_id)
        blob_path, meta_path = self._safe_paths(aid, write=True)
        with self._lock:
            if not meta_path.exists():
                return False
            rec = self._read_meta_unlocked(aid)
            _check_artifact_access(rec, requester)
            for p in (blob_path, meta_path):
                if p.exists():
                    p.unlink()
            return True

    def exists(self, artifact_id: str) -> bool:
        aid = _validate_artifact_id(artifact_id)
        _, meta_path = self._safe_paths(aid)
        return meta_path.exists()


class ObjectStorageBackend(Protocol):
    """对象存储（S3 / OSS / MinIO / GCS）最小抽象协议。"""

    def put_object(self, key: str, data: bytes, *, content_type: str = "") -> None: ...

    def get_object(self, key: str) -> bytes | None: ...

    def delete_object(self, key: str) -> bool: ...


class InMemoryObjectBackend:
    """对象存储内存替身（用于离线验证 ObjectStorageArtifactStore）。"""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def put_object(self, key: str, data: bytes, *, content_type: str = "") -> None:
        with self._lock:
            self._objects[key] = bytes(data)

    def get_object(self, key: str) -> bytes | None:
        with self._lock:
            raw = self._objects.get(key)
            return bytes(raw) if raw is not None else None

    def delete_object(self, key: str) -> bool:
        with self._lock:
            return self._objects.pop(key, None) is not None


class ObjectStorageArtifactStore:
    """基于对象存储后端的 ArtifactStore 适配器（兼容 S3/OSS/GCS，带 SHA-256 与范围鉴权）。"""

    def __init__(
        self,
        backend: ObjectStorageBackend,
        *,
        bucket: str = "agent-core-artifacts",
        prefix: str = "artifacts",
        max_bytes: int = 20 * 1024 * 1024,
    ) -> None:
        self.backend = backend
        self.bucket = bucket.strip() or "artifacts"
        self.prefix = prefix.strip("/")
        self.max_bytes = max_bytes

    def _keys(self, artifact_id: str) -> tuple[str, str]:
        aid = _validate_artifact_id(artifact_id)
        base = f"{self.prefix}/{aid}" if self.prefix else aid
        return f"{base}.bin", f"{base}.meta.json"

    def put(
        self,
        data: bytes,
        *,
        kind: str,
        media_type: str = "application/octet-stream",
        scope: AccessScope | None = None,
        filename: str = "",
        artifact_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        expires_at: float | None = None,
    ) -> ArtifactRef:
        raw = bytes(data)
        if len(raw) > self.max_bytes:
            raise ArtifactError("产物大小超出上限", code="artifact_too_large")
        aid = _validate_artifact_id(artifact_id or f"art_{uuid.uuid4().hex[:16]}")
        blob_key, meta_key = self._keys(aid)
        digest = _sha256_bytes(raw)
        ref_meta = copy.deepcopy(metadata or {})
        ref_meta.update(
            {
                "sha256": digest,
                "size_bytes": len(raw),
                "filename": filename,
            }
        )
        ref = ArtifactRef(
            artifact_id=aid,
            kind=kind,
            locator=f"s3://{self.bucket}/{blob_key}",
            media_type=media_type,
            metadata=ref_meta,
        )
        rec = StoredArtifactRecord(
            ref=ref,
            sha256=digest,
            size_bytes=len(raw),
            scope=scope or AccessScope(),
            filename=filename,
            expires_at=expires_at,
        )
        self.backend.put_object(blob_key, raw, content_type=media_type)
        self.backend.put_object(
            meta_key,
            json.dumps(rec.to_record(), ensure_ascii=False).encode("utf-8"),
            content_type="application/json",
        )
        return ref

    def get_metadata(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> StoredArtifactRecord:
        aid = _validate_artifact_id(artifact_id)
        _, meta_key = self._keys(aid)
        raw = self.backend.get_object(meta_key)
        if raw is None:
            raise ArtifactNotFoundError(f"未找到产物: {aid}", artifact_id=aid)
        rec = StoredArtifactRecord.from_record(json.loads(raw.decode("utf-8")))
        _check_artifact_access(rec, requester)
        return rec

    def read_bytes(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bytes:
        aid = _validate_artifact_id(artifact_id)
        rec = self.get_metadata(aid, requester=requester)
        blob_key, _ = self._keys(aid)
        blob = self.backend.get_object(blob_key)
        if blob is None:
            raise ArtifactIntegrityError(f"对象存储正文缺失: {aid}", artifact_id=aid)
        _verify_sha256(aid, blob, rec.sha256)
        return blob

    def delete(
        self,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> bool:
        aid = _validate_artifact_id(artifact_id)
        if not self.exists(aid):
            return False
        self.get_metadata(aid, requester=requester)
        blob_key, meta_key = self._keys(aid)
        self.backend.delete_object(blob_key)
        return self.backend.delete_object(meta_key)

    def exists(self, artifact_id: str) -> bool:
        aid = _validate_artifact_id(artifact_id)
        _, meta_key = self._keys(aid)
        return self.backend.get_object(meta_key) is not None


# ================================================================== 多模态前置解析器与脱敏管线


@dataclass(frozen=True)
class ParsedMultimodalContent:
    """多模态前置解析结果（已经过 DataEgressPolicy 脱敏，可直接入上下文或转 KnowledgeItem）。"""

    artifact_id: str
    media_type: str
    extracted_text: str
    parser_name: str
    structured_data: dict[str, Any] = field(default_factory=dict)
    redacted_fields: tuple[str, ...] = ()

    def to_knowledge_item(
        self,
        *,
        ref: ArtifactRef,
        scope: AccessScope | None = None,
        version: str = "",
    ) -> KnowledgeItem:
        ver = version or f"v_{str(ref.metadata.get('sha256', ''))[:12]}" or "v1"
        return KnowledgeItem(
            item_id=f"art_kn_{self.artifact_id}",
            content=self.extracted_text,
            source=KnowledgeSource(
                source_id=f"artifact:{self.artifact_id}",
                kind="multimodal_artifact",
                title=str(ref.metadata.get("filename") or self.artifact_id),
                uri=ref.locator,
                version=ver,
            ),
            scope=scope or AccessScope(),
            metadata={
                "artifact_id": self.artifact_id,
                "media_type": self.media_type,
                "parser_name": self.parser_name,
                "redacted_fields": list(self.redacted_fields),
            },
        )


class MultimodalParser(Protocol):
    """单个多模态前置解析器协议（OCR / PDF / 表格 / 文本）。"""

    name: str

    def supports(self, media_type: str) -> bool: ...

    def parse(
        self,
        data: bytes,
        *,
        media_type: str,
        filename: str = "",
    ) -> tuple[str, dict[str, Any]]: ...


class TableArtifactParser:
    """CSV / JSON 表格前置解析器（零外部依赖）。"""

    name = "table_parser"

    def supports(self, media_type: str) -> bool:
        low = media_type.lower()
        return low in ("text/csv", "application/csv", "application/json")

    def parse(
        self,
        data: bytes,
        *,
        media_type: str,
        filename: str = "",
    ) -> tuple[str, dict[str, Any]]:
        text = data.decode("utf-8", errors="replace").strip()
        if "json" in media_type.lower():
            parsed = json.loads(text)
            rendered = json.dumps(parsed, ensure_ascii=False, indent=2)
            return rendered, {"format": "json", "rows": len(parsed) if isinstance(parsed, list) else 1}
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        lines = [
            f"第{idx}行 | " + "；".join(f"{k}: {v}" for k, v in row.items() if k is not None)
            for idx, row in enumerate(rows, start=1)
        ]
        return "\n".join(lines), {"format": "csv", "columns": list(reader.fieldnames or []), "rows": len(rows)}


class TextArtifactParser:
    """纯文本/Markdown 前置解析器。"""

    name = "text_parser"

    def supports(self, media_type: str) -> bool:
        return media_type.lower().startswith("text/")

    def parse(
        self,
        data: bytes,
        *,
        media_type: str,
        filename: str = "",
    ) -> tuple[str, dict[str, Any]]:
        return data.decode("utf-8", errors="replace").strip(), {"bytes": len(data)}


class PDFArtifactParser:
    """PDF 前置解析器（优先调用可注入 extractor；缺省惰性尝试 pypdf，无依赖时回退明文提取）。"""

    name = "pdf_parser"

    def __init__(
        self,
        *,
        extractor: Callable[[bytes], str] | None = None,
    ) -> None:
        self._extractor = extractor

    def supports(self, media_type: str) -> bool:
        return media_type.lower() == "application/pdf"

    def parse(
        self,
        data: bytes,
        *,
        media_type: str,
        filename: str = "",
    ) -> tuple[str, dict[str, Any]]:
        if self._extractor is not None:
            return self._extractor(data).strip(), {"engine": "custom_pdf_extractor"}
        try:
            import pypdf  # type: ignore[import-not-found]

            reader = pypdf.PdfReader(io.BytesIO(data))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n\n".join(p.strip() for p in pages if p.strip()), {
                "engine": "pypdf",
                "pages": len(reader.pages),
            }
        except ImportError:
            # 离线轻量兜底：若测试传入明文 PDF 字节则可读，否则明确提示需安装 extras[multimodal]
            decoded = data.decode("utf-8", errors="ignore").strip()
            if decoded and not decoded.startswith("%PDF"):
                return decoded, {"engine": "plain_fallback"}
            raise ArtifactError(
                "解析二进制 PDF 需要安装可选依赖 pypdf（pip install -e '.[multimodal]'）或注入自定义 extractor",
                code="missing_pdf_dependency",
            )


class ImageOCRParser:
    """图像 OCR 前置解析器（通过注入 ocr_fn 离线确定性验证，生产可接 PaddleOCR/云 OCR/VLM）。"""

    name = "image_ocr_parser"

    def __init__(
        self,
        ocr_fn: Callable[[bytes, str], str],
    ) -> None:
        self._ocr_fn = ocr_fn

    def supports(self, media_type: str) -> bool:
        return media_type.lower().startswith("image/")

    def parse(
        self,
        data: bytes,
        *,
        media_type: str,
        filename: str = "",
    ) -> tuple[str, dict[str, Any]]:
        text = self._ocr_fn(data, media_type).strip()
        return text, {"bytes": len(data), "media_type": media_type}


class MultimodalParserPipeline:
    """统一多模态前置解析管线：鉴权读盘 + SHA-256 核验 + 类型路由解析 + DataEgressPolicy 脱敏。"""

    def __init__(
        self,
        parsers: Iterable[MultimodalParser] | None = None,
        *,
        data_policy: DataEgressPolicy | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self.parsers: tuple[MultimodalParser, ...] = (
            tuple(parsers)
            if parsers is not None
            else (TableArtifactParser(), TextArtifactParser(), PDFArtifactParser())
        )
        self.data_policy: DataEgressPolicy = data_policy or AllowAllDataPolicy()
        self.scrubber = scrubber

    def parse_artifact(
        self,
        store: ArtifactStore,
        artifact_id: str,
        *,
        requester: AccessScope | None = None,
    ) -> ParsedMultimodalContent:
        with span(
            "multimodal",
            f"parse:{artifact_id}",
            artifact_id=artifact_id,
        ) as sp:
            meta = store.get_metadata(artifact_id, requester=requester)
            raw_bytes = store.read_bytes(artifact_id, requester=requester)
            media_type = meta.ref.media_type

            chosen: MultimodalParser | None = None
            for parser in self.parsers:
                if parser.supports(media_type):
                    chosen = parser
                    break
            if chosen is None:
                raise ArtifactError(
                    f"没有支持媒体类型 '{media_type}' 的多模态解析器",
                    code="unsupported_media_type",
                    artifact_id=artifact_id,
                )

            raw_text, structured = chosen.parse(
                raw_bytes,
                media_type=media_type,
                filename=meta.filename,
            )
            scrubbed = (
                self.scrubber.scrub_text(raw_text)
                if self.scrubber is not None
                else raw_text
            )
            decision = self.data_policy.enforce(
                {"text": scrubbed, "structured": structured},
                EgressContext(
                    recipient=f"multimodal:{chosen.name}",
                    purpose=DataPurpose.GENERATION,
                    tenant_id=(requester.tenant_id if requester else None) or "default",
                    user_id=(requester.user_id if requester else None) or "default",
                ),
            )
            payload = decision.payload or {}
            clean_text = str(payload.get("text", "")).strip()
            clean_struct = (
                payload.get("structured")
                if isinstance(payload.get("structured"), dict)
                else {}
            )
            sp.update(
                parser=chosen.name,
                media_type=media_type,
                redacted_count=len(decision.redacted_fields),
            )
            return ParsedMultimodalContent(
                artifact_id=artifact_id,
                media_type=media_type,
                extracted_text=clean_text,
                parser_name=chosen.name,
                structured_data=clean_struct,
                redacted_fields=tuple(decision.redacted_fields),
            )


# ================================================================== 对话历史防 Base64 膨胀与 VLM 能力门禁


def format_history_attachment_note(refs: Iterable[ArtifactRef]) -> str:
    """将多模态附件格式化为轻量 ArtifactRef 指针文本写入会话历史（绝不写入 Base64 原图）。"""
    lines: list[str] = []
    for ref in refs:
        sha = str(ref.metadata.get("sha256", ""))[:12]
        name = str(ref.metadata.get("filename") or ref.artifact_id)
        lines.append(
            f"[artifact:{ref.artifact_id} name={name} kind={ref.kind} "
            f"media={ref.media_type} sha256={sha}]"
        )
    return "\n".join(lines)


def assert_no_base64_in_history(messages: Iterable[dict[str, Any]]) -> None:
    """校验持久化会话历史中不含 Base64 内联图片数据，防止会话 JSON 膨胀。"""
    blob = json.dumps(list(messages), ensure_ascii=False, default=str)
    if _DATA_URI_BASE64_RE.search(blob):
        raise ArtifactError(
            "检测到会话历史中包含 Base64 内联多模态数据，请改用 ArtifactRef 引用",
            code="base64_in_history_forbidden",
        )


def build_vlm_user_message(
    text: str,
    *,
    artifact_refs: Iterable[ArtifactRef],
    store: ArtifactStore,
    model: str,
    capability_registry: ModelCapabilityRegistry | None = None,
    requester: AccessScope | None = None,
    data_policy: DataEgressPolicy | None = None,
    allow_unknown_model: bool = False,
) -> dict[str, Any]:
    """按需装配单次发送给 VLM 的多模态 user 消息：先做 vision 能力门禁，再瞬时加载脱敏图像。"""
    refs = list(artifact_refs)
    image_refs = [r for r in refs if r.media_type.lower().startswith("image/")]
    if image_refs:
        cap_reg = capability_registry or default_capability_registry()
        cap_reg.validate_pair(
            model,
            CapabilityRequirements(required=frozenset({VISION_CAPABILITY})),
            allow_unknown=allow_unknown_model,
        )

    policy = data_policy or AllowAllDataPolicy()
    text_decision = policy.enforce(
        {"text": text},
        EgressContext(
            recipient=f"llm:{model}",
            purpose=DataPurpose.GENERATION,
            tenant_id=(requester.tenant_id if requester else None) or "default",
            user_id=(requester.user_id if requester else None) or "default",
        ),
    )
    clean_text = str((text_decision.payload or {}).get("text", ""))
    parts: list[dict[str, Any]] = [{"type": "text", "text": clean_text}]

    for ref in image_refs:
        img_bytes = store.read_bytes(
            ref.artifact_id,
            requester=requester,
        )
        b64 = base64.b64encode(img_bytes).decode("ascii")
        parts.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{ref.media_type};base64,{b64}"},
            }
        )

    non_images = [r for r in refs if not r.media_type.lower().startswith("image/")]
    if non_images:
        parts[0]["text"] = (
            clean_text + "\n" + format_history_attachment_note(non_images)
        ).strip()

    return {
        "role": "user",
        "content": parts,
    }
