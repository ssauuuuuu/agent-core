"""文档解析与条款级切片管线：结构化导入、章节/条款完整切分、外发脱敏与版本升级自动撤旧。"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import logging
import math
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from agent.tools.sandbox import PathSandbox, SecretScrubber

logger = logging.getLogger(__name__)

# 章节与条款结构识别正则（同时兼容中文规范、Markdown 标题与英文合同/SOP）
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_CN_CHAPTER_RE = re.compile(
    r"^(第[一二三四五六七八九十百零\d]+章)\s*(.*)$"
)
_CN_SECTION_RE = re.compile(
    r"^(第[一二三四五六七八九十百零\d]+节)\s*(.*)$"
)
_EN_CHAPTER_RE = re.compile(
    r"^((?:Chapter|Part)\s+[IVXLCDM\d]+(?:\.\d+)*)\b[:.\-\s]*(.*)$",
    re.IGNORECASE,
)
_CN_CLAUSE_RE = re.compile(
    r"^(第[一二三四五六七八九十百零\d]+(?:\.\d+)*条)\s*(.*)$"
)
_EN_CLAUSE_RE = re.compile(
    r"^((?:Article|Section|Clause|Rule)\s+\d+(?:\.\d+)*)\b[:.\-\s]*(.*)$",
    re.IGNORECASE,
)
_NUM_CLAUSE_HEADING_RE = re.compile(
    r"^(\d+\.\d+(?:\.\d+)*)\s+(.+)$"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")
_CONDITION_LEAD_RE = re.compile(
    r"(?:[:：]\s*$|(?:如果|若|当|凡|满足以下条件|如遇|前提是|if\s+|when\s+|provided\s+that).*[:：]?\s*$)",
    re.IGNORECASE,
)


class IngestionError(RuntimeError):
    """文档导入与切片管线异常基类。"""

    default_code = "ingestion_error"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        source_id: str = "",
    ) -> None:
        self.code = code or self.default_code
        self.source_id = source_id
        super().__init__(message)


class IngestionBlockedError(IngestionError):
    """文档内容命中 DataEgressPolicy 阻断规则时抛出。"""

    default_code = "ingestion_policy_blocked"


class DocumentFormat(str, Enum):
    """内置零依赖文档解析格式。"""

    MARKDOWN = "markdown"
    TEXT = "text"
    CSV = "csv"
    JSON = "json"


def _clean_optional_timestamp(
    value: Any,
    field_name: str,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} 必须是数字时间戳或 None")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} 不能为 NaN 或 Infinity")
    return num


def _clean_json_dict(
    value: Any,
    field_name: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} 必须是字典对象")
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} 包含无法严格 JSON 编码的值: {exc}") from exc
    return json.loads(encoded)


def compute_content_hash(
    text: str,
    *,
    prefix: str = "v_",
) -> str:
    """对规范化文本计算确定性 SHA-256 短指纹。"""
    normalized = text.replace("\r\n", "\n").strip()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}{digest}"


@dataclass(frozen=True)
class RawDocument:
    """待导入知识库的原始文档契约（同一 source_id 下不同 version 自动形成版本演进链）。"""

    source_id: str
    content: str
    title: str = ""
    version: str = ""
    kind: str = "policy"
    uri: str = ""
    fmt: DocumentFormat = DocumentFormat.MARKDOWN
    scope: AccessScope = field(default_factory=AccessScope)
    effective_from: float | None = None
    expires_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id 不能为空")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("文档 content 不能为空")
        fmt = (
            self.fmt
            if isinstance(self.fmt, DocumentFormat)
            else DocumentFormat(self.fmt)
        )
        scope = (
            self.scope
            if isinstance(self.scope, AccessScope)
            else AccessScope.from_record(self.scope)
        )
        eff = _clean_optional_timestamp(
            self.effective_from,
            "effective_from",
        )
        exp = _clean_optional_timestamp(
            self.expires_at,
            "expires_at",
        )
        if eff is not None and exp is not None and exp <= eff:
            raise ValueError("expires_at 必须晚于 effective_from")

        cleaned_content = self.content.replace("\r\n", "\n").strip()
        cleaned_source_id = self.source_id.strip()
        cleaned_version = (
            str(self.version).strip()
            if self.version and str(self.version).strip()
            else compute_content_hash(cleaned_content, prefix="v_")
        )

        object.__setattr__(self, "source_id", cleaned_source_id)
        object.__setattr__(self, "content", cleaned_content)
        object.__setattr__(
            self,
            "title",
            (self.title or cleaned_source_id).strip(),
        )
        object.__setattr__(self, "version", cleaned_version)
        object.__setattr__(
            self,
            "kind",
            (self.kind or "policy").strip() or "policy",
        )
        object.__setattr__(self, "uri", (self.uri or "").strip())
        object.__setattr__(self, "fmt", fmt)
        object.__setattr__(self, "scope", scope)
        object.__setattr__(self, "effective_from", eff)
        object.__setattr__(self, "expires_at", exp)
        object.__setattr__(
            self,
            "metadata",
            _clean_json_dict(
                self.metadata,
                "metadata",
            ),
        )


@dataclass(frozen=True)
class ChunkConfig:
    """条款级/结构化切片器配置（默认优先保持完整条款不截断“条件-结论”）。"""

    target_chars: int = 600
    hard_max_chars: int = 2400
    keep_clause_intact: bool = True
    prepend_hierarchy: bool = True
    csv_rows_per_chunk: int = 10

    def __post_init__(self) -> None:
        if (
            isinstance(self.target_chars, bool)
            or not isinstance(self.target_chars, int)
            or self.target_chars < 50
        ):
            raise ValueError("target_chars 必须是 >= 50 的整数")
        if (
            isinstance(self.hard_max_chars, bool)
            or not isinstance(self.hard_max_chars, int)
            or self.hard_max_chars < self.target_chars
        ):
            raise ValueError("hard_max_chars 必须 >= target_chars")
        if (
            isinstance(self.csv_rows_per_chunk, bool)
            or not isinstance(self.csv_rows_per_chunk, int)
            or self.csv_rows_per_chunk < 1
        ):
            raise ValueError("csv_rows_per_chunk 必须是 >= 1 的整数")


@dataclass(frozen=True)
class DocumentChunk:
    """切分产出的单条结构化知识块（保留完整章节号、条款号与生效元数据）。"""

    chunk_index: int
    text: str
    rendered_text: str
    content_hash: str
    chapter: str = ""
    chapter_no: str = ""
    section: str = ""
    clause_id: str = ""
    clause_title: str = ""
    hierarchy_path: tuple[str, ...] = ()
    part_index: int = 1
    part_total: int = 1
    effective_from: float | None = None
    expires_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "text": self.text,
            "rendered_text": self.rendered_text,
            "content_hash": self.content_hash,
            "chapter": self.chapter,
            "chapter_no": self.chapter_no,
            "section": self.section,
            "clause_id": self.clause_id,
            "clause_title": self.clause_title,
            "hierarchy_path": list(self.hierarchy_path),
            "part_index": self.part_index,
            "part_total": self.part_total,
            "effective_from": self.effective_from,
            "expires_at": self.expires_at,
            "metadata": copy.deepcopy(self.metadata),
        }


@dataclass(frozen=True)
class IngestionResult:
    """单篇文档导入入库回执。"""

    source_id: str
    version: str
    item_ids: tuple[str, ...]
    chunk_count: int
    revoked_previous_count: int
    redacted_fields: tuple[str, ...] = ()
    skipped_unchanged: bool = False
    ingested_at: float = field(default_factory=time.time)

    def to_record(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "version": self.version,
            "item_ids": list(self.item_ids),
            "chunk_count": self.chunk_count,
            "revoked_previous_count": self.revoked_previous_count,
            "redacted_fields": list(self.redacted_fields),
            "skipped_unchanged": self.skipped_unchanged,
            "ingested_at": self.ingested_at,
        }


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """解析可选的顶部 YAML-like Frontmatter（--- ... ---），不污染正文切片。"""
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return {}, normalized.strip()
    end_idx = normalized.find("\n---", 4)
    if end_idx == -1:
        return {}, normalized.strip()
    raw_block = normalized[4:end_idx]
    body = normalized[end_idx + 4 :]
    if body.startswith("\n"):
        body = body[1:]

    meta: dict[str, str] = {}
    for line in raw_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        k = key.strip()
        v = val.strip().strip('"').strip("'")
        if k and v:
            meta[k] = v
    return meta, body.strip()


def load_document_from_file(
    path: str | Path,
    *,
    source_id: str | None = None,
    title: str | None = None,
    version: str | None = None,
    kind: str = "policy",
    scope: AccessScope | None = None,
    effective_from: float | None = None,
    expires_at: float | None = None,
    metadata: dict[str, Any] | None = None,
    path_sandbox: PathSandbox | None = None,
    encoding: str = "utf-8",
) -> RawDocument:
    """从本地文件（可选经 PathSandbox 校验）加载并自动识别格式的 RawDocument。"""
    if path_sandbox is not None:
        resolved = path_sandbox.resolve_path(
            path,
            write=False,
        )
        raw_text = path_sandbox.read_text(
            resolved,
            encoding=encoding,
        )
    else:
        resolved = Path(path).resolve()
        raw_text = resolved.read_text(encoding=encoding)

    ext = resolved.suffix.lower()
    if ext in (".md", ".markdown"):
        fmt = DocumentFormat.MARKDOWN
    elif ext == ".csv":
        fmt = DocumentFormat.CSV
    elif ext == ".json":
        fmt = DocumentFormat.JSON
    else:
        fmt = DocumentFormat.TEXT

    fm_meta: dict[str, str] = {}
    body = raw_text
    if fmt in (DocumentFormat.MARKDOWN, DocumentFormat.TEXT):
        fm_meta, body = parse_frontmatter(raw_text)

    merged_meta = dict(metadata or {})
    for k, v in fm_meta.items():
        if k not in ("source_id", "title", "version", "kind"):
            merged_meta.setdefault(k, v)
    merged_meta.setdefault("filename", resolved.name)

    resolved_source_id = source_id or fm_meta.get("source_id") or resolved.stem
    resolved_title = title or fm_meta.get("title") or resolved.stem
    resolved_version = version or fm_meta.get("version") or ""
    resolved_kind = fm_meta.get("kind") or kind

    return RawDocument(
        source_id=resolved_source_id,
        title=resolved_title,
        content=body,
        version=resolved_version,
        kind=resolved_kind,
        uri=resolved.as_uri(),
        fmt=fmt,
        scope=scope or AccessScope(),
        effective_from=effective_from,
        expires_at=expires_at,
        metadata=merged_meta,
    )


def _detect_heading_or_clause(
    line: str,
    *,
    has_active_clause: bool,
) -> tuple[str | None, int, str, str]:
    """判定单行是否属于章节标题或条款起点。

    返回 (kind, level, number_or_id, title_or_rest)，其中 kind 为:
    - "chapter" | "section" | "heading" | "clause" | None
    """
    stripped = line.strip()
    if not stripped:
        return None, 0, "", ""

    md_level = 0
    inner = stripped
    md_match = _MD_HEADING_RE.match(stripped)
    if md_match:
        md_level = len(md_match.group(1))
        inner = md_match.group(2).strip()

    # 1. 条款优先级最高（即使带 ### 也能准确识别为条款起点）
    m_cn_clause = _CN_CLAUSE_RE.match(inner)
    if m_cn_clause:
        return "clause", md_level or 3, m_cn_clause.group(1), m_cn_clause.group(2).strip()

    m_en_clause = _EN_CLAUSE_RE.match(inner)
    if m_en_clause:
        return "clause", md_level or 3, m_en_clause.group(1), m_en_clause.group(2).strip()

    # 2. 中英文章/节
    m_cn_ch = _CN_CHAPTER_RE.match(inner)
    if m_cn_ch:
        return "chapter", md_level or 1, m_cn_ch.group(1), m_cn_ch.group(2).strip()

    m_cn_sec = _CN_SECTION_RE.match(inner)
    if m_cn_sec:
        return "section", md_level or 2, m_cn_sec.group(1), m_cn_sec.group(2).strip()

    m_en_ch = _EN_CHAPTER_RE.match(inner)
    if m_en_ch:
        return "chapter", md_level or 1, m_en_ch.group(1), m_en_ch.group(2).strip()

    # 3. 编号条款标题（如 "### 3.1 温度超标赔付" 或纯文本 "3.2 拒收延误免责"）
    m_num_clause = _NUM_CLAUSE_HEADING_RE.match(inner)
    if m_num_clause:
        code = m_num_clause.group(1)
        rest = m_num_clause.group(2).strip()
        is_short_heading = (
            bool(rest)
            and len(rest) <= 40
            and not any(p in rest for p in ("。", "；", "！", "？"))
        )
        if rest and (
            md_level > 0
            or (
                not rest[0].isdigit()
                and (not has_active_clause or is_short_heading)
            )
        ):
            return "clause", md_level or 3, code, rest

    # 4. 普通 Markdown 标题
    if md_level > 0:
        if md_level <= 2:
            return "chapter", md_level, "", inner
        return "section", md_level, "", inner

    return None, 0, "", ""


def _split_long_clause_safely(
    body_text: str,
    *,
    hard_max_chars: int,
) -> list[str]:
    """仅在单条条款超过 hard_max_chars 时启用：按段落/句子边界切分，绝不在条件句后硬断开。"""
    cleaned = body_text.strip()
    if len(cleaned) <= hard_max_chars:
        return [cleaned]

    # 先按段落分组，把以条件引导词/冒号结尾的段落与后续结论段落绑定成原子单元
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    atomic_units: list[str] = []
    for para in raw_paras:
        if atomic_units and _CONDITION_LEAD_RE.search(atomic_units[-1]):
            atomic_units[-1] = f"{atomic_units[-1]}\n{para}"
        else:
            atomic_units.append(para)

    # 若单个原子段落仍超长，再按句子细分（依然保持条件句与下一句绑定）
    expanded_units: list[str] = []
    for unit in atomic_units:
        if len(unit) <= hard_max_chars:
            expanded_units.append(unit)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
        for sent in sentences:
            if (
                expanded_units
                and _CONDITION_LEAD_RE.search(expanded_units[-1])
                and len(expanded_units[-1]) + len(sent) + 1 <= hard_max_chars
            ):
                expanded_units[-1] = f"{expanded_units[-1]}{sent}"
            else:
                expanded_units.append(sent)

    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for unit in expanded_units:
        sep = 1 if buf else 0
        if buf and buf_len + sep + len(unit) > hard_max_chars:
            parts.append("\n".join(buf).strip())
            buf = [unit]
            buf_len = len(unit)
        else:
            buf.append(unit)
            buf_len += sep + len(unit)
    if buf:
        parts.append("\n".join(buf).strip())
    return [p for p in parts if p]


def _render_chunk_text(
    text: str,
    *,
    hierarchy_path: tuple[str, ...],
    part_index: int,
    part_total: int,
    prepend_hierarchy: bool,
) -> str:
    if not prepend_hierarchy or not hierarchy_path:
        if part_total > 1:
            return f"[片段 {part_index}/{part_total}]\n{text}"
        return text
    header = " > ".join(hierarchy_path)
    if part_total > 1:
        header = f"{header}（{part_index}/{part_total}）"
    return f"【{header}】\n{text}"


@dataclass
class _DraftUnit:
    text: str
    chapter: str = ""
    chapter_no: str = ""
    section: str = ""
    clause_id: str = ""
    clause_title: str = ""
    is_clause: bool = False
    extra_meta: dict[str, Any] = field(default_factory=dict)


class ClauseChunker:
    """结构化与条款级切片器：保留章节号/条款号/生效元数据，不截断规范条款的“条件-结论”。"""

    def __init__(self, config: ChunkConfig | None = None) -> None:
        self.config = config or ChunkConfig()

    def chunk(self, doc: RawDocument) -> list[DocumentChunk]:
        if doc.fmt is DocumentFormat.CSV:
            units = self._parse_csv_units(doc)
        elif doc.fmt is DocumentFormat.JSON:
            units = self._parse_json_units(doc)
        else:
            units = self._parse_structured_text_units(doc)

        chunks: list[DocumentChunk] = []
        for unit in units:
            body = unit.text.strip()
            if not body:
                continue
            hierarchy = self._build_hierarchy(unit)
            max_limit = (
                self.config.hard_max_chars
                if (unit.is_clause and self.config.keep_clause_intact)
                else self.config.target_chars
            )
            pieces = _split_long_clause_safely(
                body,
                hard_max_chars=max_limit,
            )
            total = len(pieces)
            for p_idx, piece in enumerate(pieces, start=1):
                rendered = _render_chunk_text(
                    piece,
                    hierarchy_path=hierarchy,
                    part_index=p_idx,
                    part_total=total,
                    prepend_hierarchy=self.config.prepend_hierarchy,
                )
                merged_meta = copy.deepcopy(doc.metadata)
                merged_meta.update(copy.deepcopy(unit.extra_meta))
                chunks.append(
                    DocumentChunk(
                        chunk_index=len(chunks),
                        text=piece,
                        rendered_text=rendered,
                        content_hash=compute_content_hash(
                            rendered,
                            prefix="chk_",
                        ),
                        chapter=unit.chapter,
                        chapter_no=unit.chapter_no,
                        section=unit.section,
                        clause_id=unit.clause_id,
                        clause_title=unit.clause_title,
                        hierarchy_path=hierarchy,
                        part_index=p_idx,
                        part_total=total,
                        effective_from=doc.effective_from,
                        expires_at=doc.expires_at,
                        metadata=merged_meta,
                    )
                )
        return chunks

    @staticmethod
    def _build_hierarchy(unit: _DraftUnit) -> tuple[str, ...]:
        parts: list[str] = []
        if unit.chapter:
            parts.append(unit.chapter)
        if unit.section and unit.section != unit.chapter:
            parts.append(unit.section)
        if unit.clause_id:
            clause_label = (
                f"{unit.clause_id} {unit.clause_title}".strip()
                if unit.clause_title
                else unit.clause_id
            )
            parts.append(clause_label)
        return tuple(parts)

    def _parse_structured_text_units(self, doc: RawDocument) -> list[_DraftUnit]:
        _, body = parse_frontmatter(doc.content)
        lines = body.splitlines()

        units: list[_DraftUnit] = []
        current_chapter = ""
        current_chapter_no = ""
        current_section = ""

        active_clause_id = ""
        active_clause_title = ""
        buffer: list[str] = []

        def _flush() -> None:
            nonlocal active_clause_id, active_clause_title
            text = "\n".join(buffer).strip()
            buffer.clear()
            if not text:
                active_clause_id = ""
                active_clause_title = ""
                return
            units.append(
                _DraftUnit(
                    text=text,
                    chapter=current_chapter,
                    chapter_no=current_chapter_no,
                    section=current_section,
                    clause_id=active_clause_id,
                    clause_title=active_clause_title,
                    is_clause=bool(active_clause_id),
                )
            )
            active_clause_id = ""
            active_clause_title = ""

        for raw_line in lines:
            kind, _level, num_id, rest = _detect_heading_or_clause(
                raw_line,
                has_active_clause=bool(active_clause_id),
            )
            if kind == "chapter":
                _flush()
                label = f"{num_id} {rest}".strip() if num_id else rest
                current_chapter = label
                current_chapter_no = num_id
                current_section = ""
                continue
            if kind == "section":
                _flush()
                label = f"{num_id} {rest}".strip() if num_id else rest
                current_section = label
                continue
            if kind == "clause":
                _flush()
                active_clause_id = num_id
                # 区分“短条款标题（如 车厢温度超标赔付）”与“正文紧跟在条款号后的整句条款”
                if rest and len(rest) <= 32 and not any(
                    p in rest for p in ("。", "；", "！", "？", ". ", "; ")
                ):
                    active_clause_title = rest
                else:
                    active_clause_title = ""
                    if rest:
                        buffer.append(f"{num_id} {rest}")
                continue
            buffer.append(raw_line)

        _flush()
        return self._merge_small_non_clause_units(units)

    def _merge_small_non_clause_units(
        self,
        units: list[_DraftUnit],
    ) -> list[_DraftUnit]:
        """对无显式条款号的普通段落，在同章节内按 target_chars 做温和合并，不破坏条款单元。"""
        merged: list[_DraftUnit] = []
        for unit in units:
            if (
                unit.is_clause
                or not merged
                or merged[-1].is_clause
                or merged[-1].chapter != unit.chapter
                or merged[-1].section != unit.section
            ):
                merged.append(unit)
                continue
            combined = f"{merged[-1].text}\n\n{unit.text}"
            if len(combined) <= self.config.target_chars:
                merged[-1] = _DraftUnit(
                    text=combined,
                    chapter=unit.chapter,
                    chapter_no=unit.chapter_no,
                    section=unit.section,
                    is_clause=False,
                )
            else:
                merged.append(unit)
        return merged

    def _parse_csv_units(self, doc: RawDocument) -> list[_DraftUnit]:
        reader = csv.DictReader(io.StringIO(doc.content))
        if not reader.fieldnames:
            return [_DraftUnit(text=doc.content, chapter=doc.title)]
        rows = list(reader)
        if not rows:
            return []
        units: list[_DraftUnit] = []
        batch_size = self.config.csv_rows_per_chunk
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            rendered_lines: list[str] = []
            for offset, row in enumerate(batch, start=start + 1):
                pairs = [
                    f"{k.strip()}: {(v or '').strip()}"
                    for k, v in row.items()
                    if k is not None and (v or "").strip()
                ]
                if pairs:
                    rendered_lines.append(f"第{offset}行 | " + "；".join(pairs))
            if rendered_lines:
                end_row = start + len(batch)
                units.append(
                    _DraftUnit(
                        text="\n".join(rendered_lines),
                        chapter=doc.title,
                        clause_id=f"rows_{start + 1}_{end_row}",
                        is_clause=True,
                        extra_meta={
                            "row_start": start + 1,
                            "row_end": end_row,
                        },
                    )
                )
        return units

    def _parse_json_units(self, doc: RawDocument) -> list[_DraftUnit]:
        try:
            parsed = json.loads(doc.content)
        except json.JSONDecodeError as exc:
            raise IngestionError(
                f"JSON 文档解析失败: {exc}",
                code="invalid_json_document",
                source_id=doc.source_id,
            ) from exc

        clause_list: list[Any] | None = None
        if isinstance(parsed, list):
            clause_list = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("clauses"), list):
            clause_list = parsed["clauses"]

        if clause_list is not None:
            units: list[_DraftUnit] = []
            for idx, entry in enumerate(clause_list, start=1):
                if isinstance(entry, dict):
                    body = str(
                        entry.get("text")
                        or entry.get("content")
                        or json.dumps(entry, ensure_ascii=False)
                    ).strip()
                    units.append(
                        _DraftUnit(
                            text=body,
                            chapter=str(entry.get("chapter") or doc.title).strip(),
                            chapter_no=str(entry.get("chapter_no") or "").strip(),
                            section=str(entry.get("section") or "").strip(),
                            clause_id=str(entry.get("clause_id") or f"item_{idx}").strip(),
                            clause_title=str(entry.get("title") or "").strip(),
                            is_clause=True,
                        )
                    )
                else:
                    units.append(
                        _DraftUnit(
                            text=str(entry),
                            chapter=doc.title,
                            clause_id=f"item_{idx}",
                            is_clause=True,
                        )
                    )
            return units

        return [
            _DraftUnit(
                text=json.dumps(
                    parsed,
                    ensure_ascii=False,
                    indent=2,
                ),
                chapter=doc.title,
                is_clause=False,
            )
        ]


class DocumentIngestor:
    """文档导入与版本治理管线：条款级切片 → 脱敏审查 → 自动撤回旧版 → 写入 KnowledgeStore。"""

    def __init__(
        self,
        *,
        chunker: ClauseChunker | None = None,
        data_policy: DataEgressPolicy | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self.chunker = chunker or ClauseChunker()
        self.data_policy: DataEgressPolicy = data_policy or AllowAllDataPolicy()
        self.scrubber = scrubber
        # (id(store), tenant_id, source_id) -> (version, content_hash) 用于同版本幂等跳过
        self._ingested_state: dict[tuple[int, str | None, str], tuple[str, str]] = {}

    def _sanitize_chunk_text(
        self,
        text: str,
        *,
        doc: RawDocument,
        chunk_index: int,
    ) -> tuple[str, list[str]]:
        scrubbed = (
            self.scrubber.scrub_text(text)
            if self.scrubber is not None
            else text
        )
        decision = self.data_policy.inspect(
            {"text": scrubbed},
            EgressContext(
                recipient=f"knowledge:{doc.source_id}",
                purpose=DataPurpose.GENERATION,
                tenant_id=doc.scope.tenant_id or "default",
                user_id=doc.scope.user_id or "default",
            ),
        )
        if not decision.allowed:
            raise IngestionBlockedError(
                f"文档 '{doc.source_id}' 第 {chunk_index} 个分片被数据策略拦截: "
                f"{decision.blocked_reason or 'forbidden'}",
                source_id=doc.source_id,
            )
        cleaned = str((decision.payload or {}).get("text", "")).strip()
        return cleaned, list(decision.redacted_fields)

    def build_items(
        self,
        doc: RawDocument,
    ) -> tuple[list[KnowledgeItem], tuple[str, ...]]:
        """将 RawDocument 切片并执行安全清洗，生成待入库的 KnowledgeItem 列表。"""
        chunks = self.chunker.chunk(doc)
        if not chunks:
            raise IngestionError(
                f"文档 '{doc.source_id}' 未解析出任何有效文本分片",
                code="empty_chunks",
                source_id=doc.source_id,
            )

        items: list[KnowledgeItem] = []
        all_redacted: list[str] = []
        source = KnowledgeSource(
            source_id=doc.source_id,
            kind=doc.kind,
            title=doc.title,
            uri=doc.uri,
            version=doc.version,
        )

        for chunk in chunks:
            sanitized, redacted = self._sanitize_chunk_text(
                chunk.rendered_text,
                doc=doc,
                chunk_index=chunk.chunk_index,
            )
            if not sanitized:
                continue
            all_redacted.extend(redacted)
            item_digest = hashlib.sha256(
                f"{doc.source_id}\x00{doc.version}\x00{chunk.chunk_index}\x00{chunk.content_hash}".encode(
                    "utf-8"
                )
            ).hexdigest()[:12]
            item_meta = copy.deepcopy(chunk.metadata)
            item_meta.update(
                {
                    "chunk_index": chunk.chunk_index,
                    "chapter": chunk.chapter,
                    "chapter_no": chunk.chapter_no,
                    "section": chunk.section,
                    "clause_id": chunk.clause_id,
                    "clause_title": chunk.clause_title,
                    "hierarchy_path": list(chunk.hierarchy_path),
                    "part_index": chunk.part_index,
                    "part_total": chunk.part_total,
                    "effective_from": chunk.effective_from,
                    "content_hash": chunk.content_hash,
                    "format": doc.fmt.value,
                    "redacted_fields": redacted,
                }
            )
            items.append(
                KnowledgeItem(
                    item_id=f"doc_{item_digest}",
                    content=sanitized,
                    source=source,
                    scope=doc.scope,
                    expires_at=doc.expires_at,
                    metadata=item_meta,
                )
            )

        if not items:
            raise IngestionError(
                f"文档 '{doc.source_id}' 清洗后无有效分片可入库",
                code="empty_chunks_after_sanitize",
                source_id=doc.source_id,
            )
        return items, tuple(all_redacted)

    def ingest(
        self,
        doc: RawDocument,
        store: KnowledgeStore,
        *,
        replace_previous_version: bool = True,
        skip_if_unchanged: bool = True,
    ) -> IngestionResult:
        """导入单篇文档：先完整切片与脱敏，再通过 revoke_source() 批量撤回旧版并写入新版。"""
        doc_hash = compute_content_hash(
            doc.content,
            prefix="doc_",
        )
        state_key = (id(store), doc.scope.tenant_id, doc.source_id)
        prev_state = self._ingested_state.get(state_key)
        if (
            skip_if_unchanged
            and prev_state is not None
            and prev_state == (doc.version, doc_hash)
        ):
            return IngestionResult(
                source_id=doc.source_id,
                version=doc.version,
                item_ids=(),
                chunk_count=0,
                revoked_previous_count=0,
                skipped_unchanged=True,
            )

        with span(
            "ingestion",
            f"ingest:{doc.source_id}",
            source_id=doc.source_id,
            version=doc.version,
            format=doc.fmt.value,
        ) as sp:
            # 先完成切片与策略审查：若新文档非法或被策略拦截，绝不提前撤回线上旧版！
            items, redacted_fields = self.build_items(doc)

            revoked_count = 0
            if replace_previous_version:
                import inspect

                revoke_sig = inspect.signature(store.revoke_source)
                if "tenant_id" in revoke_sig.parameters:
                    revoked_count = store.revoke_source(
                        doc.source_id,
                        reason=f"superseded_by:{doc.version}",
                        tenant_id=doc.scope.tenant_id,
                    )
                else:
                    revoked_count = store.revoke_source(
                        doc.source_id,
                        reason=f"superseded_by:{doc.version}",
                    )

            item_ids: list[str] = []
            for item in items:
                saved = store.add(item)
                item_ids.append(saved.item_id)

            self._ingested_state[state_key] = (doc.version, doc_hash)
            sp.update(
                chunk_count=len(item_ids),
                revoked_previous_count=revoked_count,
                redacted_count=len(redacted_fields),
            )
            return IngestionResult(
                source_id=doc.source_id,
                version=doc.version,
                item_ids=tuple(item_ids),
                chunk_count=len(item_ids),
                revoked_previous_count=revoked_count,
                redacted_fields=redacted_fields,
                skipped_unchanged=False,
            )

    def ingest_many(
        self,
        docs: Iterable[RawDocument],
        store: KnowledgeStore,
        *,
        replace_previous_version: bool = True,
        skip_if_unchanged: bool = True,
    ) -> list[IngestionResult]:
        return [
            self.ingest(
                doc,
                store,
                replace_previous_version=replace_previous_version,
                skip_if_unchanged=skip_if_unchanged,
            )
            for doc in docs
        ]
