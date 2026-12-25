"""L3 长期记忆：按用户隔离的事实库，支持 BM25 / 语义混合召回、相似事实去重、冲突合并与有效期管理。

默认零依赖、落盘为 JSON（100% 兼容 V1.0 / V2.0 接口与数据文件）；
传入 EmbeddingProvider 后自动升级为混合检索（经 DataEgressPolicy 外发脱敏）、语义去重与冲突合并。
"""
from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.data_policy import DataEgressPolicy
    from agent.memory.knowledge import ContextSourceRef
    from agent.memory.vector_store import EmbeddingProvider
    from agent.tools.sandbox import SecretScrubber

_ASCII_WORD = re.compile(r"[a-z0-9_]+")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """零依赖中英文分词：英文/数字按词切分，连续汉字同时切出单字与二元组（bigram）。"""
    text = text.lower()
    tokens = _ASCII_WORD.findall(text)
    for run in _CJK_RUN.findall(text):
        tokens.extend(run)                                         # 单字，保底召回
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1)) # 二元组，锁准词义
    return tokens


class FactUpsertAction(str, Enum):
    """L3 长期记忆写入/合并处置动作。"""

    INSERTED = "inserted"
    DUPLICATE_SKIPPED = "duplicate_skipped"
    DEDUP_MERGED = "dedup_merged"
    CONFLICT_MERGED = "conflict_merged"
    EMPTY_IGNORED = "empty_ignored"


@dataclass(frozen=True)
class FactUpsertResult:
    """L3 事实写入/去重/冲突合并的结构化结果。"""

    action: FactUpsertAction
    fact_id: str | None = None
    text: str = ""
    replaced_text: str | None = None
    similarity: float = 0.0
    updated_at: float = 0.0
    expires_at: float | None = None


def _cosine_sim(
    a: list[float],
    b: list[float],
) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    val = dot / (na * nb)
    return val if math.isfinite(val) else 0.0


class LongTermMemory:
    def __init__(
        self,
        path: str | Path | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        data_policy: DataEgressPolicy | None = None,
        scrubber: SecretScrubber | None = None,
        dedup_similarity_threshold: float = 0.90,
        conflict_similarity_threshold: float = 0.70,
        min_vector_score: float = 0.15,
        rrf_k: int = 60,
    ) -> None:
        if not (0.0 < conflict_similarity_threshold <= dedup_similarity_threshold <= 1.0):
            raise ValueError(
                "必须满足 0 < conflict_similarity_threshold <= dedup_similarity_threshold <= 1"
            )
        self.path = Path(path) if path else None
        self.k1 = k1                                # 词频饱和度参数：重复词收益递减
        self.b = b                                  # 文档长度归一化：防长文本靠堆字霸榜
        self.dedup_similarity_threshold = float(dedup_similarity_threshold)
        self.conflict_similarity_threshold = float(conflict_similarity_threshold)
        self.min_vector_score = float(min_vector_score)
        self.rrf_k = max(1, int(rrf_k))
        self._embedder: Any | None = None
        if embedding_provider is not None:
            from agent.memory.vector_store import PolicyEnforcingEmbeddingProvider

            self._embedder = (
                embedding_provider
                if isinstance(embedding_provider, PolicyEnforcingEmbeddingProvider)
                else PolicyEnforcingEmbeddingProvider(
                    embedding_provider,
                    data_policy=data_policy,
                    scrubber=scrubber,
                )
            )
        self._lock = threading.Lock()               # 线程锁（同步工具可能跑在 to_thread 线程池）
        self._vectors: dict[str, dict[str, list[float]]] = {}
        self._data: dict[str, list[dict[str, Any]]] = self._load()

    # ---------- 持久化 ----------
    def _load(self) -> dict[str, list[dict[str, Any]]]:
        if self.path and self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {}

    def _flush(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                self._data,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    @staticmethod
    def _is_expired(
        record: dict[str, Any],
        now: float,
    ) -> bool:
        exp = record.get("expires_at")
        if exp is None:
            return False
        return now >= float(exp)

    def _ensure_vector(
        self,
        user_id: str,
        record: dict[str, Any],
    ) -> list[float] | None:
        if self._embedder is None:
            return None
        user_vecs = self._vectors.setdefault(user_id, {})
        fid = str(record["id"])
        cached = user_vecs.get(fid)
        if cached is not None:
            return cached
        vec = self._embedder.embed_texts(
            [str(record["text"])],
            user_id=user_id,
        )[0]
        user_vecs[fid] = list(vec)
        return user_vecs[fid]

    # ---------- 读写、去重与冲突合并 ----------
    def upsert_fact(
        self,
        user_id: str,
        text: str,
        *,
        key: str | None = None,
        ttl_seconds: float | None = None,
        expires_at: float | None = None,
        now: float | None = None,
    ) -> FactUpsertResult:
        """写入长期事实：支持精确去重、显式槽位 key 冲突替换、语义去重/冲突合并与有效期更新。"""
        cleaned = (text or "").strip()
        if not cleaned:
            return FactUpsertResult(action=FactUpsertAction.EMPTY_IGNORED)
        current_time = time.time() if now is None else float(now)
        resolved_exp = expires_at
        if ttl_seconds is not None:
            if float(ttl_seconds) <= 0:
                raise ValueError("ttl_seconds 必须是正数")
            resolved_exp = current_time + float(ttl_seconds)
        cleaned_key = key.strip() if isinstance(key, str) and key.strip() else None

        incoming_vec: list[float] | None = None
        if self._embedder is not None:
            incoming_vec = self._embedder.embed_texts(
                [cleaned],
                user_id=user_id,
            )[0]

        with self._lock:
            facts = self._data.setdefault(user_id, [])
            active_facts = [
                f for f in facts if not self._is_expired(f, current_time)
            ]

            # 1. 精确文本去重（刷新 updated_at / expires_at）
            for existing in active_facts:
                if existing["text"] == cleaned:
                    existing["updated_at"] = current_time
                    if resolved_exp is not None:
                        existing["expires_at"] = resolved_exp
                    if cleaned_key and not existing.get("key"):
                        existing["key"] = cleaned_key
                    if incoming_vec is not None:
                        self._vectors.setdefault(user_id, {})[existing["id"]] = list(
                            incoming_vec
                        )
                    self._flush()
                    return FactUpsertResult(
                        action=FactUpsertAction.DUPLICATE_SKIPPED,
                        fact_id=str(existing["id"]),
                        text=cleaned,
                        similarity=1.0,
                        updated_at=current_time,
                        expires_at=existing.get("expires_at"),
                    )

            # 2. 显式偏好键 key 冲突合并（如偏好温度/收货时段更新）
            if cleaned_key is not None:
                for existing in active_facts:
                    if existing.get("key") == cleaned_key:
                        old_text = str(existing["text"])
                        history = list(existing.get("history") or [])
                        history.append(old_text)
                        existing["text"] = cleaned
                        existing["updated_at"] = current_time
                        existing["merged_count"] = int(existing.get("merged_count", 1)) + 1
                        existing["history"] = history[-10:]
                        if resolved_exp is not None:
                            existing["expires_at"] = resolved_exp
                        if incoming_vec is not None:
                            self._vectors.setdefault(user_id, {})[existing["id"]] = list(
                                incoming_vec
                            )
                        self._flush()
                        return FactUpsertResult(
                            action=FactUpsertAction.CONFLICT_MERGED,
                            fact_id=str(existing["id"]),
                            text=cleaned,
                            replaced_text=old_text,
                            similarity=1.0,
                            updated_at=current_time,
                            expires_at=existing.get("expires_at"),
                        )

            # 3. 语义近重复去重 / 语义冲突合并（启用 EmbeddingProvider 时生效）
            if incoming_vec is not None and active_facts:
                best_sim = -1.0
                best_record: dict[str, Any] | None = None
                for existing in active_facts:
                    ex_vec = self._ensure_vector(user_id, existing)
                    if ex_vec is None:
                        continue
                    sim = _cosine_sim(incoming_vec, ex_vec)
                    if sim > best_sim:
                        best_sim = sim
                        best_record = existing

                if best_record is not None and best_sim >= self.dedup_similarity_threshold:
                    old_text = str(best_record["text"])
                    # 保留更完整表述并刷新时间戳与有效期，避免堆积重复事实
                    if len(cleaned) > len(old_text):
                        history = list(best_record.get("history") or [])
                        history.append(old_text)
                        best_record["text"] = cleaned
                        best_record["history"] = history[-10:]
                        self._vectors.setdefault(user_id, {})[best_record["id"]] = list(
                            incoming_vec
                        )
                    best_record["updated_at"] = current_time
                    best_record["merged_count"] = int(best_record.get("merged_count", 1)) + 1
                    if resolved_exp is not None:
                        best_record["expires_at"] = resolved_exp
                    self._flush()
                    return FactUpsertResult(
                        action=FactUpsertAction.DEDUP_MERGED,
                        fact_id=str(best_record["id"]),
                        text=str(best_record["text"]),
                        replaced_text=old_text if best_record["text"] != old_text else None,
                        similarity=round(best_sim, 4),
                        updated_at=current_time,
                        expires_at=best_record.get("expires_at"),
                    )

                if best_record is not None and best_sim >= self.conflict_similarity_threshold:
                    old_text = str(best_record["text"])
                    history = list(best_record.get("history") or [])
                    history.append(old_text)
                    best_record["text"] = cleaned
                    best_record["updated_at"] = current_time
                    best_record["merged_count"] = int(best_record.get("merged_count", 1)) + 1
                    best_record["history"] = history[-10:]
                    if cleaned_key:
                        best_record["key"] = cleaned_key
                    if resolved_exp is not None:
                        best_record["expires_at"] = resolved_exp
                    self._vectors.setdefault(user_id, {})[best_record["id"]] = list(
                        incoming_vec
                    )
                    self._flush()
                    return FactUpsertResult(
                        action=FactUpsertAction.CONFLICT_MERGED,
                        fact_id=str(best_record["id"]),
                        text=cleaned,
                        replaced_text=old_text,
                        similarity=round(best_sim, 4),
                        updated_at=current_time,
                        expires_at=best_record.get("expires_at"),
                    )

            # 4. 作为新事实写入
            fid = uuid.uuid4().hex[:8]
            rec: dict[str, Any] = {
                "id": fid,
                "text": cleaned,
                "created_at": current_time,
                "updated_at": current_time,
            }
            if resolved_exp is not None:
                rec["expires_at"] = resolved_exp
            if cleaned_key is not None:
                rec["key"] = cleaned_key
            facts.append(rec)
            if incoming_vec is not None:
                self._vectors.setdefault(user_id, {})[fid] = list(incoming_vec)
            self._flush()
            return FactUpsertResult(
                action=FactUpsertAction.INSERTED,
                fact_id=fid,
                text=cleaned,
                updated_at=current_time,
                expires_at=resolved_exp,
            )

    def add(
        self,
        user_id: str,
        text: str,
        *,
        key: str | None = None,
        ttl_seconds: float | None = None,
        expires_at: float | None = None,
        now: float | None = None,
    ) -> bool:
        """向后兼容写入入口：新增或冲突更新返回 True，空文本/重复去重返回 False。"""
        res = self.upsert_fact(
            user_id,
            text,
            key=key,
            ttl_seconds=ttl_seconds,
            expires_at=expires_at,
            now=now,
        )
        return res.action in (
            FactUpsertAction.INSERTED,
            FactUpsertAction.CONFLICT_MERGED,
        )

    def records(
        self,
        user_id: str,
        *,
        include_expired: bool = False,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        current_time = time.time() if now is None else float(now)
        with self._lock:
            items = self._data.get(user_id, [])
            return [
                copy.deepcopy(f)
                for f in items
                if include_expired or not self._is_expired(f, current_time)
            ]

    def all(
        self,
        user_id: str,
        *,
        now: float | None = None,
    ) -> list[str]:
        return [r["text"] for r in self.records(user_id, now=now)]

    def delete(
        self,
        user_id: str,
        fact_id: str,
    ) -> bool:
        with self._lock:
            facts = self._data.get(user_id, [])
            remaining = [f for f in facts if f["id"] != fact_id]
            if len(remaining) == len(facts):
                return False
            self._data[user_id] = remaining
            self._vectors.get(user_id, {}).pop(fact_id, None)
            self._flush()
            return True

    def _bm25_indices(
        self,
        facts: list[dict[str, Any]],
        query: str,
    ) -> list[int]:
        q_tokens = set(tokenize(query))
        if not q_tokens or not facts:
            return []
        docs = [tokenize(str(f["text"])) for f in facts]
        avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)

        scored: list[tuple[float, int]] = []
        for idx, doc in enumerate(docs):
            tf = Counter(doc)
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * len(doc) / avg_len)
                score += idf * freq * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [idx for _, idx in scored]

    def search_records(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        *,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """检索活跃长期事实（自动跳过已过期事实；启用 Embedding 时执行 BM25 + 向量 RRF 混合召回）。"""
        active = self.records(
            user_id,
            include_expired=False,
            now=now,
        )
        if not active or top_k <= 0:
            return []

        if self._embedder is None:
            if len(active) <= top_k:
                return active
            ranked_idx = self._bm25_indices(active, query)
            return [active[i] for i in ranked_idx[:top_k]]

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return active[:top_k]

        bm25_ids = [str(active[i]["id"]) for i in self._bm25_indices(active, cleaned_query)]
        q_vec = self._embedder.embed_texts(
            [cleaned_query],
            user_id=user_id,
        )[0]
        vec_scored: list[tuple[float, int, str]] = []
        with self._lock:
            for idx, rec in enumerate(active):
                r_vec = self._ensure_vector(user_id, rec)
                if r_vec is None:
                    continue
                sim = _cosine_sim(q_vec, r_vec)
                if sim >= self.min_vector_score:
                    vec_scored.append((sim, idx, str(rec["id"])))
        vec_scored.sort(key=lambda row: (-row[0], row[1]))
        vec_ids = [fid for _, _, fid in vec_scored]

        from agent.memory.vector_store import reciprocal_rank_fusion

        fused = reciprocal_rank_fusion(
            [bm25_ids, vec_ids],
            k=self.rrf_k,
        )
        by_id = {str(rec["id"]): rec for rec in active}
        ranked = [by_id[fid] for fid, _ in fused if fid in by_id]
        return ranked[:top_k]

    def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        *,
        now: float | None = None,
    ) -> list[str]:
        """事实总数不超过 top_k（纯 BM25 模式）直接返回，或执行 BM25/混合检索返回 top_k 文本。"""
        return [
            str(rec["text"])
            for rec in self.search_records(
                user_id,
                query,
                top_k=top_k,
                now=now,
            )
        ]

    def search_source_refs(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
        *,
        now: float | None = None,
    ) -> list[ContextSourceRef]:
        """导出带事实 ID、更新时间与来源标识的 ContextSourceRef 列表（用于上下文溯源审计）。"""
        from agent.memory.knowledge import ContextSourceRef

        hits = self.search_records(
            user_id,
            query,
            top_k=top_k,
            now=now,
        )
        return [
            ContextSourceRef(
                layer="L3_FACT",
                source_id=f"long_term:{user_id}",
                item_id=str(rec["id"]),
                kind="memory_l3",
                title=str(rec.get("key") or "user_fact"),
                version=str(int(rec.get("updated_at") or rec.get("created_at") or 0)),
                status="active",
            )
            for rec in hits
        ]
