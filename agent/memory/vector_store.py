"""Embedding 协议与混合检索存储：先置元数据/AccessScope 硬过滤 + BM25/向量双路召回 + RRF 融合 + Rerank。"""
from __future__ import annotations

import copy
import hashlib
import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from agent.data_policy import (
    AllowAllDataPolicy,
    DataEgressPolicy,
    DataPurpose,
    EgressContext,
)
from agent.memory.knowledge import (
    AccessScope,
    KnowledgeItem,
    ScoredKnowledge,
)
from agent.memory.long_term import tokenize
from agent.observability.tracer import span

if TYPE_CHECKING:
    from agent.tools.sandbox import SecretScrubber


class EmbeddingProvider(Protocol):
    """向量嵌入提供者协议（可替换为本地离线哈希模型、OpenAI/智谱/BGE 或 pgvector 服务）。"""

    @property
    def model_name(self) -> str:
        """嵌入模型名称（用于外发策略 recipient 与追踪埋点）。"""

    @property
    def dimension(self) -> int:
        """输出向量维度。"""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量将文本编码为等长浮点向量列表。"""


class Reranker(Protocol):
    """可选重排器协议（仅对通过 AccessScope 硬过滤的候选集执行精排）。"""

    def rerank(
        self,
        query: str,
        candidates: list[ScoredKnowledge],
        *,
        top_k: int | None = None,
    ) -> list[ScoredKnowledge]:
        """按与 query 的精细相关度重排候选列表。"""


def cosine_similarity(
    vec_a: list[float],
    vec_b: list[float],
) -> float:
    """计算两个等长向量的余弦相似度（零向量安全返回 0.0）。"""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    return sim if math.isfinite(sim) else 0.0


def _normalize_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0 or not math.isfinite(norm):
        return [0.0] * len(vec)
    return [v / norm for v in vec]


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """多路召回倒数排名融合（RRF）：返回按融合分降序排列的 [(item_id, score), ...]。"""
    if k <= 0:
        raise ValueError("rrf_k 必须是正整数")
    eff_weights = weights if weights is not None else [1.0] * len(rankings)
    if len(eff_weights) != len(rankings):
        raise ValueError("weights 长度必须与 rankings 一致")

    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    seq = 0
    for ranking, weight in zip(rankings, eff_weights):
        if weight <= 0:
            continue
        for rank_idx, item_id in enumerate(ranking, start=1):
            if item_id not in first_seen:
                first_seen[item_id] = seq
                seq += 1
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank_idx)

    ordered = sorted(
        scores.items(),
        key=lambda row: (-row[1], first_seen[row[0]]),
    )
    return ordered


class DeterministicHashEmbeddingProvider:
    """零依赖确定性离线 Embedding 提供器：支持同义概念映射 + 词法哈希投影（专供离线单测与单机）。"""

    def __init__(
        self,
        *,
        dimension: int = 128,
        model_name: str = "deterministic-hash-v1",
        synonym_groups: Iterable[Iterable[str]] = (),
        concept_weight: float = 3.0,
    ) -> None:
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 16
        ):
            raise ValueError("dimension 必须是 >= 16 的整数")
        self._dimension = dimension
        self._model_name = model_name.strip() or "deterministic-hash-v1"
        self._concept_weight = float(concept_weight)
        self._concept_groups: list[tuple[str, tuple[str, ...]]] = []
        for idx, group in enumerate(synonym_groups):
            terms = tuple(
                str(t).strip().lower()
                for t in group
                if str(t).strip()
            )
            if terms:
                self._concept_groups.append((f"__concept_{idx}__", terms))

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _project_token(
        self,
        vec: list[float],
        token: str,
        weight: float,
    ) -> None:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % self._dimension
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimension
            low = (text or "").lower()
            for tok in tokenize(low):
                self._project_token(vec, tok, 1.0)
            for concept_key, terms in self._concept_groups:
                if any(term in low for term in terms):
                    self._project_token(vec, concept_key, self._concept_weight)
            vectors.append(_normalize_vector(vec))
        return vectors


class OpenAICompatibleEmbeddingProvider:
    """OpenAI 兼容远程 Embedding 适配器（惰性依赖 httpx，未安装/离线时不阻塞核心框架）。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimension: int = 1536,
        timeout: float = 15.0,
        http_client: Any | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model
        self._dimension = dimension
        self._timeout = timeout
        self._http_client = http_client

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        import httpx

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model_name,
            "input": texts,
        }
        url = f"{self._base_url}/embeddings"
        if self._http_client is not None:
            resp = self._http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self._timeout,
            )
        else:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    url,
                    json=payload,
                    headers=headers,
                )
        resp.raise_for_status()
        body = resp.json()
        data = sorted(
            body["data"],
            key=lambda item: int(item.get("index", 0)),
        )
        return [[float(x) for x in item["embedding"]] for item in data]


class PolicyEnforcingEmbeddingProvider:
    """强制所有 Embedding 外发文本先经 SecretScrubber 与 DataEgressPolicy 审查脱敏。"""

    def __init__(
        self,
        inner: EmbeddingProvider,
        *,
        data_policy: DataEgressPolicy | None = None,
        scrubber: SecretScrubber | None = None,
    ) -> None:
        self.inner = inner
        self.data_policy: DataEgressPolicy = data_policy or AllowAllDataPolicy()
        self.scrubber = scrubber
        self.last_redacted_fields: list[str] = []

    @property
    def model_name(self) -> str:
        return self.inner.model_name

    @property
    def dimension(self) -> int:
        return self.inner.dimension

    def embed_texts(
        self,
        texts: list[str],
        *,
        tenant_id: str = "default",
        user_id: str = "default",
    ) -> list[list[float]]:
        if not texts:
            return []
        scrubbed = [
            self.scrubber.scrub_text(t) if self.scrubber is not None else t
            for t in texts
        ]
        decision = self.data_policy.enforce(
            {"texts": scrubbed},
            EgressContext(
                recipient=f"embedding:{self.inner.model_name}",
                purpose=DataPurpose.EMBEDDING,
                tenant_id=tenant_id or "default",
                user_id=user_id or "default",
            ),
        )
        self.last_redacted_fields = list(decision.redacted_fields)
        safe_texts = [str(t) for t in (decision.payload or {}).get("texts", [])]
        return self.inner.embed_texts(safe_texts)


class CallableReranker:
    """将自定义打分函数 (query, item) -> float 包装为标准 Reranker。"""

    def __init__(
        self,
        scorer: Callable[[str, KnowledgeItem], float],
    ) -> None:
        self._scorer = scorer

    def rerank(
        self,
        query: str,
        candidates: list[ScoredKnowledge],
        *,
        top_k: int | None = None,
    ) -> list[ScoredKnowledge]:
        rescored = [
            ScoredKnowledge(
                item=cand.item,
                score=float(self._scorer(query, cand.item)),
            )
            for cand in candidates
        ]
        rescored.sort(key=lambda row: -row.score)
        return rescored if top_k is None else rescored[:top_k]


@dataclass(frozen=True)
class HybridSearchConfig:
    """混合检索融合参数配置。"""

    bm25_weight: float = 0.5
    vector_weight: float = 0.5
    rrf_k: int = 60
    bm25_top_k: int = 20
    vector_top_k: int = 20
    min_vector_score: float = 0.05
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self) -> None:
        if self.bm25_weight < 0 or self.vector_weight < 0:
            raise ValueError("bm25_weight 与 vector_weight 不能为负数")
        if self.bm25_weight == 0 and self.vector_weight == 0:
            raise ValueError("bm25_weight 与 vector_weight 不能同时为 0")
        if self.rrf_k <= 0 or self.bm25_top_k <= 0 or self.vector_top_k <= 0:
            raise ValueError("rrf_k / bm25_top_k / vector_top_k 必须是正整数")


def _matches_metadata_filter(
    item: KnowledgeItem,
    metadata_filter: dict[str, Any] | None,
) -> bool:
    if not metadata_filter:
        return True
    for key, expected in metadata_filter.items():
        if key == "source_id":
            actual: Any = item.source.source_id
        elif key == "kind":
            actual = item.source.kind
        elif key == "version":
            actual = item.source.version
        else:
            actual = item.metadata.get(key)
        if callable(expected):
            if not expected(actual):
                return False
        elif isinstance(expected, (set, frozenset, list, tuple)):
            if isinstance(actual, (list, tuple, set, frozenset)):
                if not (set(actual) & set(expected)):
                    return False
            elif actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


class HybridKnowledgeStore:
    """线程安全混合检索知识库：AccessScope/元数据先置硬过滤 + BM25/向量 RRF 融合 + 可选 Reranker。"""

    supports_scope_prefilter: bool = True

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        *,
        data_policy: DataEgressPolicy | None = None,
        scrubber: SecretScrubber | None = None,
        reranker: Reranker | None = None,
        config: HybridSearchConfig | None = None,
    ) -> None:
        self.embedder = (
            embedding_provider
            if isinstance(embedding_provider, PolicyEnforcingEmbeddingProvider)
            else PolicyEnforcingEmbeddingProvider(
                embedding_provider,
                data_policy=data_policy,
                scrubber=scrubber,
            )
        )
        self.reranker = reranker
        self.config = config or HybridSearchConfig()
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}
        self._vectors: dict[str, list[float]] = {}
        self._order: list[str] = []

    def add(self, item: KnowledgeItem) -> KnowledgeItem:
        raw = item.to_record()
        embed_text = f"{item.source.title} {item.content}".strip()
        vec = self.embedder.embed_texts(
            [embed_text],
            tenant_id=item.scope.tenant_id or "default",
            user_id=item.scope.user_id or "default",
        )[0]
        with self._lock:
            if item.item_id not in self._items:
                self._order.append(item.item_id)
            self._items[item.item_id] = raw
            self._vectors[item.item_id] = list(vec)
        return KnowledgeItem.from_record(copy.deepcopy(raw))

    def get(self, item_id: str) -> KnowledgeItem | None:
        with self._lock:
            raw = self._items.get(item_id)
            if raw is None:
                return None
            return KnowledgeItem.from_record(copy.deepcopy(raw))

    def revoke(
        self,
        item_id: str,
        *,
        reason: str = "",
        now: float | None = None,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        with self._lock:
            raw = self._items.get(item_id)
            if raw is None:
                return False
            raw["revoked"] = True
            raw["revoked_at"] = ts
            raw["revoke_reason"] = (reason or "").strip()
            return True

    def revoke_source(
        self,
        source_id: str,
        *,
        reason: str = "",
        now: float | None = None,
        tenant_id: str | None = None,
    ) -> int:
        ts = time.time() if now is None else float(now)
        target = (source_id or "").strip()
        target_tenant = (tenant_id or "").strip() if tenant_id is not None else None
        count = 0
        with self._lock:
            for raw in self._items.values():
                if raw["source"]["source_id"] != target or raw["revoked"]:
                    continue
                item_tenant = (raw.get("scope") or {}).get("tenant_id")
                if target_tenant is not None and item_tenant != target_tenant:
                    continue
                if target_tenant is None and item_tenant is not None:
                    # 未指定 tenant_id 时允许显式按 source_id 撤回仅当无租户限定；若需撤回租户私有文档需显式传入 tenant_id
                    continue
                raw["revoked"] = True
                raw["revoked_at"] = ts
                raw["revoke_reason"] = (reason or "").strip()
                count += 1
        return count

    def delete(self, item_id: str) -> bool:
        with self._lock:
            if item_id not in self._items:
                return False
            del self._items[item_id]
            self._vectors.pop(item_id, None)
            self._order = [i for i in self._order if i != item_id]
            return True

    def list_items(self) -> list[KnowledgeItem]:
        with self._lock:
            return [
                KnowledgeItem.from_record(copy.deepcopy(self._items[i]))
                for i in self._order
                if i in self._items
            ]

    def _bm25_rank(
        self,
        query: str,
        items: list[KnowledgeItem],
        *,
        limit: int | None = None,
    ) -> list[str]:
        q_tokens = set(tokenize(query))
        if not q_tokens or not items:
            return []
        docs = [tokenize(f"{it.source.title} {it.content}") for it in items]
        avg_len = sum(len(d) for d in docs) / len(docs) or 1.0
        df: Counter[str] = Counter()
        for doc in docs:
            df.update(set(doc))
        total_docs = len(docs)

        scored: list[tuple[float, int, str]] = []
        for idx, (item, doc) in enumerate(zip(items, docs)):
            tf = Counter(doc)
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = math.log(
                    1 + (total_docs - df[term] + 0.5) / (df[term] + 0.5)
                )
                freq = tf[term]
                denom = freq + self.config.k1 * (
                    1 - self.config.b + self.config.b * len(doc) / avg_len
                )
                score += idf * freq * (self.config.k1 + 1) / denom
            if score > 0:
                scored.append((score, idx, item.item_id))

        scored.sort(key=lambda row: (-row[0], row[1]))
        ranked = [item_id for _, _, item_id in scored]
        return ranked if limit is None else ranked[:limit]

    def _vector_rank(
        self,
        query_vec: list[float],
        items: list[KnowledgeItem],
        vectors: dict[str, list[float]],
        *,
        limit: int | None = None,
    ) -> list[str]:
        scored: list[tuple[float, int, str]] = []
        for idx, item in enumerate(items):
            vec = vectors.get(item.item_id)
            if not vec:
                continue
            sim = cosine_similarity(query_vec, vec)
            if sim >= self.config.min_vector_score:
                scored.append((sim, idx, item.item_id))
        scored.sort(key=lambda row: (-row[0], row[1]))
        ranked = [item_id for _, _, item_id in scored]
        return ranked if limit is None else ranked[:limit]

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        requester: AccessScope | None = None,
        metadata_filter: dict[str, Any] | None = None,
        include_scope_denied: bool = False,
    ) -> list[ScoredKnowledge]:
        """先做元数据 + AccessScope 硬过滤，再对授权集合执行 BM25 + 向量双路召回与 RRF/Rerank。"""
        with self._lock:
            snapshot_items = [
                KnowledgeItem.from_record(copy.deepcopy(self._items[i]))
                for i in self._order
                if i in self._items
            ]
            snapshot_vecs = {
                k: list(v) for k, v in self._vectors.items()
            }

        if not snapshot_items:
            return []

        authorized: list[KnowledgeItem] = []
        denied: list[KnowledgeItem] = []
        for item in snapshot_items:
            if not _matches_metadata_filter(item, metadata_filter):
                continue
            if requester is not None and not item.scope.allows(requester):
                denied.append(item)
                continue
            authorized.append(item)

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            result = [ScoredKnowledge(item=it, score=0.0) for it in authorized]
            if include_scope_denied:
                result.extend(ScoredKnowledge(item=it, score=0.0) for it in denied)
            return result if top_k is None else result[:top_k]

        if not authorized:
            if include_scope_denied:
                return [ScoredKnowledge(item=it, score=0.0) for it in denied]
            return []

        with span(
            "retrieval",
            "hybrid_search",
            authorized_pool=len(authorized),
            scope_prefiltered_denied=len(denied),
        ) as sp:
            bm25_limit = (
                None if top_k is None else max(top_k, self.config.bm25_top_k)
            )
            vec_limit = (
                None if top_k is None else max(top_k, self.config.vector_top_k)
            )
            bm25_ids = (
                self._bm25_rank(
                    cleaned_query,
                    authorized,
                    limit=bm25_limit,
                )
                if self.config.bm25_weight > 0
                else []
            )
            vec_ids: list[str] = []
            if self.config.vector_weight > 0:
                q_vec = self.embedder.embed_texts(
                    [cleaned_query],
                    tenant_id=(requester.tenant_id if requester else None) or "default",
                    user_id=(requester.user_id if requester else None) or "default",
                )[0]
                vec_ids = self._vector_rank(
                    q_vec,
                    authorized,
                    snapshot_vecs,
                    limit=vec_limit,
                )

            fused = reciprocal_rank_fusion(
                [bm25_ids, vec_ids],
                k=self.config.rrf_k,
                weights=[self.config.bm25_weight, self.config.vector_weight],
            )
            by_id = {it.item_id: it for it in authorized}
            ranked = [
                ScoredKnowledge(item=by_id[iid], score=score)
                for iid, score in fused
                if iid in by_id
            ]
            if self.reranker is not None and ranked:
                ranked = self.reranker.rerank(
                    cleaned_query,
                    ranked,
                    top_k=None,
                )
            sp.update(
                bm25_hits=len(bm25_ids),
                vector_hits=len(vec_ids),
                fused_hits=len(ranked),
                reranked=self.reranker is not None,
            )

        if top_k is not None:
            ranked = ranked[:top_k]
        if include_scope_denied and denied:
            ranked.extend(ScoredKnowledge(item=it, score=0.0) for it in denied)
        return ranked
