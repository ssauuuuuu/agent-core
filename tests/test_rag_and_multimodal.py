"""阶段 20（20.1–20.5）混合检索（Hybrid RAG）与多模态解析综合离线回归测试套件。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from agent.artifacts import (
    ArtifactAccessDeniedError,
    ArtifactError,
    ArtifactIntegrityError,
    ImageOCRParser,
    InMemoryObjectBackend,
    LocalSandboxArtifactStore,
    MultimodalParserPipeline,
    ObjectStorageArtifactStore,
    PDFArtifactParser,
    TableArtifactParser,
    TextArtifactParser,
    assert_no_base64_in_history,
    build_vlm_user_message,
    format_history_attachment_note,
)
from agent.data_policy import (
    DataPolicyViolationError,
    DataPurpose,
    EgressRule,
    PolicyAction,
    RuleBasedDataPolicy,
)
from agent.engine.core import Agent
from agent.engine.events import DONE
from agent.llm.capabilities import (
    ModelCapabilityError,
    default_capability_registry,
)
from agent.memory import (
    AccessScope,
    CallableReranker,
    ChunkConfig,
    ClauseChunker,
    DeterministicHashEmbeddingProvider,
    DocumentFormat,
    DocumentIngestor,
    FactUpsertAction,
    HybridKnowledgeStore,
    HybridSearchConfig,
    InMemoryKnowledgeStore,
    InMemorySessionStore,
    IngestionBlockedError,
    JsonFileSessionStore,
    KnowledgeError,
    KnowledgeItem,
    KnowledgePolicy,
    KnowledgeSource,
    LifecycleHandling,
    LongTermMemory,
    MemoryManager,
    RawDocument,
    load_document_from_file,
    select_knowledge,
)
from agent.memory.window import ContextWindowBuilder
from agent.run_store import InMemoryRunStore
from agent.tools import (
    PathEscapeError,
    PathSandbox,
    SecretScrubber,
    ToolContext,
    ToolExecutor,
    ToolRegistry,
)
from tests.conftest import ScriptedLLM


class _SpyEmbedder(DeterministicHashEmbeddingProvider):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.sent_texts: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.sent_texts.extend(texts)
        return super().embed_texts(texts)


def test_clause_chunker_preserves_condition_conclusion_and_hierarchy(tmp_path: Path):
    sop = """---
source_id: sop_coldchain
title: 冷链定责赔付规范
version: "1.0"
---
## 第一章 总则
### 第一条 适用范围
本规范适用于所有干线冷藏车与医药冷链订单。

## 第二章 温控超标定责
### 第2.1条 车厢超温赔付
当车厢温度连续超过 8℃ 达 30 分钟以上，且未启用备用机组时：
1. 承运方承担 100% 直接货损；
2. 扣罚本单运费 20% 违约金；
3. 例外：若属收货方无故拒收超过 2 小时引发，则免除承运方责任。
"""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    md_path = docs_dir / "sop.md"
    md_path.write_text(sop, encoding="utf-8")
    (tmp_path / "outside.md").write_text("forbidden", encoding="utf-8")

    sb = PathSandbox.for_workspace(docs_dir)
    doc = load_document_from_file("sop.md", path_sandbox=sb)
    assert doc.source_id == "sop_coldchain" and doc.version == "1.0"

    with pytest.raises(PathEscapeError):
        load_document_from_file("../outside.md", path_sandbox=sb)

    chunks = ClauseChunker(ChunkConfig(target_chars=120, hard_max_chars=1200)).chunk(doc)
    assert [c.clause_id for c in chunks] == ["第一条", "第2.1条"]
    clause2 = chunks[1]
    assert clause2.chapter_no == "第二章"
    assert "连续超过 8℃ 达 30 分钟" in clause2.text
    assert "100% 直接货损" in clause2.text
    assert "免除承运方责任" in clause2.text
    assert "【第二章 温控超标定责 > 第2.1条 车厢超温赔付】" in clause2.rendered_text


def test_ingestion_version_supersede_three_revoked_policies_and_safe_block():
    store = InMemoryKnowledgeStore()
    ingestor = DocumentIngestor(data_policy=RuleBasedDataPolicy.default_safe())
    scope = AccessScope(tenant_id="t_cold")

    r1 = ingestor.ingest(
        RawDocument(
            source_id="sop_claim",
            title="冷链理赔标准",
            version="1.0",
            scope=scope,
            content="### 第一条 赔付比例\n超温 30 分钟赔付 80%，热线 13812345678。",
        ),
        store,
    )
    assert r1.chunk_count == 1 and r1.revoked_previous_count == 0
    item_v1 = store.get(r1.item_ids[0])
    assert item_v1 is not None and "13812345678" not in item_v1.content

    # 升级 v2.0 自动批量撤回 v1.0
    r2 = ingestor.ingest(
        RawDocument(
            source_id="sop_claim",
            title="冷链理赔标准",
            version="2.0",
            scope=scope,
            content="### 第一条 赔付比例\n超温 15 分钟赔付 100%。",
        ),
        store,
    )
    assert r2.revoked_previous_count == 1

    # EXCLUDE：仅返回 v2.0
    sel_ex = select_knowledge(
        store,
        "超温 赔付比例",
        requester=scope,
        policy=KnowledgePolicy(revoked_handling=LifecycleHandling.EXCLUDE),
    )
    assert [e.ref.version for e in sel_ex.selected] == ["2.0"]
    assert any(r.reason == "revoked" and r.version == "1.0" for r in sel_ex.excluded)

    # ANNOTATE：保留但显式标注 [已撤回:superseded_by:2.0]
    sel_ann = select_knowledge(
        store,
        "超温 赔付比例",
        requester=scope,
        policy=KnowledgePolicy(revoked_handling=LifecycleHandling.ANNOTATE),
    )
    assert any(
        e.ref.status == "revoked_annotated" and "[已撤回:superseded_by:2.0]" in e.rendered_text
        for e in sel_ann.selected
    )

    # FAIL：命中撤回条目直接中止
    with pytest.raises(KnowledgeError) as k_err:
        select_knowledge(
            store,
            "超温 赔付比例",
            requester=scope,
            policy=KnowledgePolicy(revoked_handling=LifecycleHandling.FAIL),
        )
    assert k_err.value.code == "knowledge_revoked"

    # 策略拦截非法 v3.0 时绝不提前撤回线上 v2.0
    blocking_ingestor = DocumentIngestor(
        data_policy=RuleBasedDataPolicy(
            rules=[
                EgressRule(
                    name="block_classified",
                    purposes=(DataPurpose.GENERATION,),
                    text_patterns=(("classified", r"TOP_SECRET"),),
                    action=PolicyAction.BLOCK,
                )
            ]
        )
    )
    with pytest.raises(IngestionBlockedError):
        blocking_ingestor.ingest(
            RawDocument(
                source_id="sop_claim",
                version="3.0",
                scope=scope,
                content="### 第一条 泄密\nTOP_SECRET 禁止入库。",
            ),
            store,
        )
    live_v2 = store.get(r2.item_ids[0])
    assert live_v2 is not None and live_v2.revoked is False


def test_hybrid_store_synonym_bm25_prefilter_rerank_and_embedding_egress():
    secret = "sk-embed-leak-445566"
    embedder = _SpyEmbedder(
        synonym_groups=[
            ("升温", "超温", "温度超标", "制冷故障"),
            ("补偿", "赔付", "理赔"),
        ]
    )
    reranker_seen_tenants: list[str | None] = []

    store = HybridKnowledgeStore(
        embedder,
        data_policy=RuleBasedDataPolicy.default_safe(),
        scrubber=SecretScrubber([secret]),
        reranker=CallableReranker(
            lambda q, item: (
                reranker_seen_tenants.append(item.scope.tenant_id),
                5.0 if item.metadata.get("preferred") else 1.0,
            )[1]
        ),
        config=HybridSearchConfig(bm25_top_k=2, vector_top_k=2),
    )

    # 写入 4 条其他租户干扰项，验证先置 AccessScope 过滤不被挤出 Top-K 且不进入 Reranker
    for idx in range(4):
        store.add(
            KnowledgeItem(
                item_id=f"other_{idx}",
                content="温度超标全额赔付规则",
                source=KnowledgeSource(source_id="other_sop", version="1.0"),
                scope=AccessScope(tenant_id="t_other"),
            )
        )

    store.add(
        KnowledgeItem(
            item_id="a_sem",
            content=f"制冷故障导致温度超标时由承运方理赔（热线 13812345678 密钥 {secret}）。",
            source=KnowledgeSource(source_id="sop_sem", version="2.0"),
            scope=AccessScope(tenant_id="t_a"),
            metadata={"preferred": True},
        )
    )
    store.add(
        KnowledgeItem(
            item_id="a_code",
            content="冷链专案号 CL-2026-889 对应生物制剂专线。",
            source=KnowledgeSource(source_id="sop_code", version="1.0"),
            scope=AccessScope(tenant_id="t_a"),
        )
    )

    # 同义改写问句语义命中 + 跨租户零泄漏至 Reranker
    sel_sem = select_knowledge(
        store,
        "车厢升温怎么补偿",
        requester=AccessScope(tenant_id="t_a"),
    )
    assert sel_sem.selected and sel_sem.selected[0].item.item_id == "a_sem"
    assert all(t == "t_a" for t in reranker_seen_tenants)
    assert any(r.reason == "scope_denied" for r in sel_sem.excluded)

    # 精确编号由 BM25 保底召回
    sel_code = select_knowledge(
        store,
        "CL-2026-889",
        requester=AccessScope(tenant_id="t_a"),
    )
    assert sel_code.selected and sel_code.selected[0].item.item_id == "a_code"

    # 外发给 Embedding 的文本全程已脱敏（无手机号与密钥原文）
    assert all("13812345678" not in t and secret not in t for t in embedder.sent_texts)

    # DataPurpose.EMBEDDING 阻断策略拦截
    blocked_store = HybridKnowledgeStore(
        _SpyEmbedder(),
        data_policy=RuleBasedDataPolicy(
            rules=[
                EgressRule(
                    name="block_embed_secret",
                    purposes=(DataPurpose.EMBEDDING,),
                    text_patterns=(("secret", r"FORBIDDEN_EMBED"),),
                    action=PolicyAction.BLOCK,
                )
            ]
        ),
    )
    with pytest.raises(DataPolicyViolationError):
        blocked_store.add(
            KnowledgeItem(
                item_id="blk",
                content="FORBIDDEN_EMBED 内容",
                source=KnowledgeSource(source_id="s_blk", version="1.0"),
            )
        )


def test_l3_long_term_memory_semantic_recall_dedup_conflict_merge_and_ttl(tmp_path: Path):
    embedder = DeterministicHashEmbeddingProvider(
        synonym_groups=[
            ("收货时间", "配送窗口", "送货时段"),
            ("简洁", "精炼", "不要啰嗦"),
        ],
        concept_weight=4.0,
    )
    store_path = tmp_path / "l3_facts.json"
    now = 1_750_000_000.0
    ltm = LongTermMemory(
        path=store_path,
        embedding_provider=embedder,
        data_policy=RuleBasedDataPolicy.default_safe(),
    )

    assert ltm.upsert_fact("u1", "回答请保持简洁精炼", now=now).action is FactUpsertAction.INSERTED
    r_dup = ltm.upsert_fact("u1", "回答请保持简洁精炼不要啰嗦", now=now + 5)
    assert r_dup.action in (FactUpsertAction.DEDUP_MERGED, FactUpsertAction.CONFLICT_MERGED)
    assert len(ltm.all("u1", now=now + 5)) == 1

    ltm.upsert_fact("u1", "收货时间为周一上午", key="slot", now=now + 10)
    r_merge = ltm.upsert_fact("u1", "收货时间改为周四下午", key="slot", now=now + 20)
    assert r_merge.action is FactUpsertAction.CONFLICT_MERGED
    assert r_merge.replaced_text == "收货时间为周一上午"

    ltm.upsert_fact("u1", "本周临时联系备机", ttl_seconds=30, now=now + 20)
    assert len(ltm.all("u1", now=now + 30)) == 3
    assert len(ltm.all("u1", now=now + 60)) == 2  # 过期自动剔除

    # 跨会话重载 + 同义检索命中 + ContextSourceRef 溯源
    reloaded = LongTermMemory(path=store_path, embedding_provider=embedder)
    hits = reloaded.search("u1", "配送窗口是什么时候", top_k=1, now=now + 60)
    assert hits and "周四下午" in hits[0]
    refs = reloaded.search_source_refs("u1", "配送窗口是什么时候", top_k=1, now=now + 60)
    assert len(refs) == 1 and refs[0].layer == "L3_FACT"


def test_artifact_stores_integrity_scope_multimodal_parsers_and_vision_gate(tmp_path: Path):
    scope_a = AccessScope(tenant_id="t_a")
    scope_b = AccessScope(tenant_id="t_b")
    img_bytes = b"\x89PNG\r\n\x1a\n" + b"CARGO_BOX_DAMAGE" * 16

    local_store = LocalSandboxArtifactStore(tmp_path / "local_art")
    obj_store = ObjectStorageArtifactStore(InMemoryObjectBackend(), bucket="rag-art")

    img_ref = local_store.put(
        img_bytes,
        kind="image",
        media_type="image/png",
        scope=scope_a,
        filename="damage.png",
    )
    csv_ref = obj_store.put(
        "车牌,温度,司机手机\n沪A001,11.5℃,13912345678\n".encode("utf-8"),
        kind="table",
        media_type="text/csv",
        scope=scope_a,
        filename="temp.csv",
    )
    pdf_ref = local_store.put(
        b"%PDF-1.4 sample",
        kind="document",
        media_type="application/pdf",
        scope=scope_a,
        filename="waybill.pdf",
    )

    # 越权租户拒绝读取产物
    with pytest.raises(ArtifactAccessDeniedError):
        local_store.read_bytes(img_ref.artifact_id, requester=scope_b)
    with pytest.raises(ArtifactAccessDeniedError):
        obj_store.read_bytes(csv_ref.artifact_id, requester=scope_b)

    # 篡改磁盘产物触发 SHA-256 完整性报错
    bin_path = tmp_path / "local_art" / f"{img_ref.artifact_id}.bin"
    raw_orig = bin_path.read_bytes()
    bin_path.write_bytes(raw_orig + b"X")
    with pytest.raises(ArtifactIntegrityError):
        local_store.read_bytes(img_ref.artifact_id, requester=scope_a)
    bin_path.write_bytes(raw_orig)

    # OCR / PDF / CSV 多模态前置解析 + 脱敏
    ocr_secret = "sk-waybill-secret-9988"
    pipeline = MultimodalParserPipeline(
        parsers=[
            ImageOCRParser(
                lambda b, mt: f"照片识别：冷柜显示 11.8℃，值班手机 13800138000，密钥 {ocr_secret}"
            ),
            PDFArtifactParser(extractor=lambda b: "运单确认：冻品软化，客户签注异常。"),
            TableArtifactParser(),
            TextArtifactParser(),
        ],
        data_policy=RuleBasedDataPolicy.default_safe(),
        scrubber=SecretScrubber([ocr_secret]),
    )
    p_img = pipeline.parse_artifact(local_store, img_ref.artifact_id, requester=scope_a)
    p_csv = pipeline.parse_artifact(obj_store, csv_ref.artifact_id, requester=scope_a)
    p_pdf = pipeline.parse_artifact(local_store, pdf_ref.artifact_id, requester=scope_a)

    assert "11.8℃" in p_img.extracted_text and "13800138000" not in p_img.extracted_text and ocr_secret not in p_img.extracted_text
    assert "11.5℃" in p_csv.extracted_text and "13912345678" not in p_csv.extracted_text
    assert "冻品软化" in p_pdf.extracted_text

    # vision 能力门禁：deepseek-chat 无 vision 能力被拦截，gpt-4o 放行
    cap_reg = default_capability_registry()
    with pytest.raises(ModelCapabilityError):
        build_vlm_user_message(
            "分析这张图",
            artifact_refs=[img_ref],
            store=local_store,
            model="deepseek-chat",
            capability_registry=cap_reg,
            requester=scope_a,
        )

    vlm_msg = build_vlm_user_message(
        "分析照片 13800138000",
        artifact_refs=[img_ref],
        store=local_store,
        model="gpt-4o",
        capability_registry=cap_reg,
        requester=scope_a,
        data_policy=RuleBasedDataPolicy.default_safe(),
    )
    assert "13800138000" not in vlm_msg["content"][0]["text"]
    assert vlm_msg["content"][1]["type"] == "image_url"

    # 对话历史仅存 ArtifactRef 指针，禁止 Base64 落历史
    safe_hist = [{"role": "user", "content": format_history_attachment_note([img_ref])}]
    assert_no_base64_in_history(safe_hist)
    with pytest.raises(ArtifactError):
        assert_no_base64_in_history([vlm_msg])


async def test_e2e_agent_hybrid_rag_multimodal_provenance_and_clean_session_history(
    tmp_path: Path,
):
    """端到端验收：图文单据以 ArtifactRef 流转 + 混合 RAG 命中新版条款 + [source_id@version] 溯源 + 会话零 Base64。"""
    scope = AccessScope(tenant_id="t_cold", user_id="u_qa")
    embedder = DeterministicHashEmbeddingProvider(
        synonym_groups=[
            ("升温", "超温", "温度超标", "11.8℃"),
            ("赔付", "补偿", "理赔"),
        ]
    )
    kb = HybridKnowledgeStore(embedder, data_policy=RuleBasedDataPolicy.default_safe())
    ingestor = DocumentIngestor(data_policy=RuleBasedDataPolicy.default_safe())

    ingestor.ingest(
        RawDocument(
            source_id="sop_cold",
            title="冷链理赔规范",
            version="1.0",
            scope=scope,
            content="### 第一条 超温赔付\n温度超标赔付 50%。",
        ),
        kb,
    )
    ingestor.ingest(
        RawDocument(
            source_id="sop_cold",
            title="冷链理赔规范",
            version="2.0",
            scope=scope,
            content="### 第一条 超温赔付\n温度超标赔付 100%，并全额退运费。",
        ),
        kb,
    )

    art_store = LocalSandboxArtifactStore(tmp_path / "art")
    photo_ref = art_store.put(
        b"\x89PNG\r\n\x1a\n" + b"COLDCHAIN_IMG" * 12,
        kind="image",
        media_type="image/png",
        scope=scope,
        filename="temp_alarm.png",
    )
    pipeline = MultimodalParserPipeline(
        parsers=[ImageOCRParser(lambda b, mt: "现场照片：车厢温度 11.8℃，司机手机 13812345678")],
        data_policy=RuleBasedDataPolicy.default_safe(),
    )
    parsed = pipeline.parse_artifact(art_store, photo_ref.artifact_id, requester=scope)
    kb.add(parsed.to_knowledge_item(ref=photo_ref, scope=scope))

    session_store = JsonFileSessionStore(tmp_path / "sessions")
    memory = MemoryManager(
        store=session_store,
        window=ContextWindowBuilder(),
        knowledge_store=kb,
    )
    llm = ScriptedLLM(["根据 [sop_cold@2.0] 与现场记录，本次升温按 100% 赔付。"])
    agent = Agent(
        llm=llm,
        memory=memory,
        executor=ToolExecutor(ToolRegistry()),
        system_prompt="你是冷链理赔专家",
        run_store=InMemoryRunStore(),
    )

    user_msg = (
        "车厢升温现场单据如下，应如何补偿？\n"
        + format_history_attachment_note([photo_ref])
    )
    events = [
        ev
        async for ev in agent.chat_stream(
            "s_rag_mm",
            user_msg,
            user_id="u_qa",
            tool_ctx=ToolContext(user_id="u_qa", tenant_id="t_cold"),
        )
    ]
    assert any(e.type == DONE for e in events)

    # 校验发给大模型的上下文含 [sop_cold@2.0] 溯源、不含被撤回的 v1.0 与明文手机号
    prompt_blob = json.dumps(llm.requests, ensure_ascii=False)
    assert "[sop_cold@2.0]" in prompt_blob
    assert "[sop_cold@1.0]" not in prompt_blob
    assert "13812345678" not in prompt_blob

    # 校验落盘的会话 JSON 不含任何 Base64 图片数据，仅存 ArtifactRef 指针
    saved_state = await session_store.load("s_rag_mm")
    dumped_msgs = [m.to_dict() for m in saved_state.messages]
    assert_no_base64_in_history(dumped_msgs)
    assert photo_ref.artifact_id in json.dumps(dumped_msgs, ensure_ascii=False)
