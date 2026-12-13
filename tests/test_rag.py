"""Offline tests: no API key needed (uses fake embeddings + a fake LLM)."""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.ingest import split_documents
from app.rag import HybridRetriever, RAGPipeline, reciprocal_rank_fusion


def _doc(text, cid):
    return Document(page_content=text, metadata={"chunk_id": cid, "source": "t.txt"})


def test_rrf_prefers_documents_ranked_well_in_both_lists():
    a, b, c = _doc("a", "a"), _doc("b", "b"), _doc("c", "c")
    fused = reciprocal_rank_fusion([[a, b, c], [b, a, c]])
    assert {fused[0].page_content, fused[1].page_content} == {"a", "b"}
    assert fused[-1].page_content == "c"


def _store(tmp_path):
    vs = Chroma(collection_name="test", embedding_function=DeterministicFakeEmbedding(size=64),
                persist_directory=str(tmp_path))
    docs = [Document(page_content=t, metadata={"source": "policy.txt"}) for t in [
        "Invoice INV-2291 was paid on 3 March.",
        "Our refund window is 30 days from delivery.",
        "Support is available Monday to Friday, 9am to 5pm.",
    ]]
    chunks = split_documents(docs)
    vs.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return vs


def test_hybrid_retriever_finds_exact_keyword(tmp_path):
    vs = _store(tmp_path)
    results = HybridRetriever(vs, k=2).invoke("INV-2291")
    assert any("INV-2291" in d.page_content for d in results)


def test_pipeline_returns_answer_and_sources(tmp_path):
    vs = _store(tmp_path)
    llm = FakeListChatModel(responses=["The refund window is 30 days [1]."])
    out = RAGPipeline(vectorstore=vs, llm=llm, k=2).ask("How long is the refund window?")
    assert "30 days" in out["answer"]
    assert len(out["sources"]) == 2
