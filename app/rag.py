"""RAG pipeline: conversational query rewriting + hybrid retrieval (vector + BM25)
fused with Reciprocal Rank Fusion + grounded answers with numbered citations."""
from __future__ import annotations

from typing import Iterator

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app import config
from app.ingest import get_vectorstore

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Given the chat history and a follow-up question, rewrite the follow-up "
                   "as a standalone question that can be understood without the history. "
                   "Return only the rewritten question."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a precise assistant that answers questions about the user's documents.\n"
         "Rules:\n"
         "- Use ONLY the numbered context passages below.\n"
         "- Cite every claim with the passage number in square brackets, e.g. [1] or [2][3].\n"
         "- If the answer is not in the context, say \"I couldn't find that in the documents.\"\n"
         "- Be concise and use bullet points for lists.\n\n"
         "Context:\n{context}"),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """Merge several ranked lists. A document's score is sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = doc.metadata.get("chunk_id") or doc.page_content[:200]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            by_key.setdefault(key, doc)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [by_key[key] for key in ordered]


class HybridRetriever:
    """Dense (embeddings) + sparse (BM25 keyword) retrieval, fused with RRF.
    BM25 catches exact terms (IDs, names, codes) that embeddings often miss."""

    def __init__(self, vectorstore, k: int = 5):
        self.vs = vectorstore
        self.k = k
        self._bm25: BM25Retriever | None = None
        self._indexed_count = -1

    def _get_bm25(self) -> BM25Retriever | None:
        data = self.vs.get(include=["documents", "metadatas"])
        n = len(data["ids"])
        if n == 0:
            return None
        if n != self._indexed_count:  # rebuild only when the corpus changed
            docs = [Document(page_content=t, metadata=m or {}) for t, m in zip(data["documents"], data["metadatas"])]
            self._bm25 = BM25Retriever.from_documents(docs, k=self.k * 2)
            self._indexed_count = n
        return self._bm25

    def invoke(self, query: str) -> list[Document]:
        bm25 = self._get_bm25()
        if bm25 is None:
            return []
        dense = self.vs.similarity_search(query, k=self.k * 2)
        sparse = bm25.invoke(query)
        return reciprocal_rank_fusion([dense, sparse])[: self.k]


def to_messages(history: list[dict] | None):
    msgs = []
    for turn in history or []:
        cls = HumanMessage if turn["role"] == "user" else AIMessage
        msgs.append(cls(content=turn["content"]))
    return msgs


def format_context(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, start=1):
        page = d.metadata.get("page")
        loc = f", page {page + 1}" if isinstance(page, int) else ""
        parts.append(f"[{i}] (source: {d.metadata.get('source', 'unknown')}{loc})\n{d.page_content}")
    return "\n\n".join(parts)


def sources_payload(docs: list[Document]) -> list[dict]:
    out = []
    for i, d in enumerate(docs, start=1):
        page = d.metadata.get("page")
        out.append({
            "id": i,
            "source": d.metadata.get("source", "unknown"),
            "page": page + 1 if isinstance(page, int) else None,
            "snippet": d.page_content[:300],
        })
    return out


class RAGPipeline:
    def __init__(self, vectorstore=None, llm=None, k: int = config.TOP_K):
        self.vs = vectorstore or get_vectorstore()
        self.retriever = HybridRetriever(self.vs, k=k)
        self.llm = llm or config.get_llm()
        self.condense_chain = CONDENSE_PROMPT | self.llm | StrOutputParser()
        self.answer_chain = ANSWER_PROMPT | self.llm | StrOutputParser()

    def standalone_question(self, question: str, history: list[dict] | None) -> str:
        if not history:
            return question
        return self.condense_chain.invoke({"question": question, "history": to_messages(history)})

    def _prepare(self, question: str, history: list[dict] | None):
        search_query = self.standalone_question(question, history)
        docs = self.retriever.invoke(search_query)
        inputs = {
            "context": format_context(docs) if docs else "(no documents found)",
            "question": question,
            "history": to_messages(history)[-6:],  # keep the prompt small
        }
        return docs, inputs

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        docs, inputs = self._prepare(question, history)
        if not docs:
            return {"answer": "The knowledge base is empty. Upload some documents first.", "sources": []}
        return {"answer": self.answer_chain.invoke(inputs), "sources": sources_payload(docs)}

    def stream(self, question: str, history: list[dict] | None = None) -> tuple[Iterator[str], list[dict]]:
        docs, inputs = self._prepare(question, history)
        if not docs:
            return iter(["The knowledge base is empty. Upload some documents first."]), []
        return self.answer_chain.stream(inputs), sources_payload(docs)
