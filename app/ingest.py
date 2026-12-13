"""Document ingestion: load -> split -> embed -> store in Chroma.

CLI usage:
    python -m app.ingest --files docs/a.pdf docs/b.docx --urls https://example.com/page
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config

LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".md": lambda p: TextLoader(p, encoding="utf-8"),
    ".csv": lambda p: CSVLoader(p, encoding="utf-8"),
}
SUPPORTED_EXTENSIONS = tuple(LOADERS)


def load_file(path: str | Path) -> list[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in LOADERS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}")
    docs = LOADERS[ext](str(path)).load()
    for d in docs:
        d.metadata["source"] = path.name
    return docs


def load_url(url: str) -> list[Document]:
    docs = WebBaseLoader(url).load()
    for d in docs:
        d.metadata["source"] = url
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        # Stable id: re-ingesting the same file overwrites instead of duplicating.
        raw = f"{c.metadata.get('source')}|{c.metadata.get('page', '')}|{i}|{c.page_content[:100]}"
        c.metadata["chunk_id"] = hashlib.sha1(raw.encode()).hexdigest()[:16]
    return chunks


def get_vectorstore(embeddings=None) -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings or config.get_embeddings(),
        persist_directory=config.CHROMA_DIR,
    )


def ingest(files: list[str] | None = None, urls: list[str] | None = None, vectorstore: Chroma | None = None) -> int:
    """Ingest files and URLs. Returns the number of chunks stored."""
    docs: list[Document] = []
    for f in files or []:
        docs.extend(load_file(f))
    for u in urls or []:
        docs.extend(load_url(u))
    if not docs:
        return 0
    chunks = split_documents(docs)
    vs = vectorstore or get_vectorstore()
    vs.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return len(chunks)


def list_sources(vectorstore: Chroma | None = None) -> dict[str, int]:
    """Return {source_name: chunk_count} for everything in the store."""
    vs = vectorstore or get_vectorstore()
    metas = vs.get(include=["metadatas"])["metadatas"]
    counts: dict[str, int] = {}
    for m in metas:
        src = (m or {}).get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return counts


def reset(vectorstore: Chroma | None = None) -> None:
    vs = vectorstore or get_vectorstore()
    vs.reset_collection()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base")
    parser.add_argument("--files", nargs="*", default=[])
    parser.add_argument("--urls", nargs="*", default=[])
    args = parser.parse_args()
    n = ingest(args.files, args.urls)
    print(f"Ingested {n} chunks into '{config.COLLECTION_NAME}'.")
