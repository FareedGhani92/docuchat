"""FastAPI backend. Run: uvicorn app.api:app --reload  ->  docs at http://localhost:8000/docs"""
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, HttpUrl

from app import ingest as ing
from app.rag import RAGPipeline

app = FastAPI(title="DocuChat RAG API", version="1.0.0")
_pipeline: RAGPipeline | None = None


def pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


class ChatTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []


class UrlRequest(BaseModel):
    urls: list[HttpUrl]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest/files")
async def ingest_files(files: list[UploadFile] = File(...)):
    tmp = Path(tempfile.mkdtemp())
    try:
        paths = []
        for f in files:
            if not f.filename.lower().endswith(ing.SUPPORTED_EXTENSIONS):
                raise HTTPException(400, f"Unsupported file: {f.filename}")
            dest = tmp / Path(f.filename).name
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            paths.append(dest)
        n = ing.ingest(files=paths, vectorstore=pipeline().vs)
        return {"chunks_added": n}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/ingest/urls")
def ingest_urls(req: UrlRequest):
    n = ing.ingest(urls=[str(u) for u in req.urls], vectorstore=pipeline().vs)
    return {"chunks_added": n}


@app.post("/chat")
def chat(req: ChatRequest):
    return pipeline().ask(req.question, [t.model_dump() for t in req.history])


@app.get("/sources")
def sources():
    return ing.list_sources(pipeline().vs)


@app.delete("/reset")
def reset():
    ing.reset(pipeline().vs)
    return {"status": "knowledge base cleared"}
