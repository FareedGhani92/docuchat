"""Central configuration. Every setting can be overridden with an environment variable."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "docuchat")

# Free open-source models via Groq (free key: https://console.groq.com/keys), e.g.
#   "groq:openai/gpt-oss-120b"  (default)   "groq:qwen/qwen3.6-27b"   "groq:openai/gpt-oss-20b" (faster)
# Fully offline with Ollama (https://ollama.com): "ollama:qwen3"  (pip install langchain-ollama)
CHAT_MODEL = os.getenv("CHAT_MODEL", "groq:openai/gpt-oss-120b")
# Local open-source embeddings, no API key needed
EMBED_MODEL = os.getenv("EMBED_MODEL", "fastembed:BAAI/bge-small-en-v1.5")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "5"))


def get_llm(temperature: float = 0.0):
    from langchain.chat_models import init_chat_model

    return init_chat_model(CHAT_MODEL, temperature=temperature)


def get_embeddings():
    if EMBED_MODEL.startswith("fastembed:"):
        from app.embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(EMBED_MODEL.split(":", 1)[1])
    from langchain.embeddings import init_embeddings  # e.g. "ollama:nomic-embed-text"

    return init_embeddings(EMBED_MODEL)
