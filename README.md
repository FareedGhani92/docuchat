# 📄 DocuChat: Chat with Your Documents (Production-Style RAG)

Upload PDFs, Word files, text, CSVs or web pages, then ask questions in plain English. Every answer is **grounded in your documents** and comes with **numbered citations** (file name + page), so users can check where each claim came from.

> **Business use cases:** internal knowledge-base assistant, HR/policy Q&A, legal & contract lookup, customer-support doc search, research-paper assistant.

## ✨ Features

| Feature | Why it matters |
|---|---|
| **Hybrid retrieval** (vector + BM25 keyword search) | Embeddings understand meaning; BM25 catches exact terms like invoice numbers, SKUs and names that embeddings often miss |
| **Reciprocal Rank Fusion** | Merges both result lists into one ranking without tuning weights |
| **Conversational memory** | Follow-up questions ("what about the second one?") are rewritten into standalone search queries |
| **Citations** | Answers cite passages `[1]`, `[2]`; the UI shows source file, page and snippet |
| **Hallucination guard** | The model is told to say "I couldn't find that" when the context has no answer |
| **Multi-format ingestion** | PDF, DOCX, TXT, MD, CSV and URLs |
| **Idempotent ingestion** | Re-uploading a file overwrites its chunks instead of duplicating them |
| **Provider-agnostic** | Runs on **free open-source models**: GPT-OSS via Groq, local FastEmbed embeddings, or 100% offline with Ollama. Switch by changing one env variable |
| **Two interfaces** | Streamlit chat UI + FastAPI REST API (Swagger docs included) |
| **Streaming** | Tokens stream to the UI as they are generated |
| **Tests + Docker** | Offline unit tests (no API key needed) and a Dockerfile |

## 🏗️ Architecture

```
Upload ─► Loader (PDF/DOCX/URL…) ─► RecursiveCharacterTextSplitter ─► Embeddings ─► ChromaDB
                                                                                    │
Question ─► Condense w/ history ─► ┌─ Vector search ─┐                              │
                                   │                 ├─► RRF fusion ─► Top-K ─► LLM ─► Answer + [citations]
                                   └─ BM25 search ───┘
```

**Stack:** LangChain (LCEL) · ChromaDB · BM25 · GPT-OSS via Groq · FastEmbed (bge-small) · FastAPI · Streamlit · Docker

## 🆓 Free open-source models (no OpenAI key needed)
| Part | Default | Cost |
|---|---|---|
| LLM | **GPT-OSS 120B** (open-weight, Apache 2.0) hosted on **Groq** | Free tier, no credit card: https://console.groq.com/keys |
| Embeddings | **BAAI/bge-small-en-v1.5** via FastEmbed, running locally on CPU | Free, no key |
| Alternatives | `groq:qwen/qwen3.6-27b`, `groq:openai/gpt-oss-20b` (faster) | Free tier |
| 100% offline | Install [Ollama](https://ollama.com), `ollama pull qwen3`, then set `CHAT_MODEL=ollama:qwen3` and `pip install langchain-ollama` | Free, runs on your PC |

Change models in `.env` without touching the code.

## 🚀 Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your free GROQ_API_KEY (console.groq.com/keys)

streamlit run streamlit_app.py           # UI  -> http://localhost:8501
uvicorn app.api:app --reload             # API -> http://localhost:8000/docs
```

Ingest from the command line:
```bash
python -m app.ingest --files samples/handbook.pdf --urls https://python.langchain.com/docs/introduction/
```

## 🔌 API

| Method | Endpoint | Body |
|---|---|---|
| POST | `/ingest/files` | multipart files |
| POST | `/ingest/urls` | `{"urls": ["https://..."]}` |
| POST | `/chat` | `{"question": "...", "history": [{"role":"user","content":"..."}]}` |
| GET | `/sources` | list of indexed files with chunk counts |
| DELETE | `/reset` | clears the knowledge base |

## ☁️ Free live demo on Streamlit Community Cloud
1. Push this folder to its own GitHub repo (`.env` is git-ignored, so your key stays private).
2. Go to https://share.streamlit.io → **Create app** → choose the repo → main file `streamlit_app.py`.
3. **Advanced settings → Secrets:**
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Click **Deploy**. You get a link like `https://your-app.streamlit.app` to put on Upwork, Freelancer and your CV.

> The first run downloads the open-source embedding model (~130 MB), so it takes a minute. Later runs are fast.

## 🧪 Tests
```bash
pytest -q     # runs offline with fake embeddings and a fake LLM
```

## 🛣️ Possible extensions (good upsells for clients)
- Cross-encoder reranking (Cohere Rerank / `bge-reranker`)
- Per-user document collections and authentication
- Swap Chroma for Pinecone, Qdrant, pgvector or Weaviate for scale
- RAG evaluation with RAGAS (faithfulness, answer relevance)
- Slack / WhatsApp / website widget front-end
