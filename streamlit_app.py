"""Streamlit UI. Run: streamlit run streamlit_app.py"""
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from app import ingest as ing
from app.rag import RAGPipeline

st.set_page_config(page_title="DocuChat - Chat with your documents", page_icon="📄", layout="wide")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


rag = get_pipeline()

# ---------------- Sidebar: knowledge base ----------------
with st.sidebar:
    st.header("📚 Knowledge base")
    uploads = st.file_uploader(
        "Upload documents", type=[e.strip(".") for e in ing.SUPPORTED_EXTENSIONS], accept_multiple_files=True
    )
    url_text = st.text_area("…or paste URLs (one per line)")
    if st.button("Ingest", type="primary", use_container_width=True):
        tmp = Path(tempfile.mkdtemp())
        try:
            paths = []
            for up in uploads or []:
                p = tmp / up.name
                p.write_bytes(up.getbuffer())
                paths.append(p)
            urls = [u.strip() for u in url_text.splitlines() if u.strip()]
            with st.spinner("Reading, chunking and embedding…"):
                n = ing.ingest(files=paths, urls=urls, vectorstore=rag.vs)
            st.success(f"Added {n} chunks.")
        except Exception as e:  # show friendly error in the UI
            st.error(str(e))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    sources = ing.list_sources(rag.vs)
    st.subheader(f"Indexed sources ({len(sources)})")
    for name, count in sources.items():
        st.caption(f"• {name} — {count} chunks")
    if sources and st.button("🗑️ Clear knowledge base", use_container_width=True):
        ing.reset(rag.vs)
        st.session_state.messages = []
        st.rerun()

# ---------------- Chat ----------------
st.title("📄 DocuChat")
st.caption("Hybrid search (semantic + keyword) • answers grounded in your files • numbered citations")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    page = f" (p. {s['page']})" if s["page"] else ""
                    st.markdown(f"**[{s['id']}] {s['source']}{page}**  \n{s['snippet']}…")

if question := st.chat_input("Ask a question about your documents"):
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        stream, srcs = rag.stream(question, history)
        answer = st.write_stream(stream)
        if srcs:
            with st.expander("Sources"):
                for s in srcs:
                    page = f" (p. {s['page']})" if s["page"] else ""
                    st.markdown(f"**[{s['id']}] {s['source']}{page}**  \n{s['snippet']}…")
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": srcs})
