"""Streamlit web UI for the 100% local internal study RAG assistant."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import CHAT_MODEL, DOCS_DIR, EMBED_MODEL, TOP_K
from ollama_client import OllamaError, check_health
from rag import answer_question_stream, index_directory, index_file
from vector_store import LocalVectorStore

st.set_page_config(page_title="Local Study RAG", page_icon="📚", layout="wide")

DOCS_DIR.mkdir(parents=True, exist_ok=True)
store = LocalVectorStore()

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: Status, Models, Uploads, Indexed Docs ---
with st.sidebar:
    st.title("📚 Local Study RAG")
    st.caption("100% offline — powered by Ollama + SQLite")

    ok, installed_models, status_msg = check_health()
    if ok:
        st.success(status_msg)
    else:
        st.error(status_msg)

    st.subheader("Model Settings")
    chat_options = [m for m in installed_models if "embed" not in m.lower()] or [CHAT_MODEL]
    default_chat_idx = (
        next((i for i, m in enumerate(chat_options) if m.startswith(CHAT_MODEL)), 0)
    )
    selected_chat_model = st.selectbox("Chat Model", options=chat_options, index=default_chat_idx)

    embed_options = [m for m in installed_models if "embed" in m.lower()] or [EMBED_MODEL]
    default_embed_idx = (
        next((i for i, m in enumerate(embed_options) if m.startswith(EMBED_MODEL)), 0)
    )
    selected_embed_model = st.selectbox("Embedding Model", options=embed_options, index=default_embed_idx)

    top_k = st.slider("Context Chunks (Top-K)", min_value=2, max_value=12, value=TOP_K)

    st.divider()
    st.subheader("Upload Study Files")
    uploaded_files = st.file_uploader(
        "PDF, Word, Excel, or CSV",
        type=["pdf", "docx", "xlsx", "xlsm", "csv"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Index Uploaded Files", type="primary", use_container_width=True):
        with st.spinner("Extracting text and generating local embeddings..."):
            try:
                for uf in uploaded_files:
                    dest = DOCS_DIR / uf.name
                    dest.write_bytes(uf.getbuffer())
                    status, count = index_file(
                        dest, store=store, embed_model=selected_embed_model, force=True
                    )
                    st.toast(f"{uf.name}: {status} ({count} chunks)")
                st.rerun()
            except OllamaError as exc:
                st.error(str(exc))

    if st.button("Scan docs/ Folder", use_container_width=True):
        with st.spinner("Scanning docs/ folder..."):
            try:
                summary = index_directory(
                    DOCS_DIR, store=store, embed_model=selected_embed_model
                )
                indexed = sum(1 for _, status, _ in summary if status == "indexed")
                st.toast(f"Scanned {len(summary)} files ({indexed} newly indexed).")
                st.rerun()
            except OllamaError as exc:
                st.error(str(exc))

    st.divider()
    docs = store.list_documents()
    st.subheader(f"Indexed Documents ({len(docs)})")
    st.caption(f"Total chunks stored: {store.total_chunks()}")

    if not docs:
        st.info("No documents indexed yet. Upload files above or drop them into `docs/`.")
    else:
        for d in docs:
            col1, col2 = st.columns([4, 1])
            col1.markdown(f"**{d['filename']}**  \n`{d['chunk_count']} chunks`")
            if col2.button("🗑️", key=f"del_{d['filename']}", help=f"Remove {d['filename']} from index"):
                store.delete_document(d["filename"])
                file_path = DOCS_DIR / d["filename"]
                if file_path.exists():
                    file_path.unlink()
                st.rerun()

    if st.session_state.messages and st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Area ---
st.header("Ask Questions About Your Internal Studies")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for idx, s in enumerate(msg["sources"], start=1):
                    st.markdown(f"**[{idx}] {s['source']} — {s['location']}** (similarity: `{s['score']:.3f}`)")
                    st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

if prompt := st.chat_input("Ask a question about your uploaded study documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            token_stream, results = answer_question_stream(
                question=prompt,
                store=store,
                chat_model=selected_chat_model,
                embed_model=selected_embed_model,
                top_k=top_k,
                history=history,
            )
            full_response = st.write_stream(token_stream)

            sources_payload = [
                {
                    "source": r.source,
                    "location": r.location,
                    "score": r.score,
                    "text": r.text,
                }
                for r in results
            ]

            if sources_payload:
                with st.expander(f"Sources ({len(sources_payload)})"):
                    for idx, s in enumerate(sources_payload, start=1):
                        st.markdown(
                            f"**[{idx}] {s['source']} — {s['location']}** (similarity: `{s['score']:.3f}`)"
                        )
                        st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources_payload,
                }
            )
        except OllamaError as exc:
            st.error(str(exc))
