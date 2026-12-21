"""High-level RAG pipeline: indexing, retrieval, and grounded generation."""

from __future__ import annotations

from pathlib import Path
from typing import Generator, List, Optional, Tuple

from config import CHAT_MODEL, DOCS_DIR, EMBED_MODEL, SUPPORTED_EXTENSIONS, TOP_K
from loaders import load_document
from ollama_client import chat, chat_stream, embed_texts
from vector_store import LocalVectorStore, SearchResult

SYSTEM_PROMPT = """You are an internal study assistant.
Answer the user's question using ONLY the provided context excerpts from their internal documents.

Rules:
- Be clear, structured, and accurate.
- Cite your sources inline using the format [Source: filename, location].
- If the context does not contain enough information to answer, clearly say:
  "I couldn't find enough information in the indexed documents to answer that."
- Never fabricate facts, numbers, or citations that are not in the context."""


def index_file(
    path: Path,
    store: Optional[LocalVectorStore] = None,
    embed_model: str = EMBED_MODEL,
    force: bool = False,
) -> Tuple[str, int]:
    """
    Index a single file into the local vector store.
    Returns (status, chunk_count) where status is 'indexed', 'skipped', or 'empty'.
    """
    store = store or LocalVectorStore()
    file_hash = store.file_sha256(path)

    if not force and store.get_document_hash(path.name) == file_hash:
        return "skipped", 0

    chunks = load_document(path)
    if not chunks:
        return "empty", 0

    embeddings = embed_texts([c.text for c in chunks], model=embed_model)
    count = store.upsert_document(
        filename=path.name,
        file_hash=file_hash,
        chunks=chunks,
        embeddings=embeddings,
    )
    return "indexed", count


def index_directory(
    docs_dir: Path = DOCS_DIR,
    store: Optional[LocalVectorStore] = None,
    embed_model: str = EMBED_MODEL,
    force: bool = False,
) -> List[Tuple[str, str, int]]:
    """Index all supported files inside docs_dir. Returns list of (filename, status, chunks)."""
    store = store or LocalVectorStore()
    docs_dir = Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(
        p
        for p in docs_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and not p.name.startswith("~$")  # ignore temporary Office lock files
    )

    summary: List[Tuple[str, str, int]] = []
    for file_path in files:
        status, count = index_file(
            path=file_path,
            store=store,
            embed_model=embed_model,
            force=force,
        )
        summary.append((file_path.name, status, count))
    return summary


def retrieve(
    question: str,
    store: Optional[LocalVectorStore] = None,
    embed_model: str = EMBED_MODEL,
    top_k: int = TOP_K,
) -> List[SearchResult]:
    """Embed the user question and retrieve the top_k matching document chunks."""
    store = store or LocalVectorStore()
    query_embedding = embed_texts([question], model=embed_model)[0]
    return store.search(query_embedding=query_embedding, top_k=top_k)


def _build_messages(
    question: str,
    results: List[SearchResult],
    history: Optional[List[dict]] = None,
) -> List[dict]:
    context_blocks = []
    for idx, r in enumerate(results, start=1):
        context_blocks.append(
            f"[{idx}] Source: {r.source} ({r.location})\n{r.text}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    messages: List[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Include recent conversation turns (last 6 messages) for follow-up questions
    if history:
        for turn in history[-6:]:
            if turn.get("role") in {"user", "assistant"}:
                messages.append({"role": turn["role"], "content": turn["content"]})

    user_prompt = (
        f"Context from internal documents:\n\n{context_text}\n\n"
        f"Question: {question}"
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def answer_question(
    question: str,
    store: Optional[LocalVectorStore] = None,
    chat_model: str = CHAT_MODEL,
    embed_model: str = EMBED_MODEL,
    top_k: int = TOP_K,
    history: Optional[List[dict]] = None,
) -> Tuple[str, List[SearchResult]]:
    """Retrieve relevant chunks and return (answer_text, sources)."""
    results = retrieve(question, store=store, embed_model=embed_model, top_k=top_k)
    if not results:
        return (
            "No documents are indexed yet. Add PDF, Word, Excel, or CSV files and run ingestion first.",
            [],
        )
    messages = _build_messages(question, results, history=history)
    answer = chat(messages=messages, model=chat_model)
    return answer, results


def answer_question_stream(
    question: str,
    store: Optional[LocalVectorStore] = None,
    chat_model: str = CHAT_MODEL,
    embed_model: str = EMBED_MODEL,
    top_k: int = TOP_K,
    history: Optional[List[dict]] = None,
) -> Tuple[Generator[str, None, None], List[SearchResult]]:
    """Retrieve relevant chunks and return (token_generator, sources)."""
    results = retrieve(question, store=store, embed_model=embed_model, top_k=top_k)
    if not results:
        def _empty() -> Generator[str, None, None]:
            yield "No documents are indexed yet. Upload or index files first."
        return _empty(), []

    messages = _build_messages(question, results, history=history)
    return chat_stream(messages=messages, model=chat_model), results
