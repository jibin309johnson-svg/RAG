#!/usr/bin/env python3
"""Command-line interface for asking questions against your local study documents."""

from __future__ import annotations

import argparse
import sys

from config import CHAT_MODEL, EMBED_MODEL, TOP_K
from ollama_client import OllamaError, check_health
from rag import answer_question_stream
from vector_store import LocalVectorStore


def ask_once(
    question: str,
    store: LocalVectorStore,
    chat_model: str,
    embed_model: str,
    top_k: int,
    history: list[dict],
) -> str:
    stream, sources = answer_question_stream(
        question=question,
        store=store,
        chat_model=chat_model,
        embed_model=embed_model,
        top_k=top_k,
        history=history,
    )

    print("\nAssistant:\n", end="", flush=True)
    chunks_out: list[str] = []
    for token in stream:
        print(token, end="", flush=True)
        chunks_out.append(token)
    print("\n")

    if sources:
        print("Sources:")
        for idx, s in enumerate(sources, start=1):
            print(f"  [{idx}] {s.source} — {s.location} (score: {s.score:.3f})")
        print()

    return "".join(chunks_out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask questions over your locally indexed PDF, Word, Excel, and CSV study files."
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Optional one-shot question. Omit to start an interactive chat session.",
    )
    parser.add_argument("--model", default=CHAT_MODEL, help=f"Ollama chat model (default: {CHAT_MODEL}).")
    parser.add_argument("--embed-model", default=EMBED_MODEL, help=f"Ollama embedding model (default: {EMBED_MODEL}).")
    parser.add_argument("--top-k", type=int, default=TOP_K, help=f"Chunks to retrieve (default: {TOP_K}).")
    args = parser.parse_args()

    ok, _, msg = check_health()
    if not ok:
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    store = LocalVectorStore()
    docs = store.list_documents()
    if not docs:
        print("No documents indexed yet. Put files in ./docs and run: python ingest.py")
        return 1

    history: list[dict] = []

    try:
        if args.question:
            ask_once(args.question, store, args.model, args.embed_model, args.top_k, history)
            return 0

        print(f"Local Study RAG CLI ({len(docs)} docs, {store.total_chunks()} chunks | model: {args.model})")
        print("Type your question, or type 'docs' to list indexed files, 'clear' to reset chat, 'exit' to quit.\n")

        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                print("Bye!")
                break
            if question.lower() == "docs":
                for d in store.list_documents():
                    print(f"  - {d['filename']} ({d['chunk_count']} chunks)")
                print()
                continue
            if question.lower() == "clear":
                history.clear()
                print("Chat history cleared.\n")
                continue

            answer = ask_once(question, store, args.model, args.embed_model, args.top_k, history)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": answer})

        return 0
    except OllamaError as exc:
        print(f"\nOllama error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
