#!/usr/bin/env python3
"""CLI script to index PDF, Word, Excel, and CSV documents into the local RAG store."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import DOCS_DIR, EMBED_MODEL
from ollama_client import OllamaError, check_health
from rag import index_directory, index_file
from vector_store import LocalVectorStore


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index internal study files (PDF, DOCX, XLSX, CSV) into the local vector store."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help=f"Optional file or folder paths to index (defaults to {DOCS_DIR}).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear existing index and re-index all documents from scratch.",
    )
    parser.add_argument(
        "--embed-model",
        default=EMBED_MODEL,
        help=f"Ollama embedding model name (default: {EMBED_MODEL}).",
    )
    args = parser.parse_args()

    ok, models, msg = check_health()
    if not ok:
        print(f"Error: {msg}", file=sys.stderr)
        return 1

    store = LocalVectorStore()
    if args.rebuild:
        print("Clearing existing local index...")
        store.clear()

    targets = [Path(p).resolve() for p in args.paths] if args.paths else [DOCS_DIR]

    try:
        total_indexed = 0
        for target in targets:
            if not target.exists():
                print(f"Warning: path not found: {target}", file=sys.stderr)
                continue

            if target.is_file():
                status, count = index_file(
                    target, store=store, embed_model=args.embed_model, force=args.rebuild
                )
                print(f"  [{status.upper():7}] {target.name} ({count} chunks)")
                if status == "indexed":
                    total_indexed += count
            else:
                print(f"Scanning folder: {target}")
                summary = index_directory(
                    target, store=store, embed_model=args.embed_model, force=args.rebuild
                )
                if not summary:
                    print("  No supported files found (.pdf, .docx, .xlsx, .xlsm, .csv).")
                for name, status, count in summary:
                    print(f"  [{status.upper():7}] {name} ({count} chunks)")
                    if status == "indexed":
                        total_indexed += count

        docs = store.list_documents()
        print(
            f"\nDone. Newly indexed chunks: {total_indexed} | "
            f"Total in store: {len(docs)} documents, {store.total_chunks()} chunks."
        )
        return 0
    except OllamaError as exc:
        print(f"\nOllama error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
