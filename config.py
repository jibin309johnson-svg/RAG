"""Central configuration for the local RAG system."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = Path(os.getenv("RAG_DOCS_DIR", BASE_DIR / "docs"))
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "data"))
DB_PATH = DATA_DIR / "rag_store.db"

# Local Ollama settings (100% offline, runs on localhost)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "llama3.2")

# Chunking & retrieval settings
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))        # characters per text chunk
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))  # character overlap between chunks
ROWS_PER_CHUNK = int(os.getenv("RAG_ROWS_PER_CHUNK", "15")) # spreadsheet/CSV rows per chunk
TOP_K = int(os.getenv("RAG_TOP_K", "5"))                    # number of chunks retrieved per query

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xlsm", ".csv"}
