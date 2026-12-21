"""From-scratch local vector store powered by SQLite + NumPy cosine similarity."""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np

from config import DB_PATH
from loaders import DocumentChunk


@dataclass
class SearchResult:
    chunk_id: int
    source: str
    location: str
    text: str
    score: float


class LocalVectorStore:
    """Stores document chunks and float32 embeddings in a single local SQLite file."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    file_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    indexed_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    location TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                digest.update(block)
        return digest.hexdigest()

    def get_document_hash(self, filename: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT file_hash FROM documents WHERE filename = ?", (filename,)
            ).fetchone()
            return row["file_hash"] if row else None

    def upsert_document(
        self,
        filename: str,
        file_hash: str,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> int:
        """Insert or replace a document and all of its embedded chunks."""
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            # Remove previous version if present (cascades to chunks)
            conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
            cursor = conn.execute(
                """
                INSERT INTO documents (filename, file_hash, chunk_count, indexed_at)
                VALUES (?, ?, ?, ?)
                """,
                (filename, file_hash, len(chunks), now),
            )
            doc_id = cursor.lastrowid

            rows = []
            for chunk, vec in zip(chunks, embeddings):
                arr = np.asarray(vec, dtype=np.float32)
                rows.append(
                    (
                        doc_id,
                        chunk.source,
                        chunk.location,
                        chunk.text,
                        arr.tobytes(),
                        int(arr.shape[0]),
                    )
                )

            conn.executemany(
                """
                INSERT INTO chunks (document_id, source, location, content, embedding, dim)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(chunks)

    def delete_document(self, filename: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents")

    def list_documents(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT filename, chunk_count, indexed_at
                FROM documents
                ORDER BY filename ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def total_chunks(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
            return int(row["cnt"]) if row else 0

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[SearchResult]:
        """Return the top_k most similar chunks using vectorized cosine similarity."""
        query_vec = np.asarray(query_embedding, dtype=np.float32)
        query_norm = float(np.linalg.norm(query_vec))
        if query_norm == 0.0:
            return []
        query_vec = query_vec / query_norm

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, source, location, content, embedding, dim FROM chunks"
            ).fetchall()

        if not rows:
            return []

        expected_dim = query_vec.shape[0]
        valid_rows = [r for r in rows if r["dim"] == expected_dim]
        if not valid_rows:
            return []

        matrix = np.vstack(
            [np.frombuffer(r["embedding"], dtype=np.float32) for r in valid_rows]
        )
        norms = np.linalg.norm(matrix, axis=1)
        norms = np.where(norms == 0.0, 1e-10, norms)
        scores = (matrix @ query_vec) / norms

        k = min(top_k, len(valid_rows))
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            SearchResult(
                chunk_id=int(valid_rows[idx]["id"]),
                source=valid_rows[idx]["source"],
                location=valid_rows[idx]["location"],
                text=valid_rows[idx]["content"],
                score=float(scores[idx]),
            )
            for idx in top_indices
        ]
