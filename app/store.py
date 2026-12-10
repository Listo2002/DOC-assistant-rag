"""Persistencia en SQLite: documentos y fragmentos (chunks).

SQLite es suficiente para un MVP monousuario y evita dependencias
externas. La interfaz de esta clase es el punto donde, en producción,
se sustituiría por PostgreSQL + pgvector sin tocar el resto de capas.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Document:
    id: int
    name: str
    size_bytes: int
    pages: int
    chunks: int
    created_at: str


@dataclass
class Chunk:
    id: int
    document_id: int
    document_name: str
    chunk_index: int
    page: int | None
    text: str
    embedding: list[float] | None = None


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    pages INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page INTEGER,
    text TEXT NOT NULL,
    embedding TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
"""


class Store:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def add_document(
        self,
        name: str,
        size_bytes: int,
        pages: int,
        chunks: list[tuple[int | None, str]],
        embeddings: list[list[float]] | None = None,
    ) -> Document:
        """Inserta un documento y sus fragmentos en una transacción."""
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO documents (name, size_bytes, pages, created_at) VALUES (?, ?, ?, ?)",
                (name, size_bytes, pages, created_at),
            )
            doc_id = int(cur.lastrowid)
            rows = []
            for index, (page, text) in enumerate(chunks):
                vector = embeddings[index] if embeddings else None
                rows.append(
                    (doc_id, index, page, text, json.dumps(vector) if vector else None)
                )
            conn.executemany(
                "INSERT INTO chunks (document_id, chunk_index, page, text, embedding)"
                " VALUES (?, ?, ?, ?, ?)",
                rows,
            )
        return Document(doc_id, name, size_bytes, pages, len(chunks), created_at)

    def list_documents(self) -> list[Document]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id ORDER BY d.id DESC
                """
            ).fetchall()
        return [
            Document(r["id"], r["name"], r["size_bytes"], r["pages"], r["chunk_count"], r["created_at"])
            for r in rows
        ]

    def delete_document(self, document_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            return cur.rowcount > 0

    def all_chunks(self) -> list[Chunk]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, d.name AS document_name
                FROM chunks c JOIN documents d ON d.id = c.document_id
                ORDER BY c.id
                """
            ).fetchall()
        return [
            Chunk(
                id=r["id"],
                document_id=r["document_id"],
                document_name=r["document_name"],
                chunk_index=r["chunk_index"],
                page=r["page"],
                text=r["text"],
                embedding=json.loads(r["embedding"]) if r["embedding"] else None,
            )
            for r in rows
        ]

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            embedded = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL"
            ).fetchone()[0]
        return {"documents": docs, "chunks": chunks, "embedded_chunks": embedded}
