from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class StateStore:
    """Small SQLite registry used to make ingestion idempotent and auditable."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunks INTEGER NOT NULL DEFAULT 0,
                    source_url TEXT,
                    indexed_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);
                CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
                """
            )

    def get(self, document_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?", (document_id,)
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json") or "{}")
        return result

    def is_current(self, document_id: str, checksum: str) -> bool:
        row = self.get(document_id)
        return bool(row and row["checksum"] == checksum and row["status"] == "indexed")

    def mark(
        self,
        document_id: str,
        source: str,
        checksum: str,
        status: str,
        *,
        chunks: int = 0,
        source_url: str | None = None,
        metadata: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, source, checksum, status, chunks, source_url,
                    indexed_at, metadata_json, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    source=excluded.source,
                    checksum=excluded.checksum,
                    status=excluded.status,
                    chunks=excluded.chunks,
                    source_url=excluded.source_url,
                    indexed_at=excluded.indexed_at,
                    metadata_json=excluded.metadata_json,
                    error=excluded.error
                """,
                (
                    document_id,
                    source,
                    checksum,
                    status,
                    chunks,
                    source_url,
                    now,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    error,
                ),
            )

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS count, SUM(chunks) AS chunks "
                "FROM documents GROUP BY status"
            ).fetchall()
            sources = conn.execute(
                "SELECT source, COUNT(*) AS count, SUM(chunks) AS chunks "
                "FROM documents WHERE status='indexed' GROUP BY source"
            ).fetchall()
        return {
            "by_status": [dict(row) for row in rows],
            "by_source": [dict(row) for row in sources],
        }

    def list_documents(self, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM documents"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY indexed_at DESC"
        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]
