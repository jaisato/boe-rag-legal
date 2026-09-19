from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from boe_rag.config import Settings
from boe_rag.models import Chunk, SearchFilters, SearchHit
from boe_rag.utils import batched
from boe_rag.vectorstores.base import VectorStore

VALID_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PgVectorStore(VectorStore):
    def __init__(self, settings: Settings) -> None:
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise RuntimeError("psycopg and pgvector are not installed. Install `.[vector]`.") from exc
        if not VALID_IDENTIFIER.match(settings.collection_name):
            raise ValueError("COLLECTION_NAME must be a valid PostgreSQL identifier for pgvector")
        self.settings = settings
        self.table = settings.collection_name
        self.pool = ConnectionPool(
            conninfo=settings.postgres_dsn,
            min_size=settings.postgres_min_pool_size,
            max_size=settings.postgres_max_pool_size,
            open=True,
            timeout=30,
        )
        self._extension_ready = False

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        from pgvector.psycopg import register_vector

        with self.pool.connection() as conn:
            if self._extension_ready:
                register_vector(conn)
            yield conn

    def ensure_schema(self, dimension: int) -> None:
        from pgvector.psycopg import register_vector
        from psycopg import sql

        table = sql.Identifier(self.table)
        with self.pool.connection() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            register_vector(conn)
            conn.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {} (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        source TEXT NOT NULL,
                        article_number TEXT,
                        publication_date TEXT,
                        title TEXT NOT NULL,
                        section_title TEXT NOT NULL,
                        text TEXT NOT NULL,
                        payload JSONB NOT NULL,
                        embedding vector({}) NOT NULL,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                ).format(table, sql.Literal(dimension))
            )
            type_row = conn.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                WHERE c.relname = %s AND a.attname = 'embedding' AND a.attnum > 0
                """,
                (self.table,),
            ).fetchone()
            expected = f"vector({dimension})"
            if type_row and type_row[0] != expected:
                raise ValueError(
                    f"pgvector table dimension is {type_row[0]}, requested {expected}. "
                    "Use a new COLLECTION_NAME or recreate the table."
                )
            conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (document_id)").format(
                    sql.Identifier(f"{self.table}_document_idx"), table
                )
            )
            conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (source)").format(
                    sql.Identifier(f"{self.table}_source_idx"), table
                )
            )
            conn.execute(
                sql.SQL(
                    "CREATE INDEX IF NOT EXISTS {} ON {} USING hnsw "
                    "(embedding vector_cosine_ops) WITH (m = {}, ef_construction = {})"
                ).format(
                    sql.Identifier(f"{self.table}_embedding_hnsw_idx"),
                    table,
                    sql.Literal(self.settings.pgvector_hnsw_m),
                    sql.Literal(self.settings.pgvector_hnsw_ef_construction),
                )
            )
            conn.commit()
        self._extension_ready = True

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from psycopg import sql
        from psycopg.types.json import Jsonb

        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must have the same length")
        query = sql.SQL(
            """
            INSERT INTO {} (
                id, document_id, source, article_number, publication_date,
                title, section_title, text, payload, embedding
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                document_id=EXCLUDED.document_id,
                source=EXCLUDED.source,
                article_number=EXCLUDED.article_number,
                publication_date=EXCLUDED.publication_date,
                title=EXCLUDED.title,
                section_title=EXCLUDED.section_title,
                text=EXCLUDED.text,
                payload=EXCLUDED.payload,
                embedding=EXCLUDED.embedding,
                updated_at=NOW()
            """
        ).format(sql.Identifier(self.table))
        rows = [
            (
                chunk.id,
                chunk.document_id,
                chunk.source,
                chunk.article_number,
                chunk.publication_date,
                chunk.title,
                chunk.section_title,
                chunk.text,
                Jsonb(chunk.model_dump(mode="json")),
                np.asarray(vector, dtype=np.float32),
            )
            for chunk, vector in zip(chunks, vectors, strict=False)
        ]
        with self._connection() as conn:
            for batch in batched(rows, self.settings.vector_batch_size):
                with conn.cursor() as cursor:
                    cursor.executemany(query, batch)
            conn.commit()

    def delete_document(self, document_id: str) -> None:
        from psycopg import sql

        with self._connection() as conn:
            conn.execute(
                sql.SQL("DELETE FROM {} WHERE document_id = %s").format(
                    sql.Identifier(self.table)
                ),
                (document_id,),
            )
            conn.commit()

    def search(
        self,
        vector: list[float],
        *,
        limit: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        from psycopg import sql

        clauses: list[Any] = []
        params: list[Any] = [np.asarray(vector, dtype=np.float32)]
        if filters:
            if filters.source:
                clauses.append(sql.SQL("source = %s"))
                params.append(filters.source)
            if filters.document_ids:
                clauses.append(sql.SQL("document_id = ANY(%s)"))
                params.append(filters.document_ids)
            if filters.article_number:
                clauses.append(sql.SQL("article_number = %s"))
                params.append(filters.article_number)
            if filters.published_from:
                clauses.append(sql.SQL("publication_date >= %s"))
                params.append(filters.published_from)
            if filters.published_to:
                clauses.append(sql.SQL("publication_date <= %s"))
                params.append(filters.published_to)
        where = sql.SQL(" WHERE ") + sql.SQL(" AND ").join(clauses) if clauses else sql.SQL("")
        params.append(limit)
        query = sql.SQL(
            "SELECT payload, 1 - (embedding <=> %s) AS score FROM {}{} "
            "ORDER BY embedding <=> %s LIMIT %s"
        ).format(sql.Identifier(self.table), where)
        # The query vector is referenced twice by the expression and ORDER BY.
        ordered_params = [params[0], *params[1:-1], params[0], params[-1]]
        with self._connection() as conn:
            rows = conn.execute(query, ordered_params).fetchall()
        return [
            SearchHit(
                chunk=Chunk.model_validate(row[0]),
                score=float(row[1]),
                dense_score=float(row[1]),
            )
            for row in rows
        ]

    def count(self) -> int:
        from psycopg import sql

        with self._connection() as conn:
            row = conn.execute(
                sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(self.table))
            ).fetchone()
        return int(row[0]) if row else 0

    def health(self) -> dict[str, object]:
        try:
            with self.pool.connection() as conn:
                conn.execute("SELECT 1").fetchone()
            return {
                "ok": True,
                "backend": "pgvector",
                "table": self.table,
                "count": self.count(),
            }
        except Exception as exc:
            return {"ok": False, "backend": "pgvector", "error": str(exc)}

    def close(self) -> None:
        self.pool.close()
