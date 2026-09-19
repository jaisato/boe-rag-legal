from __future__ import annotations

import threading

import numpy as np

from boe_rag.models import Chunk, SearchFilters, SearchHit
from boe_rag.vectorstores.base import VectorStore


class MemoryVectorStore(VectorStore):
    def __init__(self) -> None:
        self._dimension: int | None = None
        self._items: dict[str, tuple[Chunk, np.ndarray]] = {}
        self._lock = threading.RLock()

    def ensure_schema(self, dimension: int) -> None:
        with self._lock:
            if self._dimension is not None and self._dimension != dimension:
                raise ValueError(
                    f"Memory store dimension is {self._dimension}, requested {dimension}"
                )
            self._dimension = dimension

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must have the same length")
        if chunks and self._dimension is None:
            self.ensure_schema(len(vectors[0]))
        with self._lock:
            for chunk, vector in zip(chunks, vectors):
                array = np.asarray(vector, dtype=np.float32)
                if array.shape != (self._dimension,):
                    raise ValueError("Invalid vector dimension")
                norm = np.linalg.norm(array)
                if norm:
                    array = array / norm
                self._items[chunk.id] = (chunk, array)

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            ids = [key for key, (chunk, _) in self._items.items() if chunk.document_id == document_id]
            for key in ids:
                del self._items[key]

    @staticmethod
    def _matches(chunk: Chunk, filters: SearchFilters | None) -> bool:
        if filters is None:
            return True
        if filters.source and chunk.source != filters.source:
            return False
        if filters.document_ids and chunk.document_id not in filters.document_ids:
            return False
        if filters.article_number and chunk.article_number != filters.article_number:
            return False
        if filters.published_from and (not chunk.publication_date or chunk.publication_date < filters.published_from):
            return False
        if filters.published_to and (not chunk.publication_date or chunk.publication_date > filters.published_to):
            return False
        return True

    def search(
        self,
        vector: list[float],
        *,
        limit: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm:
            query = query / norm
        with self._lock:
            scored = [
                SearchHit(chunk=chunk, score=float(np.dot(query, stored)), dense_score=float(np.dot(query, stored)))
                for chunk, stored in self._items.values()
                if self._matches(chunk, filters)
            ]
        return sorted(scored, key=lambda hit: hit.score, reverse=True)[:limit]

    def count(self) -> int:
        return len(self._items)

    def health(self) -> dict[str, object]:
        return {"ok": True, "backend": "memory", "count": self.count(), "dimension": self._dimension}
