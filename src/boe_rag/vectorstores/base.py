from __future__ import annotations

from abc import ABC, abstractmethod

from boe_rag.models import Chunk, SearchFilters, SearchHit


class VectorStore(ABC):
    @abstractmethod
    def ensure_schema(self, dimension: int) -> None:
        raise NotImplementedError

    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_document(self, document_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        vector: list[float],
        *,
        limit: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def health(self) -> dict[str, object]:
        raise NotImplementedError

    def close(self) -> None:
        return None
