from __future__ import annotations

import logging
from typing import Any

from boe_rag.config import Settings
from boe_rag.models import Chunk, SearchFilters, SearchHit
from boe_rag.utils import batched, parse_iso_date
from boe_rag.vectorstores.base import VectorStore

logger = logging.getLogger(__name__)


class QdrantVectorStore(VectorStore):
    def __init__(self, settings: Settings) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:
            raise RuntimeError("qdrant-client is not installed. Install `.[vector]`.") from exc
        self.settings = settings
        self.collection = settings.collection_name
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            prefer_grpc=settings.qdrant_prefer_grpc,
            timeout=settings.qdrant_timeout,
        )

    def ensure_schema(self, dimension: int) -> None:
        from qdrant_client import models

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
                hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
                on_disk_payload=True,
            )
        else:
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            existing = getattr(vectors, "size", None)
            if existing is not None and int(existing) != dimension:
                raise ValueError(
                    f"Qdrant collection dimension is {existing}; EMBEDDING_DIMENSION is {dimension}. "
                    "Use a new COLLECTION_NAME or recreate the collection."
                )
        payload_indexes = {
            "document_id": models.PayloadSchemaType.KEYWORD,
            "source": models.PayloadSchemaType.KEYWORD,
            "article_number": models.PayloadSchemaType.KEYWORD,
            "publication_date": models.PayloadSchemaType.KEYWORD,
            "publication_ordinal": models.PayloadSchemaType.INTEGER,
        }
        for field, schema in payload_indexes.items():
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=schema,
                    wait=True,
                )
            except Exception as exc:  # index may already exist on older clients
                logger.debug("Payload index %s: %s", field, exc)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from qdrant_client import models

        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must have the same length")
        points = [
            models.PointStruct(
                id=chunk.id,
                vector=vector,
                payload={
                    "document_id": chunk.document_id,
                    "source": chunk.source,
                    "article_number": chunk.article_number or "",
                    "publication_date": chunk.publication_date or "",
                    "publication_ordinal": self._date_ordinal(chunk.publication_date),
                    "chunk": chunk.model_dump(mode="json"),
                },
            )
            for chunk, vector in zip(chunks, vectors)
        ]
        for batch in batched(points, self.settings.vector_batch_size):
            self.client.upsert(collection_name=self.collection, points=batch, wait=True)

    def delete_document(self, document_id: str) -> None:
        from qdrant_client import models

        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id", match=models.MatchValue(value=document_id)
                        )
                    ]
                )
            ),
            wait=True,
        )

    @staticmethod
    def _date_ordinal(value: str | None) -> int | None:
        parsed = parse_iso_date(value)
        return parsed.toordinal() if parsed else None

    @staticmethod
    def _filter(filters: SearchFilters | None) -> Any:
        if filters is None:
            return None
        from qdrant_client import models

        conditions: list[Any] = []
        if filters.source:
            conditions.append(
                models.FieldCondition(key="source", match=models.MatchValue(value=filters.source))
            )
        if filters.document_ids:
            conditions.append(
                models.FieldCondition(
                    key="document_id", match=models.MatchAny(any=filters.document_ids)
                )
            )
        if filters.article_number:
            conditions.append(
                models.FieldCondition(
                    key="article_number", match=models.MatchValue(value=filters.article_number)
                )
            )
        date_range: dict[str, int] = {}
        if filters.published_from:
            ordinal = QdrantVectorStore._date_ordinal(filters.published_from)
            if ordinal is not None:
                date_range["gte"] = ordinal
        if filters.published_to:
            ordinal = QdrantVectorStore._date_ordinal(filters.published_to)
            if ordinal is not None:
                date_range["lte"] = ordinal
        if date_range:
            conditions.append(
                models.FieldCondition(
                    key="publication_ordinal",
                    range=models.Range(**date_range),
                )
            )
        return models.Filter(must=conditions) if conditions else None

    @staticmethod
    def _date_matches(chunk: Chunk, filters: SearchFilters | None) -> bool:
        if not filters:
            return True
        if filters.published_from and (
            not chunk.publication_date or chunk.publication_date < filters.published_from
        ):
            return False
        if filters.published_to and (
            not chunk.publication_date or chunk.publication_date > filters.published_to
        ):
            return False
        return True

    def search(
        self,
        vector: list[float],
        *,
        limit: int,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        requested = limit
        query_filter = self._filter(filters)
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                query_filter=query_filter,
                limit=requested,
                with_payload=True,
                with_vectors=False,
            )
            points = response.points
        else:  # pragma: no cover - old qdrant-client compatibility
            points = self.client.search(
                collection_name=self.collection,
                query_vector=vector,
                query_filter=query_filter,
                limit=requested,
                with_payload=True,
            )
        result: list[SearchHit] = []
        for point in points:
            payload = point.payload or {}
            chunk_data = payload.get("chunk", payload)
            chunk = Chunk.model_validate(chunk_data)
            if self._date_matches(chunk, filters):
                score = float(point.score)
                result.append(SearchHit(chunk=chunk, score=score, dense_score=score))
            if len(result) >= limit:
                break
        return result

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def health(self) -> dict[str, object]:
        try:
            info = self.client.get_collection(self.collection)
            return {
                "ok": True,
                "backend": "qdrant",
                "collection": self.collection,
                "status": str(info.status),
                "count": self.count(),
            }
        except Exception as exc:
            return {"ok": False, "backend": "qdrant", "error": str(exc)}

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()
