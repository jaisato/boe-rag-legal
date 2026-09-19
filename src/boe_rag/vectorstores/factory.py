from __future__ import annotations

from boe_rag.config import Settings
from boe_rag.vectorstores.base import VectorStore
from boe_rag.vectorstores.memory import MemoryVectorStore


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_backend == "memory":
        return MemoryVectorStore()
    if settings.vector_backend == "qdrant":
        from boe_rag.vectorstores.qdrant import QdrantVectorStore

        return QdrantVectorStore(settings)
    if settings.vector_backend == "pgvector":
        from boe_rag.vectorstores.pgvector import PgVectorStore

        return PgVectorStore(settings)
    raise ValueError(f"Unsupported vector backend: {settings.vector_backend}")
