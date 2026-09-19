from __future__ import annotations

import threading
from dataclasses import dataclass, field
from functools import lru_cache

from boe_rag.config import Settings, get_settings
from boe_rag.embeddings.base import Embedder
from boe_rag.embeddings.factory import build_embedder
from boe_rag.processing.chunker import LegalChunker
from boe_rag.repository import DocumentRepository
from boe_rag.state import StateStore
from boe_rag.vectorstores.base import VectorStore
from boe_rag.vectorstores.factory import build_vector_store


@dataclass
class Runtime:
    settings: Settings
    embedder: Embedder
    vector_store: VectorStore
    repository: DocumentRepository
    state: StateStore
    chunker: LegalChunker
    _schema_ready: bool = False
    _schema_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def build(cls, settings: Settings) -> "Runtime":
        settings.ensure_directories()
        return cls(
            settings=settings,
            embedder=build_embedder(settings),
            vector_store=build_vector_store(settings),
            repository=DocumentRepository(settings.processed_dir),
            state=StateStore(settings.state_dir / "ingestion.sqlite3"),
            chunker=LegalChunker(
                size_words=settings.chunk_size_words,
                overlap_words=settings.chunk_overlap_words,
                min_words=settings.min_chunk_words,
            ),
        )

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if not self._schema_ready:
                self.vector_store.ensure_schema(self.embedder.dimension)
                self._schema_ready = True

    def health(self) -> dict[str, object]:
        self.ensure_schema()
        return {
            "embedding_model": self.embedder.model_name,
            "embedding_dimension": self.embedder.dimension,
            "vector_store": self.vector_store.health(),
            "repository": self.repository.count(),
        }

    def close(self) -> None:
        self.vector_store.close()


@lru_cache(maxsize=1)
def get_runtime() -> Runtime:
    return Runtime.build(get_settings())
