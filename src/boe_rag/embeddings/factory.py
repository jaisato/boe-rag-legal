from __future__ import annotations

from boe_rag.config import Settings
from boe_rag.embeddings.base import Embedder
from boe_rag.embeddings.hash import HashEmbedder
from boe_rag.embeddings.sentence_transformers import SentenceTransformerEmbedder


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder(settings.embedding_dimension)
    return SentenceTransformerEmbedder(
        settings.embedding_model,
        expected_dimension=settings.embedding_dimension,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        normalize=settings.embedding_normalize,
        cache_dir=str(settings.model_cache_dir),
    )
