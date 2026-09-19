from __future__ import annotations

import logging
from typing import Any

import numpy as np

from boe_rag.embeddings.base import Embedder

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder(Embedder):
    def __init__(
        self,
        model_name: str,
        *,
        expected_dimension: int,
        device: str = "auto",
        batch_size: int = 16,
        normalize: bool = True,
        cache_dir: str | None = None,
    ) -> None:
        self._model_name = model_name
        self.expected_dimension = expected_dimension
        self.device = None if device == "auto" else device
        self.batch_size = batch_size
        self.normalize = normalize
        self.cache_dir = cache_dir
        self._model: Any = None
        self._dimension = expected_dimension

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Install `.[ml]` or use EMBEDDING_PROVIDER=hash."
                ) from exc
            kwargs: dict[str, Any] = {"cache_folder": self.cache_dir}
            if self.device:
                kwargs["device"] = self.device
            logger.info("Loading embedding model %s", self._model_name)
            self._model = SentenceTransformer(self._model_name, **kwargs)
            detected = self._model.get_sentence_embedding_dimension()
            if detected:
                self._dimension = int(detected)
            if self.expected_dimension and self._dimension != self.expected_dimension:
                raise ValueError(
                    f"Embedding model dimension is {self._dimension}, but EMBEDDING_DIMENSION="
                    f"{self.expected_dimension}. Recreate the collection after correcting the setting."
                )
        return self._model

    @property
    def dimension(self) -> int:
        self._load()
        return self._dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    def _encode(self, texts: list[str], method_name: str) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        method = getattr(model, method_name, None) or model.encode
        array = method(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=len(texts) >= self.batch_size * 2,
            convert_to_numpy=True,
        )
        values = np.asarray(array, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        return values.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "encode_document")

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "encode_query")
