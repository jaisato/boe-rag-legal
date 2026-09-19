from __future__ import annotations

import hashlib
import math
import re

from boe_rag.embeddings.base import Embedder
from boe_rag.utils import normalized_key

TOKEN_RE = re.compile(r"[a-z0-9áéíóúüñºª]+", re.IGNORECASE)


class HashEmbedder(Embedder):
    """Deterministic dependency-free embedder for tests and offline smoke runs."""

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 16:
            raise ValueError("Hash embedding dimension must be at least 16")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return f"hash-embedding-{self.dimension}"

    def _embed(self, text: str) -> list[float]:
        normalized = normalized_key(text)
        tokens = TOKEN_RE.findall(normalized)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        vector = [0.0] * self.dimension
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
            index = int.from_bytes(digest[:8], "little") % self.dimension
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]
