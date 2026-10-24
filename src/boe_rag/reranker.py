from __future__ import annotations

import math
import re
from typing import Any

try:
    from rapidfuzz.fuzz import token_set_ratio
except ImportError:
    from difflib import SequenceMatcher

    def token_set_ratio(s1: str, s2: str) -> float:
        t1, t2 = set(s1.split()), set(s2.split())
        common = " ".join(sorted(t1 & t2))
        c1 = " ".join(sorted(t1))
        c2 = " ".join(sorted(t2))
        return 100.0 * max(
            SequenceMatcher(None, common, c1).ratio() if common else 0.0,
            SequenceMatcher(None, common, c2).ratio() if common else 0.0,
            SequenceMatcher(None, c1, c2).ratio(),
        )

from boe_rag.models import SearchHit
from boe_rag.utils import normalized_key

ARTICLE_QUERY_RE = re.compile(r"\b(?:art(?:í|i)culo|art\.?)\s+([\w.ªº-]+)", re.IGNORECASE)


class HybridReranker:
    def __init__(
        self,
        *,
        lexical_weight: float = 0.25,
        cross_encoder_model: str = "",
        device: str = "auto",
    ) -> None:
        self.lexical_weight = lexical_weight
        self.cross_encoder_model = cross_encoder_model
        self.device = None if device == "auto" else device
        self._cross_encoder: Any = None

    def _load_cross_encoder(self) -> Any:
        if self._cross_encoder is None and self.cross_encoder_model:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "The optional cross-encoder requires sentence-transformers."
                ) from exc
            kwargs = {"device": self.device} if self.device else {}
            self._cross_encoder = CrossEncoder(self.cross_encoder_model, **kwargs)
        return self._cross_encoder

    @staticmethod
    def _lexical(query: str, hit: SearchHit) -> float:
        haystack = normalized_key(
            f"{hit.chunk.title} {hit.chunk.section_title} {hit.chunk.text}"
        )
        score = token_set_ratio(normalized_key(query), haystack) / 100.0
        match = ARTICLE_QUERY_RE.search(query)
        if match and hit.chunk.article_number:
            requested = normalized_key(match.group(1)).replace(" ", "")
            actual = normalized_key(hit.chunk.article_number).replace(" ", "")
            if requested == actual:
                score = min(1.0, score + 0.25)
        return score

    def rerank(self, query: str, hits: list[SearchHit], limit: int) -> list[SearchHit]:
        if not hits:
            return []
        for hit in hits:
            lexical = self._lexical(query, hit)
            dense = hit.dense_score if hit.dense_score is not None else hit.score
            dense_01 = max(0.0, min(1.0, (dense + 1.0) / 2.0))
            hit.lexical_score = lexical
            hit.score = (1.0 - self.lexical_weight) * dense_01 + self.lexical_weight * lexical

        cross_encoder = self._load_cross_encoder()
        if cross_encoder is not None:
            pairs = [(query, hit.chunk.embedding_text) for hit in hits]
            scores = cross_encoder.predict(pairs, show_progress_bar=False)
            for hit, raw in zip(hits, scores, strict=False):
                value = float(raw)
                normalized = value if 0.0 <= value <= 1.0 else 1.0 / (1.0 + math.exp(-value))
                hit.reranker_score = normalized
                hit.score = 0.35 * hit.score + 0.65 * normalized
        return sorted(hits, key=lambda item: item.score, reverse=True)[:limit]
