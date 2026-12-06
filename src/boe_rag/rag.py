from __future__ import annotations

import logging
import re
import time

import httpx

from boe_rag.llm import ChatGenerator, LLMResponseError, build_generator
from boe_rag.models import Citation, RAGAnswer, SearchFilters, SearchHit
from boe_rag.reranker import HybridReranker
from boe_rag.runtime import Runtime
from boe_rag.utils import clean_text

logger = logging.getLogger(__name__)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
FALLBACK_NOTICE = (
    "El modelo de lenguaje no está disponible o no devolvió respuesta: "
    "se muestran extractos literales de las fuentes recuperadas."
)


class RAGService:
    def __init__(self, runtime: Runtime, generator: ChatGenerator | None = None) -> None:
        self.runtime = runtime
        self.settings = runtime.settings
        self.generator = generator if generator is not None else build_generator(self.settings)
        self.reranker = HybridReranker(
            lexical_weight=self.settings.lexical_rerank_weight,
            cross_encoder_model=self.settings.reranker_model,
            device=self.settings.reranker_device,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        filters: SearchFilters | None = None,
    ) -> list[SearchHit]:
        query = clean_text(query)
        if not query:
            raise ValueError("Query cannot be empty")
        self.runtime.ensure_schema()
        vector = self.runtime.embedder.embed_queries([query])[0]
        limit = top_k or self.settings.retrieval_top_k
        candidates = max(limit, candidate_k or self.settings.retrieval_candidate_k)
        hits = self.runtime.vector_store.search(vector, limit=candidates, filters=filters)
        return self.reranker.rerank(query, hits, limit)

    @staticmethod
    def _excerpt(hit: SearchHit, max_chars: int = 900) -> str:
        text = clean_text(hit.chunk.text)
        if len(text) <= max_chars:
            return text
        shortened = text[:max_chars].rsplit(" ", 1)[0]
        return shortened + "…"

    def _citations(self, hits: list[SearchHit]) -> list[Citation]:
        return [
            Citation(
                number=index,
                document_id=hit.chunk.document_id,
                title=hit.chunk.title,
                section_title=hit.chunk.section_title,
                source_url=hit.chunk.source_url,
                article_number=hit.chunk.article_number,
                score=round(hit.score, 6),
                excerpt=self._excerpt(hit),
                consolidated_informative=hit.chunk.consolidated_informative,
            )
            for index, hit in enumerate(hits, start=1)
        ]

    def _system_prompt(self) -> str:
        path = self.settings.config_dir / "prompts" / "system.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return "Responde sólo con el contexto y cita cada afirmación con [n]."

    def _context(self, hits: list[SearchHit]) -> tuple[str, int]:
        """Contexto para el LLM y cuántos de los primeros `hits` caben en él."""
        blocks: list[str] = []
        used = 0
        for index, hit in enumerate(hits, start=1):
            status = (
                "texto consolidado informativo"
                if hit.chunk.consolidated_informative
                else "texto de la fuente"
            )
            block = (
                f"[{index}] {hit.chunk.title}\n"
                f"Identificador: {hit.chunk.document_id}\n"
                f"Sección: {hit.chunk.section_title}\n"
                f"Tipo: {status}\n"
                f"Fecha de publicación: {hit.chunk.publication_date or 'no indicada'}\n"
                f"URL: {hit.chunk.source_url or 'no indicada'}\n"
                f"Texto:\n{hit.chunk.text}\n"
            )
            if used + len(block) > self.settings.llm_max_context_chars and blocks:
                break
            blocks.append(block)
            used += len(block)
        return "\n---\n".join(blocks), len(blocks)

    def _extractive_answer(self, hits: list[SearchHit]) -> str:
        if not hits:
            return (
                "No se encontraron fragmentos suficientes para responder con respaldo documental. "
                "Revise los filtros o ingeste más normativa."
            )
        parts: list[str] = []
        for index, hit in enumerate(hits[:3], start=1):
            sentences = SENTENCE_RE.split(clean_text(hit.chunk.text))
            excerpt = " ".join(sentences[: min(3, len(sentences))])
            if len(excerpt) > 900:
                excerpt = excerpt[:900].rsplit(" ", 1)[0] + "…"
            parts.append(f"{hit.chunk.section_title}: {excerpt} [{index}]")
        return "\n\n".join(parts)

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: SearchFilters | None = None,
    ) -> RAGAnswer:
        retrieval_start = time.perf_counter()
        hits = self.search(query, top_k=top_k, filters=filters)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        generation_start = time.perf_counter()
        extra: dict[str, str] = {}
        cited = hits
        if self.generator is None or not hits:
            # Sin fragmentos recuperados (índice vacío o filtros sin coincidencias) no
            # se llama al LLM: con un contexto vacío respondía de memoria, sin citas,
            # y esa respuesta se devolvía como si tuviera respaldo documental.
            answer = self._extractive_answer(hits)
            model = "extractive/no-llm"
        else:
            answer, model, used = self._generate(self.generator, query, hits)
            # Solo se citan los fragmentos que el LLM ha visto: con
            # LLM_MAX_CONTEXT_CHARS lleno, los demás no estaban en el prompt.
            cited = hits[:used]
            if model == "extractive/fallback":
                extra["warning"] = f"{FALLBACK_NOTICE} {RAGAnswer.model_fields['warning'].default}"
        generation_ms = (time.perf_counter() - generation_start) * 1000
        return RAGAnswer(
            query=query,
            answer=answer,
            citations=self._citations(cited),
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            model=model,
            **extra,
        )

    def _generate(
        self, generator: ChatGenerator, query: str, hits: list[SearchHit]
    ) -> tuple[str, str, int]:
        """(respuesta, modelo, nº de fragmentos en los que se apoya la respuesta).

        El contexto se corta en LLM_MAX_CONTEXT_CHARS: con top_k altos (hasta 30
        en /query) o fragmentos largos, solo los primeros caben en el prompt.
        Antes las citas -y el "Fuentes recuperadas: [1]...[n]" añadido cuando el
        LLM no citaba- listaban también los fragmentos que el modelo no había
        visto, presentándolos como respaldo de la respuesta.
        """
        context, used = self._context(hits)
        user_prompt = (
            f"Pregunta:\n{query}\n\n"
            f"Contexto recuperado:\n{context}\n\n"
            "Redacta una respuesta jurídica documental precisa y cita con [n]."
        )
        try:
            answer = generator.generate(self._system_prompt(), user_prompt)
        except (httpx.HTTPError, LLMResponseError, ValueError) as exc:
            # ValueError cubre un cuerpo que no es JSON (json.JSONDecodeError).
            # Antes cualquiera de estos fallos era un 500 en /query aunque la
            # recuperación hubiera funcionado.
            if not self.settings.llm_fallback_extractive:
                raise
            logger.warning(
                "LLM generation failed (%s); falling back to extractive answer",
                type(exc).__name__,
            )
            return self._extractive_answer(hits), "extractive/fallback", len(hits)
        if not answer.strip():
            if not self.settings.llm_fallback_extractive:
                # Sin respaldo, una respuesta vacía (o un content nulo) es un fallo
                # del LLM, no una respuesta jurídica en blanco: la API responde con
                # su error genérico, como ante una respuesta mal formada.
                raise LLMResponseError("LLM returned an empty answer")
            logger.warning("LLM returned an empty answer; falling back to extractive answer")
            return self._extractive_answer(hits), "extractive/fallback", len(hits)
        if answer and not re.search(r"\[\d+\]", answer) and used:
            answer += "\n\nFuentes recuperadas: " + ", ".join(
                f"[{index}]" for index in range(1, used + 1)
            )
        return answer, generator.model_name, used
