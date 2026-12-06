from pathlib import Path

from boe_rag.config import Settings
from boe_rag.ingest import IngestionService
from boe_rag.models import LegalDocument, LegalSection
from boe_rag.rag import RAGService
from boe_rag.runtime import Runtime


def test_extractive_rag_returns_citations(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        config_dir=Path(__file__).parents[1] / "configs",
        model_cache_dir=tmp_path / "models",
        vector_backend="memory",
        embedding_provider="hash",
        embedding_dimension=256,
        llm_provider="none",
        ocr_backend="off",
        min_chunk_words=3,
    )
    runtime = Runtime.build(settings)
    doc = LegalDocument(
        id="BOE-A-1978-31229",
        source="boe_consolidated",
        title="Constitución Española",
        consolidated_informative=True,
        sections=[
            LegalSection(
                id="a14",
                title="Artículo 14.",
                article_number="14",
                text="Los españoles son iguales ante la ley, sin que pueda prevalecer discriminación alguna.",
            )
        ],
    )
    assert IngestionService(runtime).index_document(doc).status == "indexed"
    answer = RAGService(runtime).answer("¿Qué establece el artículo 14?")
    assert answer.citations
    assert answer.citations[0].article_number == "14"
    assert "[1]" in answer.answer
    assert answer.model == "extractive/no-llm"


def _runtime_with_doc(tmp_path: Path, **overrides) -> Runtime:
    settings = Settings(
        data_dir=tmp_path / "data",
        config_dir=Path(__file__).parents[1] / "configs",
        model_cache_dir=tmp_path / "models",
        vector_backend="memory",
        embedding_provider="hash",
        embedding_dimension=256,
        llm_provider="none",
        ocr_backend="off",
        min_chunk_words=3,
        **overrides,
    )
    runtime = Runtime.build(settings)
    doc = LegalDocument(
        id="BOE-A-1978-31229",
        source="boe_consolidated",
        title="Constitución Española",
        sections=[
            LegalSection(
                id="a14",
                title="Artículo 14.",
                article_number="14",
                text="Los españoles son iguales ante la ley, sin que pueda prevalecer discriminación.",
            )
        ],
    )
    assert IngestionService(runtime).index_document(doc).status == "indexed"
    return runtime


class _FailingGenerator:
    model_name = "fake/llm"

    def __init__(self, exc: Exception | None = None, answer: str = "") -> None:
        self.exc, self.answer = exc, answer

    def generate(self, system: str, user: str) -> str:
        if self.exc is not None:
            raise self.exc
        return self.answer


def test_llm_failure_falls_back_to_extractive_answer(tmp_path: Path) -> None:
    import httpx

    runtime = _runtime_with_doc(tmp_path)
    for generator in (
        _FailingGenerator(httpx.ConnectError("ollama caído")),
        _FailingGenerator(answer="   "),
    ):
        answer = RAGService(runtime, generator=generator).answer("¿Qué dice el artículo 14?")
        assert answer.model == "extractive/fallback"
        assert "[1]" in answer.answer and answer.citations
        assert "no está disponible" in answer.warning


def test_llm_failure_propagates_when_fallback_disabled(tmp_path: Path) -> None:
    import httpx
    import pytest

    runtime = _runtime_with_doc(tmp_path, llm_fallback_extractive=False)
    service = RAGService(runtime, generator=_FailingGenerator(httpx.ReadTimeout("timeout")))
    with pytest.raises(httpx.ReadTimeout):
        service.answer("¿Qué dice el artículo 14?")


def test_null_llm_content_is_not_the_string_none(monkeypatch) -> None:
    import httpx
    import pytest

    from boe_rag.llm import LLMResponseError, OllamaGenerator, OpenAICompatibleGenerator

    settings = Settings(llm_provider="openai_compatible", llm_base_url="http://llm.test")
    bodies = {
        "/v1/chat/completions": {"choices": [{"message": {"role": "assistant", "content": None}}]},
        "/api/chat": {"message": None},
    }

    def fake_post(url, **_kwargs):
        path = httpx.URL(url).path
        return httpx.Response(200, json=bodies[path], request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    assert OpenAICompatibleGenerator(settings).generate("s", "u") == ""
    with pytest.raises(LLMResponseError):
        OllamaGenerator(settings).generate("s", "u")
    bodies["/v1/chat/completions"] = {"choices": []}
    with pytest.raises(LLMResponseError):
        OpenAICompatibleGenerator(settings).generate("s", "u")


def test_empty_llm_answer_is_an_error_when_fallback_disabled(tmp_path: Path) -> None:
    import pytest

    from boe_rag.llm import LLMResponseError

    runtime = _runtime_with_doc(tmp_path, llm_fallback_extractive=False)
    for empty in ("", "  \n "):
        service = RAGService(runtime, generator=_FailingGenerator(answer=empty))
        with pytest.raises(LLMResponseError):
            service.answer("¿Qué dice el artículo 14?")


def test_query_with_empty_llm_answer_returns_the_generic_error(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from boe_rag import api

    runtime = _runtime_with_doc(tmp_path, llm_fallback_extractive=False)
    service = RAGService(runtime, generator=_FailingGenerator(answer=""))
    monkeypatch.setattr(api, "get_rag_service", lambda: service)
    monkeypatch.setattr(api.settings, "app_env", "production")
    monkeypatch.setattr(api.settings, "api_key", "read-only-secret")
    with TestClient(api.app, raise_server_exceptions=False) as client:
        response = client.post(
            "/api/v1/query",
            json={"query": "¿Qué dice el artículo 14?"},
            headers={"X-API-Key": "read-only-secret"},
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}


def test_citations_only_list_fragments_that_fit_in_the_llm_context(tmp_path: Path) -> None:
    runtime = _runtime_with_doc(tmp_path, llm_max_context_chars=600)
    for n in (15, 16, 17):
        doc = LegalDocument(
            id=f"BOE-A-1978-3123{n}",
            source="boe_consolidated",
            title=f"Norma {n}",
            sections=[
                LegalSection(
                    id=f"a{n}",
                    title=f"Artículo {n}.",
                    article_number=str(n),
                    text=f"El artículo {n} regula la igualdad ante la ley de los españoles. " * 3,
                )
            ],
        )
        assert IngestionService(runtime).index_document(doc).status == "indexed"

    class _Capturing:
        model_name = "fake/llm"
        prompt = ""

        def generate(self, system: str, user: str) -> str:
            type(self).prompt = user
            return "Los españoles son iguales ante la ley."

    service = RAGService(runtime, generator=_Capturing())
    answer = service.answer("igualdad ante la ley artículo", top_k=4)
    blocks_in_prompt = _Capturing.prompt.count("Identificador: ")
    # Con LLM_MAX_CONTEXT_CHARS=600 solo cabe un bloque: antes se citaban los 4
    # fragmentos recuperados y se añadía "Fuentes recuperadas: [1], [2], [3], [4]".
    assert blocks_in_prompt == 1
    assert len(answer.citations) == blocks_in_prompt
    assert answer.answer.endswith("Fuentes recuperadas: [1]")


def test_no_hits_do_not_call_the_llm(tmp_path: Path) -> None:
    from boe_rag.models import SearchFilters

    runtime = _runtime_with_doc(tmp_path)

    class _MustNotBeCalled:
        model_name = "fake/llm"
        calls = 0

        def generate(self, system: str, user: str) -> str:
            type(self).calls += 1
            return "Respuesta de memoria sin respaldo documental."

    service = RAGService(runtime, generator=_MustNotBeCalled())
    # Filtro sin coincidencias: no se recupera ningún fragmento.
    answer = service.answer(
        "¿Qué dice el artículo 14?", filters=SearchFilters(document_ids=["BOE-A-2000-1"])
    )
    # Antes el LLM recibía un contexto vacío y su respuesta salía sin citas.
    assert _MustNotBeCalled.calls == 0
    assert answer.citations == []
    assert answer.model == "extractive/no-llm"
    assert "No se encontraron fragmentos" in answer.answer
