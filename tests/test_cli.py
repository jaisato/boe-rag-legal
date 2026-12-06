from typer.testing import CliRunner

from boe_rag import cli
from boe_rag.models import Citation, IngestionResult, RAGAnswer


def test_ask_prints_answers_and_sources_literally(monkeypatch) -> None:
    answer = RAGAnswer(
        query="¿Qué dice [el] artículo 3?",
        answer="El texto dice [sic] «plazo»; ver [la ley](https://www.boe.es) [/derogado].",
        citations=[
            Citation(
                number=1,
                document_id="BOE-A-2015-10565",
                title="Ley [39/2015]",
                section_title="Artículo 3 [bis]",
                score=0.5,
                excerpt="…",
            )
        ],
        retrieval_ms=1.0,
        generation_ms=1.0,
        model="fake/llm",
    )

    class _Service:
        def __init__(self, _runtime) -> None:
            pass

        def answer(self, query, **_kwargs) -> RAGAnswer:
            return answer

    monkeypatch.setattr(cli, "get_runtime", lambda: object())
    monkeypatch.setattr(cli, "RAGService", _Service)
    result = CliRunner().invoke(cli.app, ["ask", "pregunta"])
    # Antes rich interpretaba los corchetes como marcado: "[sic]" y "[la ley]"
    # desaparecían de la respuesta y "[/derogado]" abortaba con MarkupError.
    assert result.exit_code == 0, result.output
    for literal in ("[el]", "[sic]", "[la ley]", "[/derogado]", "Ley [39/2015]", "[bis]"):
        assert literal in result.output, literal


def test_ingestion_table_prints_error_messages_literally(monkeypatch) -> None:
    class _Service:
        def __init__(self, _runtime) -> None:
            pass

        def ingest_ids(self, identifiers, **_kwargs) -> list[IngestionResult]:
            return [IngestionResult(document_id="BOE-A-1", status="failed", message="x [/y] [z]")]

    monkeypatch.setattr(cli, "get_runtime", lambda: object())
    monkeypatch.setattr(cli, "IngestionService", _Service)
    result = CliRunner().invoke(cli.app, ["ingest-ids", "BOE-A-1"])
    assert result.exit_code == 2, result.output
    assert "x [/y] [z]" in result.output
