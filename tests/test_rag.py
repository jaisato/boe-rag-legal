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
