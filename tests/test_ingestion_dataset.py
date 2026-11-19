from pathlib import Path

from boe_rag.config import Settings
from boe_rag.dataset import DatasetBuilder, validate_dataset
from boe_rag.ingest import IngestionService
from boe_rag.models import IngestionResult, LegalDocument, LegalSection
from boe_rag.runtime import Runtime


def runtime_for(tmp_path: Path) -> Runtime:
    settings = Settings(
        data_dir=tmp_path / "data",
        config_dir=Path(__file__).parents[1] / "configs",
        model_cache_dir=tmp_path / "models",
        vector_backend="memory",
        embedding_provider="hash",
        embedding_dimension=128,
        chunk_size_words=80,
        chunk_overlap_words=10,
        min_chunk_words=5,
        ocr_backend="off",
    )
    return Runtime.build(settings)


def document(identifier: str, topic: str) -> LegalDocument:
    return LegalDocument(
        id=identifier,
        source="boe_consolidated",
        title=f"Ley de {topic}",
        consolidated_informative=True,
        source_url=f"https://www.boe.es/buscar/act.php?id={identifier}",
        sections=[
            LegalSection(
                id=f"{identifier}-a1",
                title="Artículo 1. Objeto.",
                article_number="1",
                text=f"La presente norma regula {topic} y establece garantías documentales suficientes.",
            )
        ],
    )


def test_ingestion_is_idempotent_and_builds_valid_dataset(tmp_path: Path) -> None:
    runtime = runtime_for(tmp_path)
    service = IngestionService(runtime)
    first = service.index_document(document("BOE-A-TEST-10", "transparencia"))
    second = service.index_document(document("BOE-A-TEST-10", "transparencia"))
    assert first.status == "indexed"
    assert second.status == "skipped"
    for index, topic in enumerate(("contratación", "privacidad", "procedimiento", "tributación"), start=11):
        assert service.index_document(document(f"BOE-A-TEST-{index}", topic)).status == "indexed"

    output = tmp_path / "dataset"
    result = DatasetBuilder(runtime.repository).build(output)
    validation = validate_dataset(output)
    assert result.documents == 5
    assert result.examples >= 5
    assert validation["ok"] is True
    assert (output / "corpus.jsonl").exists()
    assert (output / "rag_sft_train.jsonl").exists()


def test_range_ingest_keeps_going_when_a_day_has_no_sumario(tmp_path: Path) -> None:
    from boe_rag.sources.boe_client import BoeRequestError

    runtime = runtime_for(tmp_path)
    service = IngestionService(runtime)
    calls: list[str] = []

    def fake_day(value: str, **_: object):
        calls.append(value)
        if value == "2024-01-07":
            raise BoeRequestError("not found", status_code=404)
        if value == "2024-01-08":
            raise BoeRequestError("server error", status_code=500)
        return [IngestionResult(document_id=f"doc-{value}", status="indexed", chunks=1)]

    service.ingest_day = fake_day  # type: ignore[method-assign]
    results = service.ingest_range("2024-01-06", "2024-01-09")
    service.close()

    assert calls == ["2024-01-06", "2024-01-07", "2024-01-08", "2024-01-09"]
    by_id = {row.document_id: row.status for row in results}
    assert by_id == {
        "doc-2024-01-06": "indexed",
        "sumario-2024-01-07": "skipped",
        "sumario-2024-01-08": "failed",
        "doc-2024-01-09": "indexed",
    }


def test_repository_writes_use_a_private_temporary_file(tmp_path: Path, monkeypatch) -> None:
    import os

    from boe_rag.processing.chunker import LegalChunker
    from boe_rag.repository import DocumentRepository

    repository = DocumentRepository(tmp_path / "processed")
    doc = document("BOE-A-TEST-20", "archivos")
    chunks = LegalChunker(size_words=80, overlap_words=10, min_words=5).chunk_document(doc)
    renamed: list[str] = []
    real_replace = os.replace

    def spy(src, dst):
        renamed.append(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    for _ in range(2):
        repository.save_document(doc)
        repository.save_chunks(doc.id, chunks)
    # Antes, siempre "<fichero>.tmp": dos trabajos de ingesta que indexaban el mismo
    # documento a la vez compartían el temporal y el segundo rename fallaba.
    assert len(renamed) == 4 and len(set(renamed)) == 4
    assert [item.id for item in repository.iter_documents()] == [doc.id]
    assert repository.load_chunks(doc.id) == chunks
    assert [p.name for p in repository.documents_dir.iterdir()] == ["BOE-A-TEST-20.json"]
    assert [p.name for p in repository.chunks_dir.iterdir()] == ["BOE-A-TEST-20.jsonl"]


def test_failed_repository_write_leaves_no_temporary_file(tmp_path: Path, monkeypatch) -> None:
    import os

    import pytest

    from boe_rag.processing.chunker import LegalChunker
    from boe_rag.repository import DocumentRepository

    repository = DocumentRepository(tmp_path / "processed")
    doc = document("BOE-A-TEST-21", "discos llenos")
    chunks = LegalChunker(size_words=80, overlap_words=10, min_words=5).chunk_document(doc)

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        repository.save_document(doc)
    with pytest.raises(OSError, match="disk full"):
        repository.save_chunks(doc.id, chunks)
    assert list(repository.documents_dir.iterdir()) == []
    assert list(repository.chunks_dir.iterdir()) == []


def test_repository_count_does_not_parse_every_chunk(tmp_path: Path) -> None:
    from boe_rag.processing.chunker import LegalChunker
    from boe_rag.repository import DocumentRepository

    repository = DocumentRepository(tmp_path / "processed")
    doc = document("BOE-A-TEST-22", "recuentos")
    chunks = LegalChunker(size_words=80, overlap_words=10, min_words=5).chunk_document(doc)
    repository.save_document(doc)
    repository.save_chunks(doc.id, chunks)
    # Una línea ilegible ya no tumba /health/ready ni /api/v1/stats.
    (repository.chunks_dir / "truncado.jsonl").write_text('{"id": "x"\n\n', encoding="utf-8")
    assert repository.count() == {"documents": 1, "chunks": len(chunks) + 1}


def test_repository_files_keep_the_default_permissions(tmp_path: Path) -> None:
    import os
    import stat

    import pytest

    from boe_rag.processing.chunker import LegalChunker
    from boe_rag.repository import DocumentRepository

    if os.name != "posix":
        pytest.skip("permisos POSIX")
    repository = DocumentRepository(tmp_path / "processed")
    doc = document("BOE-A-TEST-23", "permisos")
    chunks = LegalChunker(size_words=80, overlap_words=10, min_words=5).chunk_document(doc)
    previous = os.umask(0o022)
    try:
        saved = [repository.save_document(doc), repository.save_chunks(doc.id, chunks)]
    finally:
        os.umask(previous)
    # Con mkstemp el temporal nace con 0600 y, tras el rename, el corpus quedaba
    # legible solo por su dueño (antes seguía el umask: 0644 con el habitual 022).
    assert [stat.S_IMODE(path.stat().st_mode) for path in saved] == [0o644, 0o644]
