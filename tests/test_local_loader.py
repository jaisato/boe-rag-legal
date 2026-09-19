from pathlib import Path

from boe_rag.config import Settings
from boe_rag.processing.local_loader import LocalDocumentLoader


def test_load_local_text(tmp_path: Path) -> None:
    path = tmp_path / "nota.md"
    path.write_text("# Nota\n\nEl plazo administrativo es de diez días.", encoding="utf-8")
    settings = Settings(
        data_dir=tmp_path / "data",
        config_dir=tmp_path,
        model_cache_dir=tmp_path / "models",
        vector_backend="memory",
        embedding_provider="hash",
        embedding_dimension=64,
        ocr_backend="off",
    )
    document = LocalDocumentLoader(settings).load(path)
    assert document.source == "local"
    assert "diez días" in document.text
    assert document.metadata["filename"] == "nota.md"
    assert "absolute_path" not in document.metadata
    assert document.source_url is None
