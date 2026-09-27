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


def test_discover_skips_symlinks_escaping_allowed_root(tmp_path: Path) -> None:
    from boe_rag.config import Settings
    from boe_rag.processing.local_loader import LocalDocumentLoader

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secreto", encoding="utf-8")
    root = tmp_path / "data"
    inbox = root / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "ok.txt").write_text("hola", encoding="utf-8")
    (inbox / "link.txt").symlink_to(outside / "secret.txt")
    loader = LocalDocumentLoader(Settings(data_dir=root, ocr_backend="off"))
    found = loader.discover(inbox, allowed_root=root)
    assert [p.name for p in found] == ["ok.txt"]
    # Without a root (CLI usage) behaviour is unchanged.
    assert len(loader.discover(inbox)) == 2


def test_discover_skips_cyclic_symlinks(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "ok.txt").write_text("hola", encoding="utf-8")
    # Self-referential symlink: Path.resolve() raises on it (RuntimeError < 3.13).
    (inbox / "loop.txt").symlink_to(inbox / "loop.txt")
    loader = LocalDocumentLoader(Settings(data_dir=tmp_path, ocr_backend="off"))
    assert [p.name for p in loader.discover(inbox, allowed_root=tmp_path)] == ["ok.txt"]
    assert [p.name for p in loader.discover(inbox)] == ["ok.txt"]
