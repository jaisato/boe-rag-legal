import os
from pathlib import Path

import pytest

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


def _confined_inbox(tmp_path: Path) -> tuple[Path, Path, Path]:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "ok.txt").write_text("secreto", encoding="utf-8")
    root = tmp_path / "data"
    inbox = root / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "ok.txt").write_text("hola", encoding="utf-8")
    return root, inbox, outside


def test_load_rejects_file_swapped_for_symlink_after_discovery(tmp_path: Path) -> None:
    root, inbox, outside = _confined_inbox(tmp_path)
    loader = LocalDocumentLoader(Settings(data_dir=root, ocr_backend="off"))
    (found,) = loader.discover(inbox, allowed_root=root)
    # TOCTOU: the validated entry is replaced by a symlink before it is opened.
    found.unlink()
    found.symlink_to(outside / "ok.txt")
    with pytest.raises((ValueError, OSError)):
        loader.load(found, allowed_root=root)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd")
def test_load_rejects_parent_dir_swapped_for_symlink_after_discovery(tmp_path: Path) -> None:
    root, inbox, outside = _confined_inbox(tmp_path)
    loader = LocalDocumentLoader(Settings(data_dir=root, ocr_backend="off"))
    (found,) = loader.discover(inbox, allowed_root=root)
    (inbox / "ok.txt").unlink()
    inbox.rmdir()
    inbox.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        loader.load(found, allowed_root=root)


def test_load_pdf_and_docx_inside_allowed_root(tmp_path: Path) -> None:
    fitz = pytest.importorskip("fitz")
    DocxDocument = pytest.importorskip("docx").Document

    root = tmp_path / "data"
    root.mkdir()
    pdf_path = root / "ley.pdf"
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Articulo 1. El plazo es de diez dias.")
        pdf.save(pdf_path)
    docx_path = root / "orden.docx"
    docx = DocxDocument()
    docx.add_paragraph("El plazo es de quince dias.")
    docx.save(docx_path)
    loader = LocalDocumentLoader(Settings(data_dir=root, ocr_backend="off"))
    assert "diez dias" in loader.load(pdf_path, allowed_root=root).text
    assert "quince dias" in loader.load(docx_path, allowed_root=root).text


def test_failed_snapshot_copy_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    from boe_rag.processing import local_loader

    root, inbox, _ = _confined_inbox(tmp_path)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(snapshots))

    def failing_copy(src, dst, *args, **kwargs):
        dst.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(local_loader.shutil, "copyfileobj", failing_copy)
    loader = LocalDocumentLoader(Settings(data_dir=root, ocr_backend="off"))
    with pytest.raises(OSError, match="disk full"):
        loader.load(inbox / "ok.txt", allowed_root=root)
    assert list(snapshots.iterdir()) == []


def test_failed_snapshot_close_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    root, inbox, _ = _confined_inbox(tmp_path)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    real = tempfile.NamedTemporaryFile

    class FailingClose:
        """Delegates to a real temp file but fails on exit (deferred flush/close)."""

        def __init__(self, *args, **kwargs):
            self._file = real(*args, dir=snapshots, **kwargs)

        def __getattr__(self, name):
            return getattr(self._file, name)

        def __enter__(self):
            return self._file

        def __exit__(self, *exc):
            self._file.close()
            raise OSError("no space left on device")

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", FailingClose)
    loader = LocalDocumentLoader(Settings(data_dir=root, ocr_backend="off"))
    with pytest.raises(OSError, match="no space left"):
        loader.load(inbox / "ok.txt", allowed_root=root)
    assert list(snapshots.iterdir()) == []
