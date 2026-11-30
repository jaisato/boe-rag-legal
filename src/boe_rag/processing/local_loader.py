from __future__ import annotations

import codecs
import hashlib
import logging
import mimetypes
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from boe_rag.config import Settings
from boe_rag.models import LegalDocument, LegalSection
from boe_rag.processing.ocr import OCRBackend, build_ocr_backend
from boe_rag.utils import clean_text, extract_article_number, stable_uuid

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".csv"}
HTML_EXTENSIONS = {".html", ".htm"}
XML_EXTENSIONS = {".xml"}
DOCX_EXTENSIONS = {".docx"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | TEXT_EXTENSIONS | HTML_EXTENSIONS | XML_EXTENSIONS | DOCX_EXTENSIONS | PDF_EXTENSIONS


def _is_within(item: Path, root: Path) -> bool:
    return item == root or root in item.parents


def decode_text(raw: bytes) -> str:
    """Texto de un fichero local: UTF-8 (con o sin BOM), UTF-16 (con o sin BOM) o Windows-1252.

    Antes se leía con ``read_text(encoding="utf-8", errors="replace")``: un .txt,
    .md, .csv o .html guardado en Windows-1252/Latin-1 (lo habitual en documentos
    jurídicos antiguos hechos en Windows) perdía cada tilde y cada eñe
    («Artículo» -> «Art�culo»), con lo que tampoco se extraía el número de
    artículo; un UTF-16 (Bloc de notas «Unicode», ``Out-File`` de PowerShell 5)
    salía ilegible, y el BOM de UTF-8 se quedaba al principio del texto.

    Un UTF-8 con algún byte suelto inválido se sigue leyendo como UTF-8 (solo se
    sustituye ese byte): pasa a Windows-1252 cuando los caracteres no ASCII
    válidos no superan a los inválidos, salvo que lleve el BOM de UTF-8.
    """
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    # UTF-16 sin BOM (iconv, exportaciones de .NET o SQL Server): el byte alto de casi
    # todos los caracteres es NUL, y ni UTF-8 ni Windows-1252 llevan NUL en un texto.
    # shortcut: solo alfabeto latino (byte alto NUL); otros alfabetos necesitan el BOM.
    sample = raw[:4096]
    pairs = len(sample) // 2
    for high, encoding in ((1, "utf-16-le"), (0, "utf-16-be")):
        if sample[high::2].count(0) > pairs // 2 and sample[1 - high :: 2].count(0) * 10 < pairs:
            return raw.decode(encoding, errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    as_utf8 = raw.decode("utf-8-sig", errors="replace")
    if raw.startswith(codecs.BOM_UTF8):
        return as_utf8
    invalid = as_utf8.count("�")
    valid_non_ascii = sum(1 for char in as_utf8 if ord(char) > 127) - invalid
    if valid_non_ascii > invalid:
        return as_utf8
    return raw.decode("cp1252", errors="replace")


class LocalDocumentLoader:
    def __init__(self, settings: Settings, ocr: OCRBackend | None = None) -> None:
        self.settings = settings
        self.ocr = ocr or build_ocr_backend(settings)

    def discover(
        self, path: Path, recursive: bool = True, allowed_root: Path | None = None
    ) -> list[Path]:
        """List supported files under ``path``.

        With ``allowed_root``, files whose resolved path escapes that directory
        (e.g. through a symlink placed in the inbox) are skipped.
        """
        path = path.expanduser().resolve()
        root = allowed_root.expanduser().resolve() if allowed_root is not None else None

        def inside_root(item: Path) -> bool:
            return root is None or _is_within(item, root)

        if path.is_file():
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Unsupported file type: {path.suffix}")
            if not inside_root(path):
                raise ValueError("Path resolves outside the allowed root")
            return [path]
        if not path.is_dir():
            raise FileNotFoundError(path)
        iterator: Iterable[Path] = path.rglob("*") if recursive else path.glob("*")

        def safe_resolve(item: Path) -> Path | None:
            # Cyclic symlinks make resolve() raise (RuntimeError before Python
            # 3.13, OSError after); skip the entry instead of aborting discovery.
            try:
                return item.resolve()
            except (OSError, RuntimeError):
                logger.warning("Skipping unresolvable path: %s", item)
                return None

        return sorted(
            resolved
            for resolved in (safe_resolve(item) for item in iterator)
            if resolved is not None
            and resolved.is_file()
            and resolved.suffix.lower() in SUPPORTED_EXTENSIONS
            and inside_root(resolved)
        )

    @staticmethod
    def _document_id(path: Path) -> str:
        digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:20]
        return f"LOCAL-{digest}"

    @staticmethod
    @contextmanager
    def _confined_source(path: Path, root: Path | None) -> Iterator[Path]:
        """Yield a path to parse; with ``root``, a private snapshot of a confined file.

        ``discover`` validates paths earlier, but an entry may be swapped for a
        symlink before it is opened. The check is repeated right before opening,
        the final component is opened with ``O_NOFOLLOW`` and, where the platform
        exposes it, the path of the opened descriptor is verified as well (this
        also catches a parent directory swapped for a symlink). The descriptor is
        then streamed to a private temporary file, so parsers never reopen the
        original path and large files are not buffered in memory.
        """
        if root is None:
            yield path
            return
        if not _is_within(path, root):
            raise ValueError("Path resolves outside the allowed root")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        snapshot_path: Path | None = None
        try:
            with os.fdopen(fd, "rb") as handle:
                fd_link = Path(f"/proc/self/fd/{fd}")
                if fd_link.is_symlink() and not _is_within(Path(os.readlink(fd_link)), root):
                    raise ValueError("Path resolves outside the allowed root")
                with tempfile.NamedTemporaryFile(suffix=path.suffix, delete=False) as snapshot:
                    snapshot_path = Path(snapshot.name)
                    shutil.copyfileobj(handle, snapshot)
        except BaseException:
            # delete=False: a failure while copying, flushing or closing (e.g. a
            # full disk) must not leave a partial snapshot behind.
            if snapshot_path is not None:
                snapshot_path.unlink(missing_ok=True)
            raise
        try:
            yield snapshot_path
        finally:
            snapshot_path.unlink(missing_ok=True)

    def load(self, path: Path, *, allowed_root: Path | None = None) -> LegalDocument:
        path = path.expanduser().resolve()
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {suffix}")
        root = allowed_root.expanduser().resolve() if allowed_root is not None else None
        document_id = self._document_id(path)
        with self._confined_source(path, root) as source:
            if suffix in PDF_EXTENSIONS:
                sections, ocr_used = self._load_pdf(source, document_id)
            elif suffix in DOCX_EXTENSIONS:
                sections = self._load_docx(source, document_id)
                ocr_used = False
            elif suffix in HTML_EXTENSIONS or suffix in XML_EXTENSIONS:
                sections = self._load_markup(source, path, document_id)
                ocr_used = False
            elif suffix in IMAGE_EXTENSIONS:
                text = self.ocr.recognize(source)
                sections = [self._section(document_id, 0, "Imagen OCR", text)] if text else []
                ocr_used = bool(text)
            else:
                sections = self._load_text(source, path, document_id)
                ocr_used = False
        if not sections:
            raise ValueError(f"No text could be extracted from {path}")
        return LegalDocument(
            id=document_id,
            source="local",
            title=path.stem,
            sections=sections,
            source_url=None,
            official=False,
            metadata={
                "filename": path.name,
                "mime_type": mimetypes.guess_type(path.name)[0],
                "ocr_used": ocr_used,
            },
        )

    def _section(self, doc_id: str, order: int, title: str, text: str) -> LegalSection:
        text = clean_text(text)
        return LegalSection(
            id=stable_uuid(doc_id, f"local-section:{order}:{title}"),
            title=title,
            text=text,
            order=order,
            article_number=extract_article_number(title, text),
        )

    def _load_pdf(self, source: Path, doc_id: str) -> tuple[list[LegalSection], bool]:
        import fitz

        sections: list[LegalSection] = []
        ocr_used = False
        with fitz.open(source) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = clean_text(page.get_text("text", sort=True))
                if (
                    len(text) < self.settings.ocr_min_text_chars_per_page
                    and self.settings.ocr_backend != "off"
                ):
                    zoom = max(1.0, self.settings.ocr_dpi / 72.0)
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
                        image_path = Path(handle.name)
                    try:
                        pixmap.save(str(image_path))
                        recognized = self.ocr.recognize(image_path)
                        if len(recognized) > len(text):
                            text = recognized
                            ocr_used = True
                    finally:
                        image_path.unlink(missing_ok=True)
                if text:
                    sections.append(self._section(doc_id, len(sections), f"Página {page_number}", text))
        return sections, ocr_used

    def _load_docx(self, source: Path, doc_id: str) -> list[LegalSection]:
        from docx import Document as DocxDocument

        document = DocxDocument(source)
        sections: list[LegalSection] = []
        current_title = "Documento"
        parts: list[str] = []

        def flush() -> None:
            nonlocal parts
            text = clean_text("\n\n".join(parts))
            if text:
                sections.append(self._section(doc_id, len(sections), current_title, text))
            parts = []

        for paragraph in document.paragraphs:
            text = clean_text(paragraph.text)
            if not text:
                continue
            style = (paragraph.style.name or "").lower() if paragraph.style else ""
            if style.startswith("heading") or style.startswith("título"):
                flush()
                current_title = text
            else:
                parts.append(text)
        for table in document.tables:
            rows = [" | ".join(clean_text(cell.text) for cell in row.cells) for row in table.rows]
            parts.append("\n".join(rows))
        flush()
        return sections

    def _load_markup(self, source: Path, path: Path, doc_id: str) -> list[LegalSection]:
        from bs4 import BeautifulSoup

        content = decode_text(source.read_bytes())
        parser = "xml" if path.suffix.lower() == ".xml" else "html.parser"
        soup = BeautifulSoup(content, parser)
        sections: list[LegalSection] = []
        current_title = path.stem
        parts: list[str] = []

        def flush() -> None:
            nonlocal parts
            text = clean_text("\n\n".join(parts))
            if text:
                sections.append(self._section(doc_id, len(sections), current_title, text))
            parts = []

        for node in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "table"]):
            text = clean_text(node.get_text(" ", strip=True))
            if not text:
                continue
            if node.name and node.name.startswith("h"):
                flush()
                current_title = text
            elif node.find_parent(["p", "li", "blockquote", "table"]):
                continue
            else:
                parts.append(text)
        flush()
        if not sections:
            text = clean_text(soup.get_text("\n", strip=True))
            if text:
                sections.append(self._section(doc_id, 0, path.stem, text))
        return sections

    def _load_text(self, source: Path, path: Path, doc_id: str) -> list[LegalSection]:
        text = decode_text(source.read_bytes())
        clean = clean_text(text)
        return [self._section(doc_id, 0, path.stem, clean)] if clean else []
