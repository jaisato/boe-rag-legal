from __future__ import annotations

from lxml import etree

from boe_rag.models import LegalDocument, LegalSection
from boe_rag.parsers.common import (
    element_text,
    first_text,
    is_heading,
    safe_xml_root,
    table_to_markdown,
)
from boe_rag.utils import (
    clean_text,
    extract_article_number,
    local_name,
    normalize_date,
    stable_uuid,
)

BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote", "li", "titulo"}


def _find_body(root: etree._Element) -> etree._Element:
    candidates = root.xpath('//*[local-name()="texto" or local-name()="documento"]')
    return candidates[0] if candidates else root


def _block_nodes(body: etree._Element) -> list[etree._Element]:
    nodes: list[etree._Element] = []
    for node in body.iter():
        if not isinstance(node.tag, str):
            continue
        tag = local_name(node.tag)
        if tag not in BLOCK_TAGS:
            continue
        parent = node.getparent()
        # Avoid collecting cells and nested paragraphs twice when a table is selected.
        if any(
            isinstance(ancestor.tag, str) and local_name(ancestor.tag) == "table"
            for ancestor in node.iterancestors()
        ) and tag != "table":
            continue
        if parent is not None and isinstance(parent.tag, str) and local_name(parent.tag) in BLOCK_TAGS:
            continue
        nodes.append(node)
    return nodes


def parse_original_document(
    content: bytes,
    *,
    document_id: str | None = None,
    source_url: str | None = None,
    publication_date: str | None = None,
    extra_metadata: dict[str, str] | None = None,
) -> LegalDocument:
    root = safe_xml_root(content)
    doc_id = document_id or first_text(root, ["identificador", "id"]) or "boe-unknown"
    title = first_text(root, ["titulo", "titulo_documento"]) or doc_id
    publication = normalize_date(
        publication_date
        or first_text(root, ["fecha_publicacion", "fecha", "fecha_disposicion"])
    )
    body = _find_body(root)

    sections: list[LegalSection] = []
    current_title = "Texto"
    current_parts: list[str] = []

    def flush() -> None:
        nonlocal current_parts
        text = clean_text("\n\n".join(current_parts))
        if text:
            order = len(sections)
            sections.append(
                LegalSection(
                    id=stable_uuid(doc_id, f"section:{order}:{current_title}"),
                    title=current_title,
                    text=text,
                    order=order,
                    kind="article" if current_title.lower().startswith("art") else "section",
                    article_number=extract_article_number(current_title, text),
                    published_at=publication,
                )
            )
        current_parts = []

    for node in _block_nodes(body):
        tag = local_name(node.tag)
        text = table_to_markdown(node) if tag == "table" else element_text(node)
        if not text:
            continue
        if is_heading(node, text):
            flush()
            current_title = text[:500]
        else:
            current_parts.append(f"> {text}" if tag == "blockquote" else text)
    flush()

    if not sections:
        fallback = clean_text(" ".join(body.itertext()))
        if fallback:
            sections = [
                LegalSection(
                    id=stable_uuid(doc_id, "section:0"),
                    title="Texto",
                    text=fallback,
                    order=0,
                    published_at=publication,
                )
            ]

    metadata = dict(extra_metadata or {})
    metadata.setdefault("attribution", "Basado en datos de la Agencia Estatal Boletín Oficial del Estado")
    return LegalDocument(
        id=doc_id,
        source="boe_original",
        title=title,
        sections=sections,
        source_url=source_url,
        publication_date=publication,
        official=True,
        consolidated_informative=False,
        metadata=metadata,
    )
