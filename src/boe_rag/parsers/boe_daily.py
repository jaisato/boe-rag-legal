from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urljoin

from lxml import etree

from boe_rag.parsers.common import child_text, safe_xml_root
from boe_rag.utils import local_name, normalize_date


@dataclass(slots=True)
class BoeDailyItem:
    document_id: str
    title: str
    xml_url: str | None
    html_url: str | None
    pdf_url: str | None
    section: str | None = None
    department: str | None = None
    epigraph: str | None = None
    publication_date: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)


def _ancestor_label(node: etree._Element, name: str) -> str | None:
    target = name.lower()
    parent = node.getparent()
    while parent is not None:
        if isinstance(parent.tag, str) and local_name(parent.tag) == target:
            return (
                parent.get("nombre")
                or parent.get("titulo")
                or child_text(parent, "nombre")
                or child_text(parent, "titulo")
            )
        parent = parent.getparent()
    return None


def parse_sumario(content: bytes, base_url: str = "https://www.boe.es") -> list[BoeDailyItem]:
    root = safe_xml_root(content)
    publication_date = normalize_date(
        root.get("fecha")
        or child_text(root, "fecha")
        or child_text(root, "fecha_publicacion")
    )
    items: list[BoeDailyItem] = []
    for node in root.xpath('//*[local-name()="item"]'):
        identifier = child_text(node, "identificador") or node.get("id")
        if not identifier or not identifier.startswith("BOE-"):
            continue
        xml_url = child_text(node, "url_xml")
        html_url = child_text(node, "url_html")
        pdf_url = child_text(node, "url_pdf")
        item = BoeDailyItem(
            document_id=identifier,
            title=child_text(node, "titulo") or identifier,
            xml_url=urljoin(f"{base_url.rstrip('/')}/", xml_url) if xml_url else None,
            html_url=urljoin(f"{base_url.rstrip('/')}/", html_url) if html_url else None,
            pdf_url=urljoin(f"{base_url.rstrip('/')}/", pdf_url) if pdf_url else None,
            section=_ancestor_label(node, "seccion"),
            department=_ancestor_label(node, "departamento"),
            epigraph=_ancestor_label(node, "epigrafe"),
            publication_date=publication_date,
        )
        item.metadata = {
            key: value
            for key, value in {
                "section": item.section,
                "department": item.department,
                "epigraph": item.epigraph,
                "pdf_url": item.pdf_url,
                "html_url": item.html_url,
            }.items()
            if value
        }
        items.append(item)
    return items
