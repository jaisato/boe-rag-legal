from __future__ import annotations

import re
from collections.abc import Iterable

from lxml import etree

from boe_rag.utils import clean_text, local_name

HEADING_RE = re.compile(
    r"^(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N|SUBSECCI[ÓO]N|ART[ÍI]CULO|"
    r"DISPOSICI[ÓO]N|ANEXO|PRE[ÁA]MBULO|EXPOSICI[ÓO]N DE MOTIVOS)\b",
    re.IGNORECASE,
)


def safe_xml_root(content: bytes) -> etree._Element:
    parser = etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        recover=True,
        remove_comments=True,
        huge_tree=True,
    )
    root = etree.fromstring(content, parser=parser)
    if root is None:
        raise ValueError("Empty XML document")
    return root


def first_text(root: etree._Element, names: Iterable[str]) -> str | None:
    wanted = {name.lower() for name in names}
    for node in root.iter():
        if isinstance(node.tag, str) and local_name(node.tag) in wanted:
            text = clean_text(" ".join(node.itertext()))
            if text:
                return text
    return None


def child_text(node: etree._Element, name: str) -> str | None:
    target = name.lower()
    for child in node:
        if isinstance(child.tag, str) and local_name(child.tag) == target:
            text = clean_text(" ".join(child.itertext()))
            return text or None
    return None


def element_text(node: etree._Element) -> str:
    return clean_text(" ".join(node.itertext()))


def table_to_markdown(table: etree._Element) -> str:
    rows: list[list[str]] = []
    for row in table.xpath('.//*[local-name()="tr"]'):
        cells = [
            clean_text(" ".join(cell.itertext())).replace("|", "\\|")
            for cell in row.xpath('./*[local-name()="th" or local-name()="td"]')
        ]
        if cells:
            rows.append(cells)
    if not rows:
        return element_text(table)
    width = max(len(row) for row in rows)
    normalized = [row + [""] * (width - len(row)) for row in rows]
    header = normalized[0]
    output = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    output.extend("| " + " | ".join(row) + " |" for row in normalized[1:])
    return "\n".join(output)


def is_heading(node: etree._Element, text: str) -> bool:
    tag = local_name(node.tag) if isinstance(node.tag, str) else ""
    classes = (node.get("class") or "").lower()
    return (
        tag in {"h1", "h2", "h3", "h4", "h5", "h6", "titulo"}
        or "titulo" in classes
        or bool(HEADING_RE.match(text.strip()))
    )
