from __future__ import annotations

from datetime import date
from typing import Any

from lxml import etree

from boe_rag.models import LegalDocument, LegalSection
from boe_rag.parsers.common import element_text, first_text, safe_xml_root, table_to_markdown
from boe_rag.utils import (
    clean_text,
    extract_article_number,
    local_name,
    normalize_date,
    normalize_datetime,
    parse_iso_date,
    stable_uuid,
)


def _metadata_root(root: etree._Element) -> etree._Element:
    candidates = root.xpath('//*[local-name()="metadatos"]')
    return candidates[0] if candidates else root


def _field(root: etree._Element, name: str) -> str | None:
    nodes = root.xpath(f'.//*[local-name()="{name}"]')
    for node in nodes:
        value = element_text(node)
        if value:
            return value
    return None


def _version_date(version: etree._Element) -> date | None:
    return parse_iso_date(version.get("fecha_vigencia") or version.get("fecha_publicacion"))


def _choose_version(block: etree._Element, as_of: date | None) -> etree._Element | None:
    reference_date = as_of or date.today()
    versions = [node for node in block if isinstance(node.tag, str) and local_name(node.tag) == "version"]
    if not versions:
        versions = block.xpath('./*[local-name()="version"]')
    if not versions:
        return None
    eligible: list[tuple[date, int, etree._Element]] = []
    undated: list[tuple[int, etree._Element]] = []
    for index, version in enumerate(versions):
        version_date = _version_date(version)
        if version_date is None:
            undated.append((index, version))
        elif version_date <= reference_date:
            eligible.append((version_date, index, version))
    if eligible:
        return max(eligible, key=lambda item: (item[0], item[1]))[2]
    if undated:
        return undated[-1][1]
    return None


def _version_content(version: etree._Element) -> str:
    parts: list[str] = []
    selected = version.xpath(
        './/*[local-name()="p" or local-name()="table" or local-name()="blockquote" or local-name()="li"]'
    )
    for node in selected:
        tag = local_name(node.tag)
        if any(
            isinstance(ancestor.tag, str) and local_name(ancestor.tag) in {"table", "blockquote", "li", "p"}
            for ancestor in node.iterancestors()
            if ancestor is not version
        ):
            continue
        value = table_to_markdown(node) if tag == "table" else element_text(node)
        if value:
            parts.append(f"> {value}" if tag == "blockquote" else value)
    if not parts:
        return element_text(version)
    return clean_text("\n\n".join(parts))


def _list_values(root: etree._Element, container_name: str) -> list[str]:
    containers = root.xpath(f'.//*[local-name()="{container_name}"]')
    if not containers:
        return []
    values: list[str] = []
    for child in containers[0].iterchildren():
        value = element_text(child)
        if value and value not in values:
            values.append(value)
    return values


def parse_consolidated_document(
    content: bytes,
    *,
    as_of: date | None = None,
    source_url: str | None = None,
) -> LegalDocument:
    root = safe_xml_root(content)
    metadata_root = _metadata_root(root)
    doc_id = _field(metadata_root, "identificador") or first_text(root, ["identificador"])
    if not doc_id:
        raise ValueError("The consolidated BOE response has no identifier")
    title = _field(metadata_root, "titulo") or doc_id
    publication_date = normalize_date(_field(metadata_root, "fecha_publicacion"))
    effective_date = normalize_date(_field(metadata_root, "fecha_vigencia"))
    updated_at = normalize_datetime(_field(metadata_root, "fecha_actualizacion"))
    eli_url = _field(metadata_root, "url_eli")
    html_url = _field(metadata_root, "url_html_consolidada")

    blocks = root.xpath('//*[local-name()="texto"]/*[local-name()="bloque"]')
    if not blocks:
        blocks = root.xpath('//*[local-name()="bloque"]')
    sections: list[LegalSection] = []
    reference_date = as_of or date.today()
    for block in blocks:
        expires_at = parse_iso_date(block.get("fecha_caducidad"))
        if expires_at is not None and reference_date >= expires_at:
            continue
        version = _choose_version(block, as_of)
        if version is None:
            continue
        text = _version_content(version)
        if not text:
            continue
        block_id = block.get("id") or stable_uuid(doc_id, f"block:{len(sections)}")
        block_title = block.get("titulo") or f"Bloque {len(sections) + 1}"
        block_kind = block.get("tipo") or "bloque"
        sections.append(
            LegalSection(
                id=block_id,
                title=block_title,
                text=text,
                order=len(sections),
                kind=block_kind,
                article_number=extract_article_number(block_title, text),
                effective_from=normalize_date(version.get("fecha_vigencia")),
                published_at=normalize_date(version.get("fecha_publicacion")),
                metadata={
                    key: value
                    for key, value in {
                        "block_type": block_kind,
                        "expires_at": normalize_date(block.get("fecha_caducidad")),
                        "version_norm_id": version.get("id_norma"),
                    }.items()
                    if value
                },
            )
        )

    if not sections:
        raise ValueError(f"No current text blocks found for {doc_id}")

    metadata: dict[str, Any] = {
        "attribution": "Basado en datos de la Agencia Estatal Boletín Oficial del Estado",
        "legal_notice": "El texto consolidado tiene carácter meramente informativo.",
        "scope": _field(metadata_root, "ambito"),
        "department": _field(metadata_root, "departamento"),
        "rank": _field(metadata_root, "rango"),
        "official_number": _field(metadata_root, "numero_oficial"),
        "consolidation_status": _field(metadata_root, "estado_consolidacion"),
        "repealed": _field(metadata_root, "estatus_derogacion"),
        "repealed_at": normalize_date(_field(metadata_root, "fecha_derogacion")),
        "annulled": _field(metadata_root, "estatus_anulacion"),
        "annulled_at": normalize_date(_field(metadata_root, "fecha_anulacion")),
        "exhausted": _field(metadata_root, "vigencia_agotada"),
        "as_of": as_of.isoformat() if as_of else None,
        "subjects": _list_values(root, "materias"),
    }
    metadata = {key: value for key, value in metadata.items() if value not in (None, "", [])}
    return LegalDocument(
        id=doc_id,
        source="boe_consolidated",
        title=title,
        sections=sections,
        source_url=source_url or html_url or eli_url,
        eli_url=eli_url,
        publication_date=publication_date,
        effective_date=effective_date,
        updated_at=updated_at,
        official=False,
        consolidated_informative=True,
        metadata=metadata,
    )
