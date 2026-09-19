from datetime import date
from pathlib import Path

from boe_rag.parsers.boe_consolidated import parse_consolidated_document
from boe_rag.parsers.boe_daily import parse_sumario
from boe_rag.parsers.boe_original import parse_original_document

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_sumario_keeps_context_and_urls() -> None:
    items = parse_sumario((FIXTURES / "sumario.xml").read_bytes())
    assert len(items) == 1
    item = items[0]
    assert item.document_id == "BOE-A-2026-12345"
    assert item.section == "I. Disposiciones generales"
    assert item.department == "Ministerio de Justicia"
    assert item.xml_url == "https://www.boe.es/diario_boe/xml.php?id=BOE-A-2026-12345"
    assert item.publication_date == "2026-06-20"


def test_parse_original_groups_articles() -> None:
    document = parse_original_document((FIXTURES / "original.xml").read_bytes())
    assert document.id == "BOE-A-2026-12345"
    assert document.official is True
    assert document.publication_date == "2026-06-20"
    assert len(document.sections) == 2
    assert document.sections[0].article_number == "1"
    assert "seguridad jurídica" in document.sections[0].text


def test_consolidated_selects_version_by_date() -> None:
    content = (FIXTURES / "consolidated.xml").read_bytes()
    historical = parse_consolidated_document(content, as_of=date(2020, 1, 1))
    current = parse_consolidated_document(content)
    assert "histórico" in historical.sections[0].text
    assert "actualizado" not in historical.sections[0].text
    assert "actualizado" in current.sections[0].text
    assert "futura" not in current.sections[0].text
    assert all(section.id != "expired" for section in current.sections)
    historical_2023 = parse_consolidated_document(content, as_of=date(2023, 1, 1))
    assert any(section.id == "expired" for section in historical_2023.sections)
    assert current.consolidated_informative is True
    assert current.publication_date == "2000-01-01"
    assert current.effective_date == "2000-01-02"
    assert current.updated_at == "2026-06-19T12:34:56+00:00"
    assert current.sections[0].effective_from == "2025-02-01"
    assert current.metadata["subjects"] == ["Administración pública"]
