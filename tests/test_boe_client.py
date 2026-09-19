import json
import os
import time
from pathlib import Path

import pytest

from boe_rag.sources.boe_client import BoeClient


def test_catalog_plain_text_query_uses_official_json_envelope() -> None:
    payload = json.loads(BoeClient._catalog_query("protección de datos"))
    assert payload["query"]["query_string"]["query"] == 'texto:"protección de datos"'
    assert payload["query"]["range"] == {}
    assert payload["sort"] == []


def test_catalog_advanced_and_json_queries_are_preserved() -> None:
    advanced = json.loads(BoeClient._catalog_query("titulo:transparencia and vigencia_agotada:N"))
    assert advanced["query"]["query_string"]["query"] == (
        "titulo:transparencia and vigencia_agotada:N"
    )
    raw = '{"query":{"range":{"fecha_publicacion":{"gte":"20200101"}}},"sort":[]}'
    assert json.loads(BoeClient._catalog_query(raw)) == json.loads(raw)


def test_catalog_query_rejects_invalid_json() -> None:
    with pytest.raises(ValueError):
        BoeClient._catalog_query("{invalid")


def test_cache_ttl_distinguishes_fresh_and_stale(tmp_path: Path) -> None:
    path = tmp_path / "cached.xml"
    path.write_text("ok", encoding="utf-8")
    assert BoeClient._cache_is_fresh(path, 60) is True
    old = time.time() - 120
    os.utime(path, (old, old))
    assert BoeClient._cache_is_fresh(path, 60) is False
    assert BoeClient._cache_is_fresh(path, -1) is True
