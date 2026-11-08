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


def test_redirect_to_foreign_host_is_refused(tmp_path: Path) -> None:
    import httpx

    from boe_rag.config import Settings

    settings = Settings(data_dir=tmp_path, boe_max_retries=1, boe_request_interval_seconds=0)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.host == "www.boe.es":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest"})
        return httpx.Response(200, content=b"secret")

    client = BoeClient(settings)
    client._client._transport = httpx.MockTransport(handler)
    client._client._mounts = {}  # ignore proxy mounts from the environment
    with pytest.raises(RuntimeError, match="non-BOE host"):
        client._request("/datosabiertos/x", accept="application/xml")
    assert all("169.254.169.254" not in url for url in calls)
    client.close()


@pytest.mark.parametrize("bad_id", ["BOE-A-2015-1/../../x", "BOE-../../etc", "BOE-A-2015-1?x=1"])
def test_consolidated_id_is_strictly_validated(tmp_path: Path, bad_id: str) -> None:
    from boe_rag.config import Settings

    client = BoeClient(Settings(data_dir=tmp_path))
    with pytest.raises(ValueError, match="Invalid BOE identifier"):
        client.get_consolidated_xml(bad_id)
    client.close()


def _redirecting_client(tmp_path: Path, location: str):
    import httpx

    from boe_rag.config import Settings

    settings = Settings(data_dir=tmp_path, boe_max_retries=1, boe_request_interval_seconds=0)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path == "/datosabiertos/x":
            return httpx.Response(302, headers={"Location": location})
        return httpx.Response(200, content=b"<ok/>")

    client = BoeClient(settings)
    client._client._transport = httpx.MockTransport(handler)
    client._client._mounts = {}  # ignore proxy mounts from the environment
    return client, calls


@pytest.mark.parametrize(
    "location",
    ["https://www.boe.es:8080/datosabiertos/y", "http://www.boe.es/datosabiertos/y"],
)
def test_redirect_to_other_port_or_scheme_is_refused(tmp_path: Path, location: str) -> None:
    client, calls = _redirecting_client(tmp_path, location)
    assert client.base_url.startswith("https://www.boe.es")
    with pytest.raises(RuntimeError, match="non-BOE host"):
        client._request("/datosabiertos/x", accept="application/xml")
    assert location not in calls
    client.close()


@pytest.mark.parametrize(
    "location", ["https://www.boe.es/datosabiertos/y", "https://WWW.BOE.ES:443/datosabiertos/y"]
)
def test_same_origin_redirect_is_allowed(tmp_path: Path, location: str) -> None:
    client, calls = _redirecting_client(tmp_path, location)
    client._request("/datosabiertos/x", accept="application/xml")
    assert calls[-1].endswith("/datosabiertos/y")
    client.close()


def test_validate_url_rejects_other_port_and_downgrade(tmp_path: Path) -> None:
    from boe_rag.config import Settings

    client = BoeClient(Settings(data_dir=tmp_path))
    assert client._validate_url("/datosabiertos/x").startswith("https://www.boe.es/")
    for bad in ("https://www.boe.es:8080/x", "http://www.boe.es/x"):
        with pytest.raises(ValueError, match="non-BOE host"):
            client._validate_url(bad)
    client.close()


def _status_client(tmp_path: Path, status_code: int, retries: int = 3):
    import httpx

    from boe_rag.config import Settings

    settings = Settings(
        data_dir=tmp_path, boe_max_retries=retries, boe_request_interval_seconds=0
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status_code)

    client = BoeClient(settings)
    client._client._transport = httpx.MockTransport(handler)
    client._client._mounts = {}  # ignore proxy mounts from the environment
    return client, calls


def test_final_client_error_is_not_retried(tmp_path: Path, monkeypatch) -> None:
    from boe_rag.sources.boe_client import BoeRequestError

    monkeypatch.setattr(time, "sleep", lambda _: None)
    client, calls = _status_client(tmp_path, 404)
    with pytest.raises(BoeRequestError) as excinfo:
        client._request("/datosabiertos/x", accept="application/xml")
    assert excinfo.value.status_code == 404
    assert len(calls) == 1
    client.close()


@pytest.mark.parametrize("status_code", [429, 503])
def test_transient_errors_are_retried(tmp_path: Path, monkeypatch, status_code: int) -> None:
    from boe_rag.sources.boe_client import BoeRequestError

    monkeypatch.setattr(time, "sleep", lambda _: None)
    client, calls = _status_client(tmp_path, status_code)
    with pytest.raises(BoeRequestError) as excinfo:
        client._request("/datosabiertos/x", accept="application/xml")
    assert excinfo.value.status_code == status_code
    assert len(calls) == 3
    client.close()


def test_cache_writes_use_a_private_temporary_file(tmp_path: Path, monkeypatch) -> None:
    import os

    import httpx

    from boe_rag.config import Settings

    settings = Settings(data_dir=tmp_path, boe_max_retries=1, boe_request_interval_seconds=0)
    client = BoeClient(settings)
    client._client._transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"<x/>"))
    client._client._mounts = {}
    cache = client._cache_path("sumarios", "20240102", ".xml")
    renamed: list[str] = []
    real_replace = os.replace

    def spy(src, dst):
        renamed.append(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    for _ in range(2):
        client._request("/datosabiertos/x", accept="application/xml", cache_path=cache, force=True)
    client.close()
    # Antes, siempre "<cache>.tmp": dos trabajos concurrentes compartían el temporal.
    assert len(renamed) == 2 and renamed[0] != renamed[1]
    assert cache.read_bytes() == b"<x/>"
    assert sorted(p.name for p in cache.parent.iterdir()) == ["20240102.xml"]


def test_failed_cache_write_leaves_no_temporary_file(tmp_path: Path, monkeypatch) -> None:
    import os

    import httpx

    from boe_rag.config import Settings

    settings = Settings(data_dir=tmp_path, boe_max_retries=1, boe_request_interval_seconds=0)
    client = BoeClient(settings)
    client._client._transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"<x/>"))
    client._client._mounts = {}
    cache = client._cache_path("sumarios", "20240103", ".xml")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(RuntimeError, match="BOE request failed"):
        client._request("/datosabiertos/x", accept="application/xml", cache_path=cache)
    client.close()
    assert list(cache.parent.iterdir()) == []
