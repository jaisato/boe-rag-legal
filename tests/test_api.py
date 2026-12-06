import sys

import pytest
from fastapi.testclient import TestClient

from boe_rag.api import app


def test_liveness_does_not_require_vector_database() -> None:
    with TestClient(app) as client:
        response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_static_ui_avoids_dynamic_inner_html() -> None:
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert "item.innerHTML" not in response.text
    assert "textContent" in response.text


def test_api_key_comparison_uses_raw_header_bytes() -> None:
    from boe_rag.api import _valid_key

    # Starlette entrega la cabecera UTF-8 `clave-ñ` decodificada como latin-1.
    received = "clave-ñ".encode().decode("latin-1")
    assert _valid_key(received, "clave-ñ") is True
    assert _valid_key("clave-n", "clave-ñ") is False
    assert _valid_key("Ā", "clave-ñ") is False
    assert _valid_key("x", "") is False
    # `requests` envía un str no ASCII en latin-1: Starlette lo expone tal cual.
    assert _valid_key("clave-ñ", "clave-ñ") is True


def test_job_manager_keeps_only_recent_finished_jobs() -> None:
    from boe_rag.api import JobManager

    manager = JobManager(workers=1, max_finished=2)
    try:
        submitted = [manager.submit("test", lambda: []) for _ in range(5)]
        manager.executor.shutdown(wait=True)
        kept = [job.id for job in submitted if manager.get(job.id) is not None]
        assert kept == [submitted[3].id, submitted[4].id]
        assert manager.get(submitted[4].id).status == "completed"
    finally:
        manager.close()


def test_readiness_hides_backend_errors_in_production(monkeypatch) -> None:
    from boe_rag import api

    class BrokenRuntime:
        def health(self) -> dict[str, object]:
            raise RuntimeError("connection to postgresql://boe:secret@db failed")

    monkeypatch.setattr(api, "get_runtime", lambda: BrokenRuntime())
    monkeypatch.setattr(api.settings, "app_env", "production")
    with TestClient(app) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert "secret" not in response.text


def test_read_only_api_key_cannot_escalate_to_admin(monkeypatch) -> None:
    from boe_rag import api

    monkeypatch.setattr(api.settings, "api_key", "read-only-secret")
    monkeypatch.setattr(api.settings, "admin_api_key", "")
    with TestClient(app) as client:
        # Sin ADMIN_API_KEY la ingesta queda cerrada (503), también para la clave de lectura
        response = client.post(
            "/api/v1/ingest/day",
            json={"date": "2025-01-02"},
            headers={"X-API-Key": "read-only-secret"},
        )
    assert response.status_code == 503

    # Con las dos claves definidas, ni la de lectura ni la cabecera ausente abren la
    # ingesta (401); solo la de administración pasa la dependencia.
    monkeypatch.setattr(api.settings, "admin_api_key", "admin-secret")
    with TestClient(app) as client:
        for headers in ({"X-API-Key": "read-only-secret"}, {}):
            response = client.post(
                "/api/v1/ingest/day", json={"date": "2025-01-02"}, headers=headers
            )
            assert response.status_code == 401
    assert api.require_admin_key("admin-secret") is None


def test_require_api_key_fails_closed_in_production_when_unset(monkeypatch) -> None:
    from boe_rag import api

    monkeypatch.setattr(api.settings, "app_env", "production")
    monkeypatch.setattr(api.settings, "api_key", "")
    with TestClient(app) as client:
        response = client.get("/api/v1/stats")
    assert response.status_code == 503


def test_range_ingest_rejects_excessive_date_window(monkeypatch) -> None:
    from boe_rag import api

    monkeypatch.setattr(api.settings, "max_ingest_range_days", 7)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/ingest/range",
            json={"from_date": "2025-01-01", "to_date": "2025-01-08"},
        )
    assert response.status_code == 422


def test_oversized_bodies_are_rejected_before_authentication(monkeypatch) -> None:
    from boe_rag import api

    monkeypatch.setattr(api.settings, "api_key", "read-only-secret")
    oversized = b'{"query": "' + b"a" * api.MAX_REQUEST_BODY_BYTES + b'"}'
    with TestClient(app) as client:
        # Antes FastAPI leía y guardaba el cuerpo entero aunque no hubiera clave.
        declared = client.post(
            "/api/v1/search", content=oversized, headers={"Content-Type": "application/json"}
        )
        assert declared.status_code == 413

        def chunked():
            for start in range(0, len(oversized), 64 * 1024):
                yield oversized[start : start + 64 * 1024]

        streamed = client.post(
            "/api/v1/search", content=chunked(), headers={"Content-Type": "application/json"}
        )
        assert streamed.status_code == 413
        # Un cuerpo normal sigue llegando a la autenticación.
        small = client.post("/api/v1/search", json={"query": "protección de datos"})
        assert small.status_code == 401


def test_local_ingest_path_with_nul_byte_is_400_not_500(monkeypatch) -> None:
    from boe_rag import api

    submitted = []
    monkeypatch.setattr(api.jobs, "submit", lambda kind, task: submitted.append(kind))
    with TestClient(app, raise_server_exceptions=False) as client:
        for path in ("inbox/\x00x", f"{api.settings.data_dir}/inbox\x00"):
            response = client.post("/api/v1/ingest/local", json={"path": path})
            # Antes: 500 del manejador genérico ("embedded null byte").
            assert response.status_code == 400, (path, response.text)
    assert submitted == []


@pytest.mark.skipif(sys.version_info >= (3, 13), reason="desde 3.13 resolve() no lanza con un bucle")
def test_local_ingest_path_with_symlink_loop_is_400_not_500(tmp_path, monkeypatch) -> None:
    from boe_rag import api

    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    monkeypatch.setattr(api.settings, "data_dir", tmp_path)
    monkeypatch.setattr(api.jobs, "submit", lambda kind, task: pytest.fail("no debe encolarse"))
    with TestClient(app, raise_server_exceptions=False) as client:
        for path in ("loop", "loop/x"):
            response = client.post("/api/v1/ingest/local", json={"path": path})
            # Hasta Python 3.12 resolve() lanza RuntimeError("Symlink loop from ..."): era un
            # 500 del manejador genérico, con la ruta absoluta del servidor en el detalle.
            assert response.status_code == 400, (path, response.text)


def test_blank_queries_are_422_not_500() -> None:
    with TestClient(app, raise_server_exceptions=False) as client:
        for endpoint in ("/api/v1/search", "/api/v1/query"):
            for query in ("   ", "  ", "\t\n"):
                response = client.post(endpoint, json={"query": query})
                # Antes pasaban min_length=2 y RAGService.search lanzaba ValueError
                # ("Query cannot be empty"): un 500 del manejador genérico.
                assert response.status_code == 422, (endpoint, repr(query), response.text)
