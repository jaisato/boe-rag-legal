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
