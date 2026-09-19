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
