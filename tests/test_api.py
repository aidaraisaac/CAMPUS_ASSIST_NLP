# tests/test_api.py
from fastapi.testclient import TestClient
from backend.main import app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_passage_inconnu():
    with TestClient(app) as client:
        r = client.get("/passages/identifiant-inexistant-xyz")
        assert r.status_code == 404


def test_pagination_invalide():
    with TestClient(app) as client:
        r = client.get("/passages?limit=0")
        assert r.status_code == 422


def test_stats_coherentes():
    with TestClient(app) as client:
        r = client.get("/stats")
        assert r.status_code == 200
        assert r.json()["passages"] > 0