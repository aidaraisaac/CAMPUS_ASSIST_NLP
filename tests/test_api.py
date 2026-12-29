# tests/test_api.py
"""Tests d'intégration de l'API FastAPI sur une base SQLite temporaire isolée."""
import pytest
from fastapi.testclient import TestClient

from backend.database import connect, initialize
from backend.main import app, engines


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Crée une base SQLite isolée pour ne pas dépendre de la base locale."""
    db_file = tmp_path / "test_campus.db"
    monkeypatch.setenv("CAMPUS_DB_PATH", str(db_file))
    engines.reset()
    initialize()
    with connect() as con:
        con.executemany(
            """INSERT INTO passages (passage_id, chapitre, texte_extrait, page_pdf, section)
               VALUES (?, ?, ?, ?, ?)""",
            [
                ("P001", "1", "La tokenisation découpe un texte en tokens élémentaires.", "4", "1.1"),
                ("P002", "3", "TF-IDF mesure l'importance d'un mot dans un corpus de documents.", "12", "3.2"),
            ],
        )
        con.execute(
            """INSERT INTO questions (question_id, question, reponse_reference, passage_id, type, difficulte, repondabilite, statut)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            ("Q001", "Qu'est-ce que la tokenisation ?", "REPONSE_REF_SECRETE", "P001", "définition", "facile", "répondable", "valide"),
        )
    with TestClient(app) as tc:
        yield tc
    engines.reset()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_passages_et_filtres(client):
    r = client.get("/passages?limit=20&offset=0")
    assert r.status_code == 200
    assert len(r.json()) == 2

    r_chap = client.get("/passages?chapitre=3")
    assert r_chap.status_code == 200
    assert len(r_chap.json()) == 1
    assert r_chap.json()[0]["passage_id"] == "P002"

    r_kw = client.get("/passages?q=tokenisation")
    assert r_kw.status_code == 200
    assert r_kw.json()[0]["passage_id"] == "P001"


def test_chapitres(client):
    r = client.get("/chapitres")
    assert r.status_code == 200
    assert r.json() == ["1", "3"]


def test_passage_inconnu(client):
    r = client.get("/passages/identifiant-inexistant-xyz")
    assert r.status_code == 404


def test_pagination_invalide(client):
    assert client.get("/passages?limit=0").status_code == 422
    assert client.get("/passages?offset=-1").status_code == 422


def test_stats_coherentes(client):
    r = client.get("/stats")
    assert r.status_code == 200
    data = r.json()
    assert data["passages"] == 2
    assert data["questions"] == 1


def test_search_tfidf(client):
    r = client.post("/search", json={"question": "tokenisation texte", "k": 2, "method": "tfidf"})
    assert r.status_code == 200
    body = r.json()
    assert body["method"] == "tfidf"
    assert body["results"][0]["passage_id"] == "P001"


def test_search_entrees_invalides(client):
    assert client.post("/search", json={"question": "", "k": 5, "method": "tfidf"}).status_code == 422
    assert client.post("/search", json={"question": "   ", "k": 5, "method": "tfidf"}).status_code == 400
    assert client.post("/search", json={"question": "test", "k": 0, "method": "tfidf"}).status_code == 422
    assert client.post("/search", json={"question": "test", "k": 3, "method": "inconnue"}).status_code == 400


def test_answer_tfidf_et_abstention_et_non_fuite(client):
    r_ok = client.post("/answer", json={"question": "Qu'est-ce que la tokenisation ?", "method": "tfidf"})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["status"] == "passage_retrouve"
    assert body["sources"][0]["passage_id"] == "P001"
    assert "REPONSE_REF_SECRETE" not in r_ok.text

    r_abs = client.post("/answer", json={"question": "Quel est le prix du cacao aujourd'hui ?", "method": "tfidf"})
    assert r_abs.status_code == 200
    assert r_abs.json()["status"] == "abstention"
    assert r_abs.json()["sources"] == []

    # Vérifie que l'historique SQLite a bien enregistré les deux questions
    r_hist = client.get("/historique")
    assert r_hist.status_code == 200
    assert len(r_hist.json()) == 2


def test_double_import_idempotent_db(tmp_path, monkeypatch):
    """Vérifie la contrainte de clé étrangère et l'idempotence d'insertion sur passage_id."""
    db_file = tmp_path / "idem.db"
    monkeypatch.setenv("CAMPUS_DB_PATH", str(db_file))
    initialize()
    with connect() as con:
        for _ in range(2):
            con.execute(
                """INSERT INTO passages (passage_id, chapitre, texte_extrait, page_pdf, section)
                   VALUES ('P1', '1', 'Extrait test', '1', '1.1')
                   ON CONFLICT(passage_id) DO UPDATE SET texte_extrait=excluded.texte_extrait"""
            )
            con.execute(
                """INSERT INTO questions (question_id, question, passage_id)
                   VALUES ('Q1', 'Question test', 'P1')
                   ON CONFLICT(question_id) DO UPDATE SET question=excluded.question"""
            )
        assert con.execute("SELECT COUNT(*) FROM passages").fetchone()[0] == 1
        assert con.execute("SELECT COUNT(*) FROM questions").fetchone()[0] == 1
