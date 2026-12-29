# frontend/api_client.py
"""Client HTTP isolé pour communiquer avec l'API FastAPI (aucun accès direct SQLite/modèles)."""
import os
import requests

API_URL = os.getenv("CAMPUS_API_URL", "http://127.0.0.1:8000").rstrip("/")


class APIError(Exception):
    """Erreur levée lorsque l'API FastAPI est indisponible ou retourne une erreur HTTP."""


def request_json(method: str, path: str, timeout: int = 30, **kwargs):
    try:
        response = requests.request(method, API_URL + path, timeout=timeout, **kwargs)
        if response.status_code >= 400:
            detail = None
            try:
                payload = response.json()
                detail = payload.get("detail")
            except ValueError:
                detail = response.text[:200]
            raise APIError(f"Erreur API ({response.status_code}) : {detail or 'requête invalide'}")
        return response.json()
    except requests.Timeout as exc:
        raise APIError("Délai d'attente dépassé lors de l'appel à l'API FastAPI.") from exc
    except requests.RequestException as exc:
        raise APIError("API indisponible. Vérifiez que le serveur FastAPI est lancé.") from exc


def health():
    return request_json("GET", "/health", timeout=5)


def stats():
    return request_json("GET", "/stats", timeout=5)


def passages(limit: int = 20, offset: int = 0, chapitre: str | None = None, q: str | None = None):
    params = {"limit": limit, "offset": offset}
    if chapitre and chapitre != "Tous":
        params["chapitre"] = chapitre
    if q and q.strip():
        params["q"] = q.strip()
    return request_json("GET", "/passages", params=params, timeout=10)


def search(question: str, method: str = "tfidf", k: int = 5):
    return request_json(
        "POST",
        "/search",
        json={"question": question, "method": method, "k": k},
        timeout=30,
    )


def answer(question: str, method: str = "tfidf"):
    return request_json(
        "POST",
        "/answer",
        json={"question": question, "method": method},
        timeout=60,
    )
