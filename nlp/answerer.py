# nlp/answerer.py
"""Production de réponses extractives fondées exclusivement sur les passages sources.

Règle stricte : ce module n'utilise JAMAIS `reponse_reference` pour produire une réponse.
En cas de score insuffisant (inférieur au seuil calibré sur DEV), il s'abstient explicitement.
"""
from __future__ import annotations

DEFAULT_THRESHOLDS = {
    "tfidf": 0.15,
    "embeddings": 0.45,
    "hybrid": 0.30,
}

ABSTENTION_MESSAGE = (
    "Je ne dispose pas d'un passage suffisamment pertinent dans le corpus "
    "pour répondre de manière fiable à cette question. Veuillez consulter "
    "le cours original ou solliciter l'enseignant."
)


def _format_source(hit: dict) -> dict:
    return {
        "passage_id": hit["passage_id"],
        "chapitre": hit.get("chapitre", ""),
        "section": hit.get("section", ""),
        "page_pdf": hit.get("page_pdf", ""),
        "texte_extrait": hit["texte_extrait"],
        "score": round(float(hit["score"]), 6),
    }


def answer_extractive(
    question: str,
    retriever,
    threshold: float = 0.15,
    method: str = "tfidf",
    top_k: int = 3,
) -> dict:
    """Retourne un passage source si score >= threshold, sinon une abstention explicite."""
    if not question or not question.strip():
        return {
            "status": "abstention",
            "message": "Veuillez saisir une question non vide.",
            "method": method,
            "threshold": float(threshold),
            "top_score": 0.0,
            "sources": [],
        }

    hits = retriever.search(question, k=top_k)
    if not hits:
        return {
            "status": "abstention",
            "message": ABSTENTION_MESSAGE,
            "method": method,
            "threshold": float(threshold),
            "top_score": 0.0,
            "sources": [],
        }

    top_score = float(hits[0]["score"])
    if top_score < threshold:
        return {
            "status": "abstention",
            "message": ABSTENTION_MESSAGE,
            "method": method,
            "threshold": float(threshold),
            "top_score": round(top_score, 6),
            "sources": [],
        }

    best = hits[0]
    sources = [_format_source(h) for h in hits if float(h["score"]) >= threshold]
    if not sources:
        sources = [_format_source(best)]

    return {
        "status": "passage_retrouve",
        "message": best["texte_extrait"],
        "method": method,
        "threshold": float(threshold),
        "top_score": round(top_score, 6),
        "sources": sources,
    }
