# backend/main.py
"""API FastAPI pour CAMPUS-ASSIST NLP (Phases 1 à 7).

Séparation stricte : le frontend Streamlit communique exclusivement via HTTP avec
cette API et ne lit jamais directement SQLite ni les fichiers de modèles.
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from joblib import load as joblib_load
from pydantic import BaseModel, Field

from backend.database import connect, get_db_path, initialize
from nlp.answerer import DEFAULT_THRESHOLDS, answer_extractive
from nlp.preprocess import tokenize_nostop
from nlp.retrieval_semantic import DEFAULT_MODEL, HybridRetriever, SemanticRetriever
from nlp.retrieval_tfidf import TfidfRetriever

ARTIFACTS_DIR = Path("artifacts")
VALID_METHODS = ("tfidf", "embeddings", "hybrid")


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Question posée par l'utilisateur")
    k: int = Field(5, ge=1, le=20, description="Nombre maximal de passages retournés")
    method: str = Field("tfidf", description="Moteur de recherche : tfidf, embeddings ou hybrid")


class SourceItem(BaseModel):
    passage_id: str
    chapitre: str | None = ""
    section: str | None = ""
    page_pdf: str | None = ""
    texte_extrait: str
    score: float


class SearchResponse(BaseModel):
    method: str
    latency_ms: float
    results: list[SourceItem]


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Question posée par l'utilisateur")
    method: str = Field("tfidf", description="Moteur de recherche : tfidf, embeddings ou hybrid")


class AnswerResponse(BaseModel):
    status: Literal["passage_retrouve", "abstention"]
    message: str
    method: str
    threshold: float
    top_score: float
    latency_ms: float
    predicted_type: str | None = None
    sources: list[SourceItem]


class _EngineCache:
    """Cache paresseux des moteurs NLP, invalidé si la base SQLite change."""

    def __init__(self):
        self.db_key: str | None = None
        self.passages: list[dict] = []
        self.tfidf: TfidfRetriever | None = None
        self.semantic: SemanticRetriever | None = None
        self.hybrid: HybridRetriever | None = None
        self.classifier = None
        self.classifier_loaded = False
        self.thresholds: dict[str, float] = dict(DEFAULT_THRESHOLDS)
        self.hybrid_mode: str = "weighted"
        self.hybrid_alpha: float = 0.5

    def _load_thresholds(self):
        path = ARTIFACTS_DIR / "thresholds.json"
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                th = data.get("thresholds", {})
                for k, v in th.items():
                    self.thresholds[k] = float(v)
                self.hybrid_mode = data.get("hybrid_mode", "weighted")
                self.hybrid_alpha = float(data.get("hybrid_alpha", 0.5))
            except (ValueError, OSError):
                pass

    def _ensure_passages(self):
        key = str(get_db_path().resolve())
        if self.db_key != key:
            self.db_key = key
            self.tfidf = None
            self.semantic = None
            self.hybrid = None
            with connect() as con:
                rows = con.execute(
                    """SELECT passage_id, chapitre, texte_extrait, page_pdf, section
                       FROM passages ORDER BY passage_id"""
                ).fetchall()
            self.passages = [dict(r) for r in rows]
            self._load_thresholds()

    def get_retriever(self, method: str):
        if method not in VALID_METHODS:
            raise HTTPException(
                status_code=400,
                detail=f"Méthode inconnue : {method!r}. Valeurs acceptées : {list(VALID_METHODS)}",
            )
        self._ensure_passages()
        if not self.passages:
            raise HTTPException(status_code=503, detail="Le corpus SQLite est vide.")

        if method == "tfidf":
            if self.tfidf is None:
                self.tfidf = TfidfRetriever(tokenizer=tokenize_nostop, ngram_range=(1, 2)).fit(self.passages)
            return self.tfidf

        try:
            if self.semantic is None:
                self.semantic = SemanticRetriever(model_name=DEFAULT_MODEL).fit(
                    self.passages, use_cache=True, show_progress_bar=False
                )
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Impossible de charger le moteur sémantique : {exc}",
            ) from exc

        if method == "embeddings":
            return self.semantic

        if self.hybrid is None:
            if self.tfidf is None:
                self.tfidf = TfidfRetriever(tokenizer=tokenize_nostop, ngram_range=(1, 2)).fit(self.passages)
            self.hybrid = HybridRetriever(
                self.tfidf, self.semantic, mode=self.hybrid_mode, alpha=self.hybrid_alpha
            ).fit(self.passages)
        return self.hybrid

    def predict_type(self, question: str) -> str | None:
        if not self.classifier_loaded:
            self.classifier_loaded = True
            clf_path = ARTIFACTS_DIR / "classifier.joblib"
            if clf_path.exists():
                try:
                    self.classifier = joblib_load(clf_path)
                except Exception:
                    self.classifier = None
        if self.classifier is None:
            return None
        try:
            return str(self.classifier.predict([question])[0])
        except Exception:
            return None

    def reset(self):
        self.db_key = None
        self.passages = []
        self.tfidf = None
        self.semantic = None
        self.hybrid = None


engines = _EngineCache()


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize()
    engines.reset()
    yield


app = FastAPI(
    title="Campus Assist NLP",
    description=(
        "API pédagogique retrouvant des passages sourcés du cours de NLP. "
        "Les réponses de référence du CSV sont réservées à l'évaluation et ne "
        "sont jamais retournées comme réponses générées."
    ),
    version="2.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["Système"])
def health():
    with connect() as con:
        con.execute("SELECT 1").fetchone()
    return {"status": "ok", "methods": list(VALID_METHODS)}


@app.get("/chapitres", tags=["Corpus"])
def list_chapitres():
    with connect() as con:
        rows = con.execute(
            "SELECT DISTINCT chapitre FROM passages WHERE chapitre IS NOT NULL AND chapitre != '' ORDER BY chapitre"
        ).fetchall()
    return [r[0] for r in rows]


@app.get("/passages", tags=["Corpus"])
def list_passages(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    chapitre: str | None = Query(None, description="Filtre exact sur le chapitre"),
    q: str | None = Query(None, description="Filtre mot-clé insensible à la casse"),
):
    clauses = []
    params: list = []
    if chapitre:
        clauses.append("chapitre = ?")
        params.append(chapitre)
    if q and q.strip():
        like = f"%{q.strip()}%"
        clauses.append("(texte_extrait LIKE ? OR passage_id LIKE ? OR section LIKE ?)")
        params.extend([like, like, like])
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.extend([limit, offset])

    with connect() as con:
        rows = con.execute(
            f"""SELECT passage_id, chapitre, texte_extrait, page_pdf, section
                FROM passages {where} ORDER BY passage_id LIMIT ? OFFSET ?""",
            params,
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/passages/{passage_id}", tags=["Corpus"])
def get_passage(passage_id: str):
    with connect() as con:
        row = con.execute(
            "SELECT passage_id, chapitre, texte_extrait, page_pdf, section FROM passages WHERE passage_id = ?",
            (passage_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Passage inconnu")
    return dict(row)


@app.get("/stats", tags=["Système"])
def stats():
    engines._load_thresholds()
    with connect() as con:
        p = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        q = con.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
        h = con.execute("SELECT COUNT(*) FROM historique").fetchone()[0]
    return {
        "passages": p,
        "questions": q,
        "historique": h,
        "thresholds": engines.thresholds,
    }


@app.get("/historique", tags=["Assistant"])
def list_historique(limit: int = Query(20, ge=1, le=100)):
    with connect() as con:
        rows = con.execute(
            "SELECT id, question_saisie, date_saisie FROM historique ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/search", response_model=SearchResponse, tags=["NLP"])
def search_passages(payload: SearchRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question ne doit pas être vide.")
    retriever = engines.get_retriever(payload.method)
    t0 = time.perf_counter()
    hits = retriever.search(question, k=payload.k)
    latency_ms = (time.perf_counter() - t0) * 1000
    results = [
        SourceItem(
            passage_id=h["passage_id"],
            chapitre=h.get("chapitre", ""),
            section=h.get("section", ""),
            page_pdf=h.get("page_pdf", ""),
            texte_extrait=h["texte_extrait"],
            score=round(float(h["score"]), 6),
        )
        for h in hits
    ]
    return SearchResponse(method=payload.method, latency_ms=round(latency_ms, 2), results=results)


@app.post("/answer", response_model=AnswerResponse, tags=["NLP"])
def answer_question(payload: AnswerRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="La question ne doit pas être vide.")
    retriever = engines.get_retriever(payload.method)
    threshold = engines.thresholds.get(payload.method, DEFAULT_THRESHOLDS.get(payload.method, 0.15))

    t0 = time.perf_counter()
    result = answer_extractive(
        question=question,
        retriever=retriever,
        threshold=threshold,
        method=payload.method,
        top_k=3,
    )
    latency_ms = (time.perf_counter() - t0) * 1000

    # Enregistrement de la question saisie dans l'historique SQLite
    with connect() as con:
        con.execute("INSERT INTO historique (question_saisie) VALUES (?)", (question,))

    predicted_type = engines.predict_type(question)

    return AnswerResponse(
        status=result["status"],
        message=result["message"],
        method=result["method"],
        threshold=result["threshold"],
        top_score=result["top_score"],
        latency_ms=round(latency_ms, 2),
        predicted_type=predicted_type,
        sources=[SourceItem(**s) for s in result["sources"]],
    )
