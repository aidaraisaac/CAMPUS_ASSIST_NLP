# nlp/retrieval_semantic.py
"""Recherche sémantique par embeddings multilingues et recherche hybride (RRF)."""
from pathlib import Path
import hashlib
import numpy as np

from nlp.retrieval_tfidf import TfidfRetriever

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE = Path("artifacts/semantic_embeddings.npz")


def _corpus_fingerprint(passages: list[dict], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for p in passages:
        h.update(str(p["passage_id"]).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(p["texte_extrait"]).encode("utf-8"))
        h.update(b"\x01")
    return h.hexdigest()


class SemanticRetriever:
    """Encode les passages avec SentenceTransformers et classe par similarité cosinus."""

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_path: Path | str | None = DEFAULT_CACHE):
        self.model_name = model_name
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.model = None
        self.passages: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def _ensure_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def fit(self, passages: list[dict], use_cache: bool = True, show_progress_bar: bool = False):
        self.passages = list(passages)
        if not self.passages:
            raise ValueError("Corpus vide")

        fp = _corpus_fingerprint(self.passages, self.model_name)
        if use_cache and self.cache_path is not None and self.cache_path.exists():
            data = np.load(self.cache_path, allow_pickle=False)
            if str(data["fingerprint"]) == fp:
                self.embeddings = data["embeddings"].astype(np.float32)
                return self

        model = self._ensure_model()
        texts = [p["texte_extrait"] for p in self.passages]
        emb = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        self.embeddings = np.asarray(emb, dtype=np.float32)

        if use_cache and self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self.cache_path,
                fingerprint=np.array(fp),
                model_name=np.array(self.model_name),
                embeddings=self.embeddings,
            )
        return self

    def memory_bytes(self) -> int:
        if self.embeddings is None:
            return 0
        return int(self.embeddings.nbytes)

    def encode_texts(self, texts: list[str], show_progress_bar: bool = False) -> np.ndarray:
        model = self._ensure_model()
        return np.asarray(
            model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

    def search(self, question: str, k: int = 5) -> list[dict]:
        if not question or not question.strip():
            return []
        if self.embeddings is None or not self.passages:
            raise RuntimeError("Le moteur sémantique n'est pas indexé (appeler fit()).")
        q = self.encode_texts([question])[0]
        scores = np.asarray(self.embeddings @ q, dtype=np.float32)
        k = min(k, len(self.passages))
        idx = np.argsort(scores)[::-1][:k]
        return [{**self.passages[i], "score": float(scores[i])} for i in idx]


class HybridRetriever:
    """Fusion de rangs réciproques (RRF) ou fusion pondérée TF-IDF + Embeddings."""

    def __init__(
        self,
        tfidf_retriever: TfidfRetriever,
        semantic_retriever: SemanticRetriever,
        mode: str = "rrf",
        rrf_k: int = 60,
        alpha: float = 0.5,
    ):
        self.tfidf = tfidf_retriever
        self.semantic = semantic_retriever
        self.mode = mode
        self.rrf_k = rrf_k
        self.alpha = alpha  # poids du score sémantique en mode "weighted"
        self.passages: list[dict] = []

    def fit(self, passages: list[dict]):
        self.passages = list(passages)
        if not self.passages:
            raise ValueError("Corpus vide")
        if not hasattr(self.tfidf, "matrix"):
            self.tfidf.fit(self.passages)
        if self.semantic.embeddings is None:
            self.semantic.fit(self.passages)
        return self

    def search(self, question: str, k: int = 5) -> list[dict]:
        if not question or not question.strip():
            return []
        n = len(self.passages)
        by_id = {p["passage_id"]: p for p in self.passages}

        if self.mode == "rrf":
            # On récupère le classement complet pour une fusion de rangs exacte
            tfidf_hits = self.tfidf.search(question, k=n)
            sem_hits = self.semantic.search(question, k=n)
            rrf_scores: dict[str, float] = {}
            for rank, hit in enumerate(tfidf_hits, start=1):
                pid = hit["passage_id"]
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (self.rrf_k + rank)
            for rank, hit in enumerate(sem_hits, start=1):
                pid = hit["passage_id"]
                rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (self.rrf_k + rank)
            ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]
            return [{**by_id[pid], "score": float(score)} for pid, score in ranked]

        # Mode "weighted" : combinaison linéaire alpha * cos_sem + (1 - alpha) * cos_tfidf
        # Scores dans [0, 1] (cosinus TF-IDF >= 0 ; cosinus sémantique borné à >= 0)
        tfidf_hits = self.tfidf.search(question, k=n)
        sem_hits = self.semantic.search(question, k=n)
        tfidf_map = {h["passage_id"]: max(0.0, float(h["score"])) for h in tfidf_hits}
        sem_map = {h["passage_id"]: max(0.0, float(h["score"])) for h in sem_hits}
        combined = []
        for pid, passage in by_id.items():
            s = self.alpha * sem_map.get(pid, 0.0) + (1.0 - self.alpha) * tfidf_map.get(pid, 0.0)
            combined.append({**passage, "score": float(s)})
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:k]
