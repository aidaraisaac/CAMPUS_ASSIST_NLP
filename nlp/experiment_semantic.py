# nlp/experiment_semantic.py
"""Phase 5 : Comparaison équitable TF-IDF vs Embeddings multilingues vs Hybride (RRF / Pondéré).

Évalue tous les moteurs sur exactement les mêmes 162 passages et les mêmes splits
DEV (116 questions répondables) et TEST (51 questions répondables).
Mesure : Recall@1/3/5, MRR@5, temps d'indexation, latence médiane, mémoire d'index.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nlp.dataset import get_split, load_passages
from nlp.evaluate_retrieval import evaluate
from nlp.preprocess import tokenize_nostop
from nlp.retrieval_semantic import DEFAULT_MODEL, HybridRetriever, SemanticRetriever
from nlp.retrieval_tfidf import TfidfRetriever

REPORTS_DIR = Path("reports")
ARTIFACTS_DIR = Path("artifacts")


def tfidf_memory_bytes(retriever: TfidfRetriever) -> int:
    m = retriever.matrix
    return int(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes)


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    passages = load_passages()
    data = get_split()
    answerable = data[data["repondabilite"] == "répondable"]
    ex_dev = answerable[answerable["subset"] == "dev"][["question_id", "question", "passage_id"]].to_dict("records")
    ex_test = answerable[answerable["subset"] == "test"][["question_id", "question", "passage_id"]].to_dict("records")

    print(f"Passages indexés : {len(passages)} | DEV : {len(ex_dev)} | TEST : {len(ex_test)}")
    print(f"Modèle embeddings : {DEFAULT_MODEL}")

    # 1) Indexation TF-IDF (meilleure config DEV de la phase 3 : C_1-2)
    t0 = time.perf_counter()
    tfidf_r = TfidfRetriever(tokenizer=tokenize_nostop, ngram_range=(1, 2)).fit(passages)
    tfidf_fit_s = time.perf_counter() - t0
    tfidf_mem_kb = tfidf_memory_bytes(tfidf_r) / 1024

    # 2) Indexation Embeddings (calcul complet sans cache pour mesurer le vrai temps d'indexation)
    sem_r = SemanticRetriever(model_name=DEFAULT_MODEL)
    t0 = time.perf_counter()
    sem_r.fit(passages, use_cache=False, show_progress_bar=False)
    sem_fit_s = time.perf_counter() - t0
    # Sauvegarde du cache pour réutilisation rapide par l'API
    sem_r.fit(passages, use_cache=True, show_progress_bar=False)
    sem_mem_kb = sem_r.memory_bytes() / 1024

    # Ré-encoder en utilisant le cache (juste pour vérifier que le cache existe et fonctionne)
    t0 = time.perf_counter()
    sem_r._ensure_model()  # déjà chargé
    _ = sem_r.search(ex_dev[0]["question"], k=1)  # warmup
    _ = tfidf_r.search(ex_dev[0]["question"], k=1)

    # 3) Moteurs hybrides
    hybrid_rrf = HybridRetriever(tfidf_r, sem_r, mode="rrf", rrf_k=60).fit(passages)
    hybrid_w50 = HybridRetriever(tfidf_r, sem_r, mode="weighted", alpha=0.5).fit(passages)
    hybrid_w60 = HybridRetriever(tfidf_r, sem_r, mode="weighted", alpha=0.6).fit(passages)
    hybrid_w40 = HybridRetriever(tfidf_r, sem_r, mode="weighted", alpha=0.4).fit(passages)

    retrievers = {
        "tfidf_C_1-2": (tfidf_r, tfidf_fit_s, tfidf_mem_kb),
        "embeddings_minilm": (sem_r, sem_fit_s, sem_mem_kb),
        "hybrid_rrf": (hybrid_rrf, tfidf_fit_s + sem_fit_s, tfidf_mem_kb + sem_mem_kb),
        "hybrid_weighted_0.4": (hybrid_w40, tfidf_fit_s + sem_fit_s, tfidf_mem_kb + sem_mem_kb),
        "hybrid_weighted_0.5": (hybrid_w50, tfidf_fit_s + sem_fit_s, tfidf_mem_kb + sem_mem_kb),
        "hybrid_weighted_0.6": (hybrid_w60, tfidf_fit_s + sem_fit_s, tfidf_mem_kb + sem_mem_kb),
    }

    # Évaluation DEV
    dev_rows = []
    ranked_dev = {}
    for name, (ret, fit_s, mem_kb) in retrievers.items():
        res, ranked = evaluate(ret, ex_dev, ks=(1, 3, 5))
        dev_rows.append({
            "methode": name,
            **res,
            "temps_index_s": round(fit_s, 3),
            "memoire_index_kb": round(mem_kb, 1),
        })
        ranked_dev[name] = ranked

    dev_df = pd.DataFrame(dev_rows)
    dev_df.to_csv(REPORTS_DIR / "semantic_dev.csv", index=False)
    print("\n=== Résultats DEV ===")
    print(dev_df.round(3).to_string(index=False))

    # Sélection de la meilleure variante hybride uniquement sur DEV
    hybrid_dev = dev_df[dev_df["methode"].str.startswith("hybrid_")]
    best_hybrid_name = hybrid_dev.sort_values(["MRR@5", "Recall@1"], ascending=False).iloc[0]["methode"]
    print(f"\nMeilleure variante hybride sélectionnée sur DEV : {best_hybrid_name}")

    # Évaluation TEST (les 3 familles principales : tfidf, embeddings, meilleur hybride)
    test_rows = []
    for name in ["tfidf_C_1-2", "embeddings_minilm", best_hybrid_name]:
        ret, fit_s, mem_kb = retrievers[name]
        res, _ = evaluate(ret, ex_test, ks=(1, 3, 5))
        test_rows.append({
            "methode": name,
            **res,
            "temps_index_s": round(fit_s, 3),
            "memoire_index_kb": round(mem_kb, 1),
        })

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(REPORTS_DIR / "semantic_test_final.csv", index=False)
    print("\n=== Résultats TEST final ===")
    print(test_df.round(3).to_string(index=False))

    # Sauvegarde des erreurs du moteur sémantique sur DEV pour analyse qualitative
    by_id = {p["passage_id"]: p for p in passages}
    sem_errs = []
    for e, ids in zip(ex_dev, ranked_dev["embeddings_minilm"]):
        tfidf_ids = ranked_dev["tfidf_C_1-2"][ex_dev.index(e)]
        sem_hit1 = bool(ids and ids[0] == e["passage_id"])
        tfidf_hit1 = bool(tfidf_ids and tfidf_ids[0] == e["passage_id"])
        if not sem_hit1:
            sem_errs.append({
                "question_id": e["question_id"],
                "question": e["question"],
                "passage_attendu": e["passage_id"],
                "rang_embeddings": ids.index(e["passage_id"]) + 1 if e["passage_id"] in ids else None,
                "rang_tfidf": tfidf_ids.index(e["passage_id"]) + 1 if e["passage_id"] in tfidf_ids else None,
                "top1_embeddings": ids[0] if ids else None,
                "top1_tfidf": tfidf_ids[0] if tfidf_ids else None,
                "extrait_attendu": by_id[e["passage_id"]]["texte_extrait"][:150],
                "extrait_top1_emb": by_id[ids[0]]["texte_extrait"][:150] if ids else "",
            })
    pd.DataFrame(sem_errs).to_csv(REPORTS_DIR / "erreurs_semantic_dev.csv", index=False)

    # Analyse complémentaire TF-IDF vs Embeddings sur DEV (gains / pertes)
    both_ok = tfidf_only = sem_only = both_ko = 0
    for e, t_ids, s_ids in zip(ex_dev, ranked_dev["tfidf_C_1-2"], ranked_dev["embeddings_minilm"]):
        t_ok = bool(t_ids and t_ids[0] == e["passage_id"])
        s_ok = bool(s_ids and s_ids[0] == e["passage_id"])
        if t_ok and s_ok:
            both_ok += 1
        elif t_ok and not s_ok:
            tfidf_only += 1
        elif not t_ok and s_ok:
            sem_only += 1
        else:
            both_ko += 1
    comp = {
        "both_top1_ok": both_ok,
        "tfidf_only_top1_ok": tfidf_only,
        "embeddings_only_top1_ok": sem_only,
        "both_top1_ko": both_ko,
        "best_hybrid": best_hybrid_name,
        "model_name": DEFAULT_MODEL,
        "executed_at": datetime.now(timezone.utc).isoformat(),
    }
    (ARTIFACTS_DIR / "semantic_meta.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(f"\nComplémentarité top-1 DEV : {comp}")

    # Graphique de comparaison sur TEST
    metrics = ["Recall@1", "Recall@3", "Recall@5", "MRR@5"]
    x = np.arange(len(metrics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, row in test_df.iterrows():
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=row["methode"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Comparaison des moteurs de recherche (TEST final, n=51)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "comparaison_retrieval.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
