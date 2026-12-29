# nlp/calibrate_threshold.py
"""Phase 7 : Calibration des seuils d'abstention UNIQUEMENT sur DEV.

Compare les distributions de scores top-1 entre questions répondables et non répondables
pour chaque moteur (`tfidf`, `embeddings`, `hybrid`), choisit le seuil maximisant le score F1
de détection de répondabilité (ou minimisant les fausses réponses avec bonne couverture)
sur DEV, puis évalue UNE SEULE FOIS sur le TEST gelé.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from nlp.dataset import get_split, load_passages
from nlp.preprocess import tokenize_nostop
from nlp.retrieval_semantic import DEFAULT_MODEL, HybridRetriever, SemanticRetriever
from nlp.retrieval_tfidf import TfidfRetriever

REPORTS_DIR = Path("reports")
ARTIFACTS_DIR = Path("artifacts")


def collect_scores(retriever, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    scores = []
    top_ids = []
    for q in df["question"]:
        hits = retriever.search(q, k=1)
        if hits:
            scores.append(float(hits[0]["score"]))
            top_ids.append(hits[0]["passage_id"])
        else:
            scores.append(0.0)
            top_ids.append("")
    is_answerable = (df["repondabilite"] == "répondable").astype(int).values
    return np.asarray(scores, dtype=float), is_answerable, top_ids


def evaluate_threshold(scores, is_ans, top_ids, gold_pids, th: float) -> dict:
    answered = scores >= th
    # Répondabilité binaire (prédire "répondre" vs "s'abstenir")
    f1_rep = f1_score(is_ans, answered.astype(int), average="macro", zero_division=0)
    ans_mask = is_ans == 1
    non_mask = is_ans == 0
    # Taux de couverture sur questions répondables
    couverture_rep = float(answered[ans_mask].mean()) if ans_mask.any() else 0.0
    # Taux d'abstention correcte sur questions hors corpus / non répondables
    abstention_non_rep = float((~answered[non_mask]).mean()) if non_mask.any() else 0.0
    # Taux de fausses réponses sur questions non répondables
    fausse_rep_non_rep = float(answered[non_mask].mean()) if non_mask.any() else 0.0
    # Taux d'abstention global
    taux_abstention = float((~answered).mean())
    # Exactitude sourcée sur les questions auxquelles le système répond
    correct_source = np.array([
        (tid == gpid) if is_a == 1 else False
        for tid, gpid, is_a in zip(top_ids, gold_pids, is_ans)
    ])
    precision_quand_repond = float(correct_source[answered].mean()) if answered.any() else 0.0
    return {
        "seuil": round(float(th), 4),
        "f1_macro_abstention": float(f1_rep),
        "couverture_repondables": couverture_rep,
        "abstention_non_repondables": abstention_non_rep,
        "fausse_reponse_non_rep": fausse_rep_non_rep,
        "taux_abstention_global": taux_abstention,
        "precision_source_si_reponse": precision_quand_repond,
    }


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    passages = load_passages()
    data = get_split()
    dev = data[data["subset"] == "dev"].reset_index(drop=True)
    test = data[data["subset"] == "test"].reset_index(drop=True)

    # Charger la meilleure config hybride trouvée en phase 5
    best_hybrid_mode = ("weighted", 0.5)
    meta_path = ARTIFACTS_DIR / "semantic_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        bh = meta.get("best_hybrid", "")
        if bh == "hybrid_rrf":
            best_hybrid_mode = ("rrf", 0.5)
        elif bh.startswith("hybrid_weighted_"):
            best_hybrid_mode = ("weighted", float(bh.split("_")[-1]))

    tfidf_r = TfidfRetriever(tokenizer=tokenize_nostop, ngram_range=(1, 2)).fit(passages)
    sem_r = SemanticRetriever(model_name=DEFAULT_MODEL).fit(passages, use_cache=True)
    hybrid_r = HybridRetriever(
        tfidf_r, sem_r, mode=best_hybrid_mode[0], alpha=best_hybrid_mode[1]
    ).fit(passages)

    engines = {
        "tfidf": tfidf_r,
        "embeddings": sem_r,
        "hybrid": hybrid_r,
    }

    thresholds = {}
    summary_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4))

    for ax, (name, ret) in zip(axes, engines.items()):
        s_dev, y_dev, ids_dev = collect_scores(ret, dev)
        s_test, y_test, ids_test = collect_scores(ret, test)

        # Grille de seuils entre min et max observés sur DEV
        grid = np.linspace(float(s_dev.min()), float(s_dev.max()), 60)
        curve = [
            evaluate_threshold(s_dev, y_dev, ids_dev, dev["passage_id"].tolist(), th)
            for th in grid
        ]
        curve_df = pd.DataFrame(curve)
        # Sélection sur DEV : maximiser f1_macro_abstention, puis couverture_repondables
        best_row = curve_df.sort_values(
            ["f1_macro_abstention", "couverture_repondables"], ascending=False
        ).iloc[0]
        best_th = float(best_row["seuil"])
        thresholds[name] = round(best_th, 4)

        # Évaluation sur DEV et sur TEST avec ce seuil figé
        dev_eval = evaluate_threshold(s_dev, y_dev, ids_dev, dev["passage_id"].tolist(), best_th)
        test_eval = evaluate_threshold(s_test, y_test, ids_test, test["passage_id"].tolist(), best_th)

        summary_rows.append({"methode": name, "subset": "dev", **dev_eval,
                             "score_moy_rep": float(s_dev[y_dev == 1].mean()),
                             "score_moy_non_rep": float(s_dev[y_dev == 0].mean())})
        summary_rows.append({"methode": name, "subset": "test", **test_eval,
                             "score_moy_rep": float(s_test[y_test == 1].mean()),
                             "score_moy_non_rep": float(s_test[y_test == 0].mean())})

        # Comparaison baseline sans abstention (seuil = 0)
        test_no_abs = evaluate_threshold(s_test, y_test, ids_test, test["passage_id"].tolist(), 0.0)
        summary_rows.append({"methode": f"{name}_sans_seuil", "subset": "test", **test_no_abs,
                             "score_moy_rep": float(s_test[y_test == 1].mean()),
                             "score_moy_non_rep": float(s_test[y_test == 0].mean())})

        # Graphique distribution DEV + seuil retenu
        ax.hist(s_dev[y_dev == 1], bins=15, alpha=0.65, label=f"Répondables (n={int(y_dev.sum())})")
        ax.hist(s_dev[y_dev == 0], bins=10, alpha=0.75, label=f"Non répondables (n={int((y_dev == 0).sum())})")
        ax.axvline(best_th, color="red", linestyle="--", linewidth=1.8, label=f"Seuil={best_th:.3f}")
        ax.set_title(f"Distribution scores DEV ({name})")
        ax.set_xlabel("Score top-1")
        ax.set_ylabel("Nombre de questions")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "calibration_seuils.png", dpi=150)
    plt.close(fig)

    out_df = pd.DataFrame(summary_rows)
    out_df.to_csv(REPORTS_DIR / "calibration_seuils.csv", index=False)
    payload = {
        "thresholds": thresholds,
        "hybrid_mode": best_hybrid_mode[0],
        "hybrid_alpha": best_hybrid_mode[1],
        "calibration_subset": "dev",
        "criterion": "max f1_macro_abstention then couverture_repondables on DEV",
    }
    (ARTIFACTS_DIR / "thresholds.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== Calibration des seuils d'abstention ===")
    print(out_df.round(3).to_string(index=False))
    print("\nSeuils sauvegardés dans artifacts/thresholds.json :", payload)


if __name__ == "__main__":
    main()
