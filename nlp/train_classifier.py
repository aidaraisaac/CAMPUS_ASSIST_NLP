# nlp/train_classifier.py
"""Phase 4 : Classification supervisée (type de question et difficulté).

Protocole scientifique :
- Analyse préalable des distributions réelles des classes (`type`, `difficulte`, `repondabilite`).
- Comparaison de deux schémas de validation sur DEV :
    1) StratifiedKFold (stratifié par classe)
    2) StratifiedGroupKFold (groupé par passage_id pour éviter toute fuite inter-passages)
- Comparaison équitable de 4 modèles classiques :
    MultinomialNB, LogisticRegression, LinearSVC, MLPClassifier
- Sélection du meilleur modèle UNIQUEMENT sur DEV (validation croisée),
  puis évaluation finale UNIQUE sur le jeu TEST gelé (`data/split_questions.csv`).
- Calcul d'un intervalle de confiance bootstrap (95 %) pour la macro-F1 sur TEST.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from backend.database import connect
from nlp.dataset import get_split
from nlp.preprocess import tokenize

SEED = 42
MIN_CLASS_COUNT = 5
REPORTS_DIR = Path("reports")
ARTIFACTS_DIR = Path("artifacts")


def load_full_split() -> pd.DataFrame:
    """Charge les questions avec leur split DEV/TEST gelé et la colonne `difficulte`."""
    split_df = get_split()
    with connect() as con:
        diff_df = pd.read_sql_query("SELECT question_id, difficulte FROM questions", con)
    return split_df.merge(diff_df, on="question_id", how="left")


def build_models(seed: int = SEED) -> dict[str, Pipeline]:
    """Construit les 4 pipelines TF-IDF + classificateur avec la même représentation."""
    def vec():
        return TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )

    return {
        "MultinomialNB": Pipeline([
            ("tfidf", vec()),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "LogisticRegression": Pipeline([
            ("tfidf", vec()),
            ("clf", LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced", random_state=seed)),
        ]),
        "LinearSVC": Pipeline([
            ("tfidf", vec()),
            ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=seed, max_iter=5000)),
        ]),
        "MLP": Pipeline([
            ("tfidf", vec()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64,),
                activation="relu",
                alpha=1e-2,
                max_iter=400,
                random_state=seed,
            )),
        ]),
    }


def bootstrap_macro_f1_ci(y_true, y_pred, n_boot: int = 1000, seed: int = SEED) -> tuple[float, float]:
    """Intervalle de confiance à 95 % par rééchantillonnage bootstrap."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def plot_confusion(cm: np.ndarray, labels: list[str], title: str, out_path: Path):
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.9), max(5, len(labels) * 0.75)))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Classe réelle",
        xlabel="Classe prédite",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_task(df: pd.DataFrame, target: str, task_name: str, save_artifact: bool = False) -> dict:
    """Exécute la validation croisée (stratifiée vs groupée) et l'évaluation TEST."""
    print(f"\n{'=' * 70}\nTÂCHE : {task_name} (cible = '{target}')\n{'=' * 70}")
    raw_counts = df[target].value_counts(dropna=False)
    print("Distribution brute :")
    print(raw_counts.to_string())

    valid_classes = raw_counts[raw_counts >= MIN_CLASS_COUNT].index.tolist()
    excluded = raw_counts[raw_counts < MIN_CLASS_COUNT].to_dict()
    if excluded:
        print(f"Classes exclues (effectif < {MIN_CLASS_COUNT}) : {excluded}")

    sub = df[df[target].isin(valid_classes)].copy().reset_index(drop=True)
    dev = sub[sub["subset"] == "dev"].copy().reset_index(drop=True)
    test = sub[sub["subset"] == "test"].copy().reset_index(drop=True)

    # Vérifier que chaque classe de test existe aussi dans dev
    dev_counts = dev[target].value_counts()
    missing_in_dev = set(test[target].unique()) - set(dev_counts.index)
    if missing_in_dev:
        raise ValueError(f"Classes absentes de DEV pour {target} : {missing_in_dev}")

    min_dev_count = int(dev_counts.min())
    n_splits = min(5, min_dev_count)
    if n_splits < 2:
        raise ValueError(f"Pas assez d'exemples dans DEV pour la CV (min={min_dev_count})")

    print(f"\nEffectifs retenus : total={len(sub)}, dev={len(dev)}, test={len(test)}, "
          f"classes={len(valid_classes)}, n_splits CV={n_splits}")

    # Vérifier chevauchement de passage_id entre DEV et TEST
    overlap = set(dev["passage_id"]) & set(test["passage_id"])
    print(f"Passages partagés entre DEV et TEST (risque de fuite potentiel) : {len(overlap)}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    cv_rows = []
    models = build_models(SEED)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
    }

    for name, pipe in models.items():
        # 1) CV stratifiée classique
        res_s = cross_validate(pipe, dev["question"], dev[target], cv=skf, scoring=scoring)
        cv_rows.append({
            "tache": task_name,
            "modele": name,
            "split": f"StratifiedKFold-{n_splits}",
            "accuracy_mean": float(res_s["test_accuracy"].mean()),
            "accuracy_std": float(res_s["test_accuracy"].std()),
            "f1_macro_mean": float(res_s["test_f1_macro"].mean()),
            "f1_macro_std": float(res_s["test_f1_macro"].std()),
            "precision_macro_mean": float(res_s["test_precision_macro"].mean()),
            "recall_macro_mean": float(res_s["test_recall_macro"].mean()),
        })
        # 2) CV stratifiée groupée par passage_id
        res_g = cross_validate(
            pipe, dev["question"], dev[target],
            groups=dev["passage_id"], cv=sgkf, scoring=scoring,
        )
        cv_rows.append({
            "tache": task_name,
            "modele": name,
            "split": f"StratifiedGroupKFold-{n_splits}",
            "accuracy_mean": float(res_g["test_accuracy"].mean()),
            "accuracy_std": float(res_g["test_accuracy"].std()),
            "f1_macro_mean": float(res_g["test_f1_macro"].mean()),
            "f1_macro_std": float(res_g["test_f1_macro"].std()),
            "precision_macro_mean": float(res_g["test_precision_macro"].mean()),
            "recall_macro_mean": float(res_g["test_recall_macro"].mean()),
        })

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(REPORTS_DIR / f"classification_{task_name}_cv.csv", index=False)
    print("\nRésultats CV sur DEV :")
    print(cv_df.round(3).to_string(index=False))

    # Sélection du meilleur modèle UNIQUEMENT selon la CV groupée sur DEV
    grouped_cv = cv_df[cv_df["split"].str.startswith("StratifiedGroupKFold")]
    best_name = grouped_cv.sort_values("f1_macro_mean", ascending=False).iloc[0]["modele"]
    print(f"\nMeilleur modèle sélectionné sur DEV (CV groupée) : {best_name}")

    # Évaluation de TOUS les modèles sur le TEST gelé (pour comparaison équitable)
    labels = sorted(valid_classes)
    test_rows = []
    fitted_models = {}
    preds_by_model = {}

    for name, pipe in build_models(SEED).items():
        t0 = time.perf_counter()
        pipe.fit(dev["question"], dev[target])
        train_ms = (time.perf_counter() - t0) * 1000
        y_pred = pipe.predict(test["question"])
        y_true = test[target].values

        f1_m = f1_score(y_true, y_pred, average="macro", zero_division=0)
        ci_low, ci_high = bootstrap_macro_f1_ci(y_true, y_pred)

        test_rows.append({
            "tache": task_name,
            "modele": name,
            "selected_on_dev": name == best_name,
            "n_train": len(dev),
            "n_test": len(test),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_m),
            "f1_macro_ci95_low": ci_low,
            "f1_macro_ci95_high": ci_high,
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "train_time_ms": round(train_ms, 2),
        })
        fitted_models[name] = pipe
        preds_by_model[name] = y_pred

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(REPORTS_DIR / f"classification_{task_name}_test.csv", index=False)
    print("\nRésultats sur TEST gelé :")
    print(test_df.round(3).to_string(index=False))

    # Matrice de confusion et rapport détaillé pour le modèle sélectionné
    best_pred = preds_by_model[best_name]
    print(f"\nRapport détaillé ({best_name}) sur TEST :")
    print(classification_report(test[target], best_pred, labels=labels, zero_division=0))

    cm = confusion_matrix(test[target], best_pred, labels=labels)
    plot_confusion(
        cm, labels,
        f"Matrice de confusion — {task_name} ({best_name}, TEST)",
        REPORTS_DIR / f"confusion_matrix_{task_name}.png",
    )

    # Sauvegarde des erreurs du modèle sélectionné
    errs = test.copy()
    errs["prediction"] = best_pred
    errs["correct"] = errs[target] == errs["prediction"]
    errs[~errs["correct"]][["question_id", "question", "passage_id", target, "prediction"]].to_csv(
        REPORTS_DIR / f"classification_{task_name}_errors.csv", index=False
    )

    if save_artifact:
        ARTIFACTS_DIR.mkdir(exist_ok=True)
        # Pour le déploiement API, on réentraîne le modèle sélectionné sur l'ensemble des classes retenues?
        # Non, on garde le modèle entraîné sur DEV pour que le score TEST reste fidèle, OU on sauvegarde metadata.
        # Sauvegardons le modèle exact évalué sur TEST (entraîné sur DEV) + métadonnées transparentes.
        dump(fitted_models[best_name], ARTIFACTS_DIR / "classifier.joblib")
        meta = {
            "target": target,
            "best_model": best_name,
            "selection_criterion": f"StratifiedGroupKFold-{n_splits} f1_macro on DEV",
            "classes": labels,
            "excluded_rare_classes": excluded,
            "min_class_count": MIN_CLASS_COUNT,
            "seed": SEED,
            "n_train": len(dev),
            "n_test": len(test),
            "test_metrics": test_df[test_df["modele"] == best_name].iloc[0].to_dict(),
        }
        (ARTIFACTS_DIR / "classifier_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Modèle sauvegardé : {ARTIFACTS_DIR / 'classifier.joblib'}")

    return {"best_model": best_name, "cv": cv_df, "test": test_df, "labels": labels}


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    df = load_full_split()
    print(f"Dataset chargé : {len(df)} questions, {df['passage_id'].nunique()} passages")
    print("Split gelé :")
    print(df.groupby(["subset", "repondabilite"]).size().to_string())

    # Tâche principale : type de question (classes >= 5 exemples)
    run_task(df, target="type", task_name="type", save_artifact=True)

    # Tâche secondaire : niveau de difficulté (3 classes, toutes les 178 questions)
    run_task(df, target="difficulte", task_name="difficulte", save_artifact=False)


if __name__ == "__main__":
    main()
