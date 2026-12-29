# nlp/train_transformer.py
"""Phase 6 : Comparaison scientifique et expérience d'ablation avec Transformer.

Compare sur EXACTEMENT la même séparation DEV / TEST (`type`, classes >= 5 exemples) :
  (A) TF-IDF + LinearSVC (baseline)
  (B) Embeddings multilingues figés (`paraphrase-multilingual-MiniLM-L12-v2`) + LogisticRegression / LinearSVC
  (C) Transformer français fine-tuné (`camembert-base`) avec sélection du meilleur epoch
      sur un sous-split de validation interne issu de DEV (jamais sur TEST !).

Réalise également une expérience d'ablation sur le meilleur modèle classique / embeddings :
  - Suppression de la normalisation / stopwords vs normalisation complète
  - Fraction des données d'entraînement (50 %, 75 %, 100 % de DEV)
  - Longueur maximale `max_length` pour le Transformer (64 vs 128 tokens)
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from nlp.dataset import get_split
from nlp.preprocess import tokenize
from nlp.retrieval_semantic import DEFAULT_MODEL

SEED = 42
MIN_CLASS_COUNT = 5
CHECKPOINT = "camembert-base"
REPORTS_DIR = Path("reports")
ARTIFACTS_DIR = Path("artifacts")


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 128):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def eval_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def train_camembert(
    X_train: list[str],
    y_train: list[int],
    X_val: list[str],
    y_val: list[int],
    X_test: list[str],
    y_test: list[int],
    num_labels: int,
    max_length: int = 128,
    epochs: int = 6,
    batch_size: int = 8,
    lr: float = 3e-5,
    seed: int = SEED,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=num_labels)
    model.to(device)

    train_ds = TextClsDataset(X_train, y_train, tokenizer, max_length=max_length)
    val_ds = TextClsDataset(X_val, y_val, tokenizer, max_length=max_length)
    test_ds = TextClsDataset(X_test, y_test, tokenizer, max_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    # Pondération légère inverse de la fréquence pour classes déséquilibrées
    counts = np.bincount(y_train, minlength=num_labels).astype(float)
    weights = counts.sum() / np.maximum(counts * num_labels, 1.0)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def predict(loader):
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
                trues.extend(labels.cpu().tolist())
        return np.array(trues), np.array(preds)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        yv_true, yv_pred = predict(val_loader)
        val_f1 = f1_score(yv_true, yv_pred, average="macro", zero_division=0)
        avg_loss = total_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), "val_f1_macro": round(float(val_f1), 4)})
        print(f"  [CamemBERT max_len={max_length}] Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_f1_macro={val_f1:.3f}")
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    t1 = time.perf_counter()
    yt_true, yt_pred = predict(test_loader)
    infer_ms = (time.perf_counter() - t1) * 1000 / max(len(X_test), 1)

    metrics = eval_metrics(yt_true, yt_pred)
    return {
        "metrics": metrics,
        "y_pred": yt_pred,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "train_time_s": round(train_s, 2),
        "infer_ms_per_q": round(infer_ms, 2),
        "history": history,
        "device": str(device),
    }


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    set_seed(SEED)

    data = get_split()
    counts = data["type"].value_counts()
    valid_classes = sorted(counts[counts >= MIN_CLASS_COUNT].index.tolist())
    sub = data[data["type"].isin(valid_classes)].copy().reset_index(drop=True)

    label2id = {lbl: i for i, lbl in enumerate(valid_classes)}
    id2label = {i: lbl for lbl, i in label2id.items()}

    dev = sub[sub["subset"] == "dev"].copy().reset_index(drop=True)
    test = sub[sub["subset"] == "test"].copy().reset_index(drop=True)

    y_dev_all = dev["type"].map(label2id).values
    y_test = test["type"].map(label2id).values

    # Sous-split train/val interne à DEV pour early stopping du Transformer (sans toucher TEST)
    X_tr, X_val, y_tr, y_val = train_test_split(
        dev["question"].tolist(),
        y_dev_all.tolist(),
        test_size=0.2,
        random_state=SEED,
        stratify=y_dev_all,
    )

    print(f"Tâche : type ({len(valid_classes)} classes) | dev={len(dev)} "
          f"(train_interne={len(X_tr)}, val_interne={len(X_val)}) | test={len(test)}")

    results = []

    # (A) Baseline TF-IDF + LinearSVC (entraîné sur tout DEV, évalué sur TEST)
    t0 = time.perf_counter()
    svc_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None,
            ngram_range=(1, 2), sublinear_tf=True,
        )),
        ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
    ])
    svc_pipe.fit(dev["question"], y_dev_all)
    t_svc = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred_svc = svc_pipe.predict(test["question"])
    inf_svc = (time.perf_counter() - t1) * 1000 / len(test)
    results.append({
        "methode": "A_TFIDF_LinearSVC",
        **eval_metrics(y_test, pred_svc),
        "train_time_s": round(t_svc, 3),
        "infer_ms_per_q": round(inf_svc, 3),
        "device": "cpu",
    })

    # (B) Embeddings multilingues figés + LogisticRegression / LinearSVC
    from sentence_transformers import SentenceTransformer
    t0 = time.perf_counter()
    st_model = SentenceTransformer(DEFAULT_MODEL)
    E_dev = st_model.encode(dev["question"].tolist(), normalize_embeddings=True, convert_to_numpy=True)
    E_test = st_model.encode(test["question"].tolist(), normalize_embeddings=True, convert_to_numpy=True)
    enc_s = time.perf_counter() - t0

    for clf_name, clf in [
        ("B_Embeddings_LogReg", LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced", random_state=SEED)),
        ("B_Embeddings_LinearSVC", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
    ]:
        t0 = time.perf_counter()
        clf.fit(E_dev, y_dev_all)
        fit_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred_b = clf.predict(E_test)
        inf_b = (time.perf_counter() - t1) * 1000 / len(test)
        results.append({
            "methode": clf_name,
            **eval_metrics(y_test, pred_b),
            "train_time_s": round(enc_s + fit_s, 3),
            "infer_ms_per_q": round(inf_b, 3),
            "device": "cpu",
        })

    # (C) CamemBERT fine-tuné (max_length=128)
    print("\nFine-tuning CamemBERT (max_length=128)...")
    res_c128 = train_camembert(
        X_tr, y_tr, X_val, y_val,
        test["question"].tolist(), y_test.tolist(),
        num_labels=len(valid_classes),
        max_length=128,
        epochs=6,
        batch_size=8,
        lr=3e-5,
        seed=SEED,
    )
    results.append({
        "methode": f"C_CamemBERT_finetuned_L128 (ep={res_c128['best_epoch']})",
        **res_c128["metrics"],
        "train_time_s": res_c128["train_time_s"],
        "infer_ms_per_q": res_c128["infer_ms_per_q"],
        "device": res_c128["device"],
    })

    comp_df = pd.DataFrame(results)
    comp_df.to_csv(REPORTS_DIR / "transformer_comparison.csv", index=False)
    print("\n=== Comparaison A / B / C (TEST gelé) ===")
    print(comp_df.round(3).to_string(index=False))

    # Sauvegarder matrice de confusion CamemBERT
    cm = confusion_matrix(y_test, res_c128["y_pred"], labels=list(range(len(valid_classes))))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(valid_classes)),
        yticks=np.arange(len(valid_classes)),
        xticklabels=valid_classes,
        yticklabels=valid_classes,
        ylabel="Classe réelle",
        xlabel="Classe prédite",
        title="Matrice de confusion — CamemBERT fine-tuné (TEST)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix_camembert.png", dpi=150)
    plt.close(fig)

    # Expériences d'ablation (Section 11.4)
    ablation_rows = []
    # 1) Normalisation supprimée vs normalisation complète (TF-IDF + LinearSVC)
    for label, kwargs in [
        ("TFIDF_SVC_sans_normalisation", dict(lowercase=False, ngram_range=(1, 2), sublinear_tf=True)),
        ("TFIDF_SVC_avec_normalisation", dict(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)),
        ("TFIDF_SVC_unigrammes_seuls", dict(tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 1), sublinear_tf=True)),
    ]:
        p = Pipeline([
            ("tfidf", TfidfVectorizer(**kwargs)),
            ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED, max_iter=5000)),
        ])
        p.fit(dev["question"], y_dev_all)
        ablation_rows.append({
            "ablation": label,
            "variable": "representation",
            **eval_metrics(y_test, p.predict(test["question"])),
        })

    # 2) Taille du jeu d'entraînement (50 %, 75 %, 100 % de DEV) — moyenne sur 3 graines
    for frac in [0.5, 0.75, 1.0]:
        f1s, accs = [], []
        for s in [42, 43, 44]:
            if frac < 1.0:
                Xq, _, yq, _ = train_test_split(
                    dev["question"], y_dev_all, train_size=frac, random_state=s, stratify=y_dev_all
                )
            else:
                Xq, yq = dev["question"], y_dev_all
            p = Pipeline([
                ("tfidf", TfidfVectorizer(
                    tokenizer=tokenize, lowercase=False, token_pattern=None,
                    ngram_range=(1, 2), sublinear_tf=True,
                )),
                ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=s, max_iter=5000)),
            ])
            p.fit(Xq, yq)
            yp = p.predict(test["question"])
            f1s.append(f1_score(y_test, yp, average="macro", zero_division=0))
            accs.append(accuracy_score(y_test, yp))
        ablation_rows.append({
            "ablation": f"TFIDF_SVC_train_{int(frac * 100)}pct",
            "variable": "taille_train",
            "accuracy": float(np.mean(accs)),
            "precision_macro": float("nan"),
            "recall_macro": float("nan"),
            "f1_macro": float(np.mean(f1s)),
            "f1_weighted": float("nan"),
        })

    # 3) Longueur maximale CamemBERT (64 vs 128)
    print("\nAblation CamemBERT (max_length=64)...")
    res_c64 = train_camembert(
        X_tr, y_tr, X_val, y_val,
        test["question"].tolist(), y_test.tolist(),
        num_labels=len(valid_classes),
        max_length=64,
        epochs=6,
        batch_size=8,
        lr=3e-5,
        seed=SEED,
    )
    ablation_rows.append({
        "ablation": f"CamemBERT_max_length_64 (ep={res_c64['best_epoch']})",
        "variable": "max_length",
        **res_c64["metrics"],
    })
    ablation_rows.append({
        "ablation": f"CamemBERT_max_length_128 (ep={res_c128['best_epoch']})",
        "variable": "max_length",
        **res_c128["metrics"],
    })

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(REPORTS_DIR / "ablation_results.csv", index=False)
    print("\n=== Résultats Ablation ===")
    print(abl_df.round(3).to_string(index=False))

    # Sauvegarde des métadonnées et historique CamemBERT
    meta = {
        "checkpoint": CHECKPOINT,
        "embedding_model": DEFAULT_MODEL,
        "classes": valid_classes,
        "seed": SEED,
        "max_length_128_history": res_c128["history"],
        "max_length_64_history": res_c64["history"],
        "device": res_c128["device"],
        "torch_version": torch.__version__,
    }
    (ARTIFACTS_DIR / "transformer_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
