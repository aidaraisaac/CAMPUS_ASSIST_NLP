# nlp/experiment_tfidf.py
# Usage :
#   python -m nlp.experiment_tfidf                  -> compare les configs sur DEV
#   python -m nlp.experiment_tfidf --final B_1-2    -> evalue UNE config sur TEST (une seule fois)
import argparse
from pathlib import Path

import pandas as pd


from nlp.dataset import get_split, load_passages
from nlp.evaluate_retrieval import evaluate
from nlp.preprocess import tokenize, tokenize_nostop
from nlp.retrieval_tfidf import TfidfRetriever

CONFIGS = {
    "A_1-1": dict(tokenizer=None, ngram_range=(1, 1)),
    "A_1-2": dict(tokenizer=None, ngram_range=(1, 2)),
    "B_1-1": dict(tokenizer=tokenize, ngram_range=(1, 1)),
    "B_1-2": dict(tokenizer=tokenize, ngram_range=(1, 2)),
    "C_1-1": dict(tokenizer=tokenize_nostop, ngram_range=(1, 1)),
    "C_1-2": dict(tokenizer=tokenize_nostop, ngram_range=(1, 2)),
}

parser = argparse.ArgumentParser()
parser.add_argument("--final", choices=list(CONFIGS), help="evaluation unique sur TEST")
args = parser.parse_args()

Path("reports").mkdir(exist_ok=True)
passages = load_passages()            # TOUS les passages sont indexes
data = get_split()
answerable = data[data["repondabilite"] == "répondable"]


def examples(subset):
    sub = answerable[answerable["subset"] == subset]
    return sub[["question_id", "question", "passage_id"]].to_dict("records")


if args.final:
    ex = examples("test")
    r = TfidfRetriever(**CONFIGS[args.final]).fit(passages)
    res, _ = evaluate(r, ex)
    print(f"TEST ({len(ex)} questions repondables) - config {args.final}")
    print(res)
    pd.DataFrame([{"config": args.final, **res}]).to_csv(
        "reports/tfidf_test_final.csv", index=False)
    raise SystemExit

ex_dev = examples("dev")
rows, ranked_by_cfg = [], {}
for name, cfg in CONFIGS.items():
    r = TfidfRetriever(**cfg).fit(passages)
    res, ranked = evaluate(r, ex_dev)
    rows.append({"config": name, **res})
    ranked_by_cfg[name] = (r, ranked)
table = pd.DataFrame(rows).round(3)
print(f"DEV : {len(ex_dev)} questions repondables, {len(passages)} passages indexes")
print(table.to_string(index=False))
table.to_csv("reports/tfidf_dev.csv", index=False)

# Erreurs de la meilleure config sur DEV (a analyser a la main)
best = table.sort_values(["MRR@5", "Recall@1"], ascending=False).iloc[0]["config"]
print("\nMeilleure config sur DEV :", best)
retriever, ranked = ranked_by_cfg[best]
by_id = {p["passage_id"]: p for p in passages}
errs = []
for e, ids in zip(ex_dev, ranked):
    if not ids or ids[0] != e["passage_id"]:
        errs.append({
            "question_id": e["question_id"], "question": e["question"],
            "passage_attendu": e["passage_id"],
            "rang_attendu": ids.index(e["passage_id"]) + 1 if e["passage_id"] in ids else None,
            "passage_top1": ids[0] if ids else None,
            "extrait_attendu": by_id[e["passage_id"]]["texte_extrait"][:150],
            "extrait_top1": by_id[ids[0]]["texte_extrait"][:150] if ids else "",
            "categorie_erreur": ""})   # a remplir a la main
pd.DataFrame(errs).to_csv("reports/erreurs_tfidf_dev.csv", index=False)
print(f"{len(errs)} erreurs top-1 -> reports/erreurs_tfidf_dev.csv (analysez-en au moins 10)")

# Apercu pour la phase 7 : scores top-1, repondables vs non repondables (DEV)
dev = data[data["subset"] == "dev"]
for label, grp in dev.groupby("repondabilite"):
    s = [(retriever.search(q, k=1) or [{"score": 0.0}])[0]["score"] for q in grp["question"]]
    print(f"score top-1 moyen, {label} : {sum(s)/len(s):.3f} (n={len(s)})")