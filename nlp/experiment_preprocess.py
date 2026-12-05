# nlp/experiment_preprocess.py
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backend.database import connect
from nlp.preprocess import tokenize, remove_stopwords

Path("reports").mkdir(exist_ok=True)

with connect() as con:
    passages = pd.read_sql_query("SELECT passage_id, texte_extrait FROM passages", con)
    questions = pd.read_sql_query("SELECT question_id, question FROM questions", con)

texts = passages["texte_extrait"].tolist() + questions["question"].tolist()

VARIANTS = {
    "A_brut": lambda t: re.findall(r"\S+", t),
    "B_normalise": tokenize,
    "C_sans_mots_vides": lambda t: remove_stopwords(tokenize(t)),
}

# 1) Taille du vocabulaire et fréquences par variante
rows = []
for name, fn in VARIANTS.items():
    counter = Counter(tok for t in texts for tok in fn(t))
    rows.append({"variante": name, "vocabulaire": len(counter),
                 "tokens": sum(counter.values()),
                 "hapax": sum(1 for c in counter.values() if c == 1)})
    print(f"\n{name} : 15 termes les plus frequents")
    print(counter.most_common(15))

stats = pd.DataFrame(rows)
print("\n", stats.to_string(index=False))
stats.to_csv("reports/preprocess_stats.csv", index=False)

# 2) Négations : combien de questions en contiennent, et sont-elles conservées ?
NEG = {"ne", "pas", "non", "sans", "ni", "jamais", "aucun", "aucune", "impossible"}
has_neg = questions["question"].map(lambda q: bool(NEG & set(tokenize(q))))
kept_c = questions["question"].map(
    lambda q: bool(NEG & set(remove_stopwords(tokenize(q)))) == bool(NEG & set(tokenize(q))))
print(f"\nQuestions contenant une négation : {has_neg.sum()} / {len(questions)}")
print("Négations préservées par la variante C :", bool(kept_c.all()))
for q in questions["question"][has_neg].head(5):
    print(" -", q, "->", remove_stopwords(tokenize(q)))

# 3) Distribution des longueurs (en tokens)
q_len = questions["question"].map(lambda q: len(tokenize(q)))
p_len = passages["texte_extrait"].map(lambda t: len(tokenize(t)))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
axes[0].hist(q_len, bins=20); axes[0].set_title("Longueur des questions (tokens)")
axes[1].hist(p_len, bins=20); axes[1].set_title("Longueur des passages (tokens)")
plt.tight_layout()
plt.savefig("reports/longueurs.png", dpi=150)
print("\nQuestions : moy", round(q_len.mean(), 1), "max", q_len.max(),
      "| Passages : moy", round(p_len.mean(), 1), "max", p_len.max())