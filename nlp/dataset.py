# nlp/dataset.py
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.database import connect

SPLIT_PATH = Path("data/split_questions.csv")


def load_passages():
    with connect() as con:
        rows = con.execute(
            """SELECT passage_id, chapitre, texte_extrait, page_pdf, section
               FROM passages ORDER BY passage_id""").fetchall()
    return [dict(r) for r in rows]


def load_questions():
    with connect() as con:
        return pd.read_sql_query(
            """SELECT question_id, question, passage_id, repondabilite, type
               FROM questions ORDER BY question_id""", con)


def get_split(seed=42, test_size=0.3):
    """Separation dev/test des QUESTIONS (le corpus de passages reste complet).
    Le fichier est cree une seule fois puis GELE : on ne l'ecrase jamais."""
    questions = load_questions()
    if SPLIT_PATH.exists():
        split = pd.read_csv(SPLIT_PATH, dtype=str)
    else:
        dev_ids, test_ids = train_test_split(
            questions["question_id"], test_size=test_size,
            random_state=seed, stratify=questions["repondabilite"])
        split = pd.concat([
            pd.DataFrame({"question_id": dev_ids, "subset": "dev"}),
            pd.DataFrame({"question_id": test_ids, "subset": "test"})])
        split.to_csv(SPLIT_PATH, index=False)
    return questions.merge(split, on="question_id", how="left")
