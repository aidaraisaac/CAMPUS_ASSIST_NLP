# backend/import_data.py
from pathlib import Path
import pandas as pd
from backend.database import connect, initialize

PATH = "data/Dataset_CAMPUS_ASSIST.csv"
REQUIRED = ["question_id", "question", "passage_id", "texte_extrait"]


def read_source():
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        for sep in (";", ",", "\t"):
            try:
                df = pd.read_csv(PATH, dtype=str, encoding=enc, sep=sep)
                if set(REQUIRED).issubset(df.columns):
                    print(f"Lecture valide : encodage={enc}, separateur={sep!r}, "
                          f"dimensions={df.shape}")
                    return df.fillna("")
            except (UnicodeDecodeError, pd.errors.ParserError):
                pass
    raise ValueError("Colonnes requises introuvables : verifier le CSV")


def run():
    initialize()
    df = read_source()

    rejects, valid = [], []
    seen_questions = set()
    passages = {}  # passage_id -> (texte, chapitre, page_pdf, section)

    for idx, row in df.iterrows():
        qid = row["question_id"].strip()
        pid = row["passage_id"].strip()
        question = row["question"].strip()
        extrait = row["texte_extrait"].strip()
        meta = (extrait,
                row.get("chapitre", "").strip(),
                row.get("page_pdf", "").strip(),
                row.get("section", "").strip())

        reason = None
        if not all((qid, pid, question, extrait)):
            reason = "champ obligatoire manquant"
        elif qid in seen_questions:
            reason = "question_id duplique dans le CSV"
        elif pid in passages and passages[pid][0] != extrait:
            reason = "passage_id associe a plusieurs textes"
        elif pid in passages and passages[pid] != meta:
            reason = "passage_id avec metadonnees differentes (chapitre/page/section)"

        if reason:
            rejects.append({"ligne_csv": idx + 2, "question_id": qid,
                            "passage_id": pid, "motif": reason})
            continue

        seen_questions.add(qid)
        passages[pid] = meta
        valid.append(row)

    # Un seul bloc : tout est enregistre, ou rien (rollback en cas d'erreur)
    with connect() as con:
        for pid, (texte, chap, page, section) in passages.items():
            con.execute(
                """INSERT INTO passages
                   (passage_id, chapitre, texte_extrait, page_pdf, section)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(passage_id) DO UPDATE SET
                     chapitre=excluded.chapitre,
                     texte_extrait=excluded.texte_extrait,
                     page_pdf=excluded.page_pdf,
                     section=excluded.section""",
                (pid, chap, texte, page, section))

        for row in valid:
            con.execute(
                """INSERT INTO questions
                   (question_id, question, reponse_reference, passage_id,
                    type, difficulte, repondabilite, statut)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(question_id) DO UPDATE SET
                     question=excluded.question,
                     reponse_reference=excluded.reponse_reference,
                     passage_id=excluded.passage_id,
                     type=excluded.type,
                     difficulte=excluded.difficulte,
                     repondabilite=excluded.repondabilite,
                     statut=excluded.statut""",
                tuple(str(row.get(k, "")).strip() for k in
                      ["question_id", "question", "reponse_reference",
                       "passage_id", "type", "difficulte",
                       "repondabilite", "statut"]))

    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(rejects, columns=["ligne_csv", "question_id", "passage_id", "motif"]
                 ).to_csv("reports/lignes_rejetees.csv", index=False)
    print(f"Lignes CSV={len(df)} ; valides={len(valid)} ; rejetees={len(rejects)} ; "
          f"passages distincts={len(passages)}")


if __name__ == "__main__":
    run()