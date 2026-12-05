# backend/convert_xlsx.py
# Convertit le classeur Excel en CSV exploitable par l'import.
# Le fichier .xlsx d'origine n'est JAMAIS modifie.
import pandas as pd

SRC = "data/Dataset_CAMPUS_ASSIST_complete.xlsx"
DST = "data/Dataset_CAMPUS_ASSIST.csv"
SHEET = "Corpus_et_annotations"

# 1) Noms de colonnes : alignement sur le schema officiel
RENAME = {
    "reponse_referencre": "reponse_reference",  # faute de frappe dans l'Excel
    "status": "statut",
}

# 2) Harmonisation de la casse / de la forme des categories
DIFFICULTE = {"facile": "facile", "moyen": "moyenne", "moyenne": "moyenne",
              "difficile": "difficile"}
REPONDABILITE = {"répondable": "répondable", "repondable": "répondable",
                 "non répondable": "non répondable",
                 "non repondable": "non répondable"}

df = pd.read_excel(SRC, sheet_name=SHEET, dtype=str)
print(f"Feuille {SHEET!r} : {df.shape[0]} lignes, {df.shape[1]} colonnes")

df = df.rename(columns=RENAME)
df = df.apply(lambda col: col.str.strip())

changes = {}
def harmonise(col, fn):
    new = df[col].map(fn)
    changes[col] = int((new != df[col]).sum())
    df[col] = new

harmonise("type", lambda v: v.lower())
harmonise("difficulte", lambda v: DIFFICULTE[v.lower()])
harmonise("repondabilite", lambda v: REPONDABILITE[v.lower()])

print("Valeurs modifiees par colonne :", changes)
for col in ("type", "difficulte", "repondabilite", "statut"):
    print(f"\n{col} :\n{df[col].value_counts().to_string()}")

df.to_csv(DST, index=False, sep=";", encoding="utf-8-sig")
print("\nCSV ecrit :", DST)