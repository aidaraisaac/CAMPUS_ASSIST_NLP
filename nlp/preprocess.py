# nlp/preprocess.py
import re
import unicodedata

# Les apostrophes typographiques du corpus (’) sont ramenées à l'apostrophe simple
APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "´": "'"})

# Nombres décimaux (3,14), sinon mots, avec traits d'union internes (TF-IDF, auto-attention)
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|\w+(?:-\w+)*", re.UNICODE)

# Élisions françaises : l'attention -> l attention ; n'est -> n est
ELISION_RE = re.compile(r"\b(c|d|j|l|m|n|s|t|qu|jusqu|lorsqu|puisqu)'", re.IGNORECASE)

# Mots vides volontairement courts. Les négations (ne, n, pas, non, sans, ni, jamais...)
# sont CONSERVÉES : les supprimer change le sens d'une question.
STOPWORDS = {
    "le", "la", "les", "l", "un", "une", "des", "du", "de", "d", "au", "aux",
    "et", "ou", "à", "a", "en", "dans", "sur", "par", "pour", "avec",
    "ce", "cet", "cette", "ces", "c", "qui", "que", "qu", "quoi", "quel",
    "quelle", "quels", "quelles", "est", "sont", "être", "il", "elle", "ils",
    "elles", "on", "se", "s", "son", "sa", "ses", "leur", "leurs", "y",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(APOSTROPHES)
    text = text.lower().strip()
    return re.sub(r"\s+", " ", text)


def tokenize(text: str) -> list[str]:
    text = normalize(text)
    text = re.sub(r"\bn'", "ne ", text)   # n'est -> ne est (≠ variable n)
    return TOKEN_RE.findall(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS]


if __name__ == "__main__":
    for s in ["Qu’est-ce que l’auto-attention ?", "Ce n’est pas possible",
              "TF-IDF et BERT", "La valeur de pi est 3,14"]:
        print(s, "->", tokenize(s))

def tokenize_nostop(text: str) -> list[str]:
    """Variante C : tokenisation + suppression des mots vides."""
    return remove_stopwords(tokenize(text))