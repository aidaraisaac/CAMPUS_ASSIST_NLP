# nlp/retrieval_tfidf.py
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp.preprocess import tokenize


class TfidfRetriever:
    def __init__(self, tokenizer=tokenize, ngram_range=(1, 2), sublinear_tf=False):
        self.tokenizer = tokenizer
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf

    def fit(self, passages):
        self.passages = list(passages)
        texts = [p["texte_extrait"] for p in self.passages]
        if not texts:
            raise ValueError("Corpus vide")
        if self.tokenizer is None:   # variante A : analyseur par defaut de scikit-learn
            self.vectorizer = TfidfVectorizer(
                lowercase=True, ngram_range=self.ngram_range,
                sublinear_tf=self.sublinear_tf)
        else:
            self.vectorizer = TfidfVectorizer(
                tokenizer=self.tokenizer, lowercase=False, token_pattern=None,
                ngram_range=self.ngram_range, sublinear_tf=self.sublinear_tf)
        self.matrix = self.vectorizer.fit_transform(texts)
        return self

    def search(self, question, k=5):
        if not question.strip():
            return []
        q = self.vectorizer.transform([question])
        scores = cosine_similarity(q, self.matrix)[0]
        if scores.max() == 0:        # aucun terme commun : pas de correspondance
            return []
        idx = scores.argsort()[::-1][:k]
        return [{**self.passages[i], "score": float(scores[i])} for i in idx]