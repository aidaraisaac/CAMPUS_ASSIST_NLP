# tests/test_nlp.py
"""Tests unitaires NLP : prétraitement, métriques, TF-IDF, réponse sourcée et abstention."""
import pytest

from nlp.answerer import answer_extractive
from nlp.evaluate_retrieval import recall_at_k, reciprocal_rank
from nlp.preprocess import normalize, remove_stopwords, tokenize, tokenize_nostop
from nlp.retrieval_tfidf import TfidfRetriever


def test_normalize():
    assert normalize("  RÉSEAU   Lent  ") == "réseau lent"
    assert normalize("l’attention") == "l'attention"


def test_tokenize_francais_et_sigles():
    tokens = tokenize("Qu’est-ce que l’auto-attention et TF-IDF à 3,14 ?")
    assert "auto-attention" in tokens
    assert "tf-idf" in tokens
    assert "3,14" in tokens


def test_negations_conservees():
    tokens = tokenize_nostop("Ce modèle n’est pas possible sans données.")
    assert "ne" in tokens
    assert "pas" in tokens
    assert "sans" in tokens


def test_remove_stopwords_reduit_longueur():
    raw = tokenize("La tokenisation est utile pour le réseau.")
    clean = remove_stopwords(raw)
    assert len(clean) < len(raw)
    assert "tokenisation" in clean


def test_recall_at_k():
    assert recall_at_k(["P2", "P1"], "P1", 2) == 1
    assert recall_at_k(["P2", "P1"], "P1", 1) == 0
    assert recall_at_k([], "P1", 5) == 0


def test_reciprocal_rank():
    assert reciprocal_rank(["P2", "P1"], "P1") == 0.5
    assert reciprocal_rank(["P1", "P2"], "P1") == 1.0
    assert reciprocal_rank(["P2", "P3"], "P1") == 0.0


def test_tfidf_corpus_vide():
    with pytest.raises(ValueError):
        TfidfRetriever().fit([])


def test_tfidf_question_vide_et_hors_vocabulaire():
    passages = [
        {"passage_id": "P1", "texte_extrait": "La tokenisation découpe un texte en tokens.", "chapitre": "2", "section": "2.1", "page_pdf": "5"},
        {"passage_id": "P2", "texte_extrait": "TF-IDF pondère les mots rares dans le corpus.", "chapitre": "3", "section": "3.2", "page_pdf": "10"},
    ]
    r = TfidfRetriever(tokenizer=tokenize_nostop).fit(passages)
    assert r.search("   ", k=3) == []
    assert r.search("zqzqzq inconnutotal", k=3) == []
    hits = r.search("Qu'est-ce que la tokenisation ?", k=2)
    assert hits and hits[0]["passage_id"] == "P1"


def test_answer_extractive_source_et_abstention():
    passages = [
        {
            "passage_id": "P1",
            "texte_extrait": "La tokenisation est l'opération qui découpe un texte en unités élémentaires.",
            "chapitre": "2",
            "section": "2.1",
            "page_pdf": "8",
            # Champ de contrôle simulant une fuite potentielle : ne doit JAMAIS être retourné !
            "reponse_reference": "NE_DOIT_JAMAIS_APPARAITRE",
        }
    ]
    r = TfidfRetriever(tokenizer=tokenize_nostop).fit(passages)

    ok = answer_extractive("Qu'est-ce que la tokenisation ?", r, threshold=0.1, method="tfidf")
    assert ok["status"] == "passage_retrouve"
    assert ok["sources"][0]["passage_id"] == "P1"
    assert "NE_DOIT_JAMAIS_APPARAITRE" not in str(ok)

    abs_res = answer_extractive("Qui gagnera la coupe du monde de football ?", r, threshold=0.15, method="tfidf")
    assert abs_res["status"] == "abstention"
    assert abs_res["sources"] == []

    empty_res = answer_extractive("   ", r, threshold=0.15, method="tfidf")
    assert empty_res["status"] == "abstention"
    assert empty_res["sources"] == []
