# nlp/evaluate_retrieval.py
import statistics
import time


def recall_at_k(ranked_ids, relevant_id, k):
    return int(relevant_id in ranked_ids[:k])


def reciprocal_rank(ranked_ids, relevant_id):
    for rank, pid in enumerate(ranked_ids, start=1):
        if pid == relevant_id:
            return 1.0 / rank
    return 0.0


def evaluate(retriever, examples, ks=(1, 3, 5)):
    """examples : liste de dicts avec 'question' et 'passage_id' (reference)."""
    if not examples:
        raise ValueError("Jeu d'evaluation vide")
    kmax = max(ks)
    recalls = {k: [] for k in ks}
    rrs, latences, ranked_all = [], [], []
    for ex in examples:
        t0 = time.perf_counter()
        results = retriever.search(ex["question"], k=kmax)
        latences.append((time.perf_counter() - t0) * 1000)
        ids = [r["passage_id"] for r in results]
        ranked_all.append(ids)
        for k in ks:
            recalls[k].append(recall_at_k(ids, ex["passage_id"], k))
        rrs.append(reciprocal_rank(ids, ex["passage_id"]))
    n = len(examples)
    out = {f"Recall@{k}": sum(v) / n for k, v in recalls.items()}
    out[f"MRR@{kmax}"] = sum(rrs) / n
    out["latence_mediane_ms"] = statistics.median(latences)
    out["n"] = n
    return out, ranked_all