"""Step 7: re-rank retrieved chunks with a cross-encoder.

Concept: the embedding model scores the question and each chunk separately, then
compares two vectors. The cross-encoder reads question and chunk together, so it is
slower but judges relevance more precisely. We use it only on a short candidate list.
"""
from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.rag.retrieve import retrieve

MODEL_NAME = "BAAI/bge-reranker-base"


@lru_cache(maxsize=1)
def load_reranker() -> CrossEncoder:
    return CrossEncoder(MODEL_NAME)


def rerank(question: str, k: int = 5, candidates: int = 10) -> list[dict]:
    """Retrieve `candidates` chunks, score each (question, chunk) pair, keep the best k."""
    return rescore(question, retrieve(question, k=candidates), k)


def rescore(question: str, hits: list[dict], k: int) -> list[dict]:
    """Score already-retrieved chunks with the cross-encoder; each gets a "score" (higher = more relevant)."""
    scores = load_reranker().predict([(question, hit["text"]) for hit in hits])
    for hit, score in zip(hits, scores):
        hit["score"] = float(score)
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


def hybrid(question: str, k: int = 5, candidates: int = 10, c: int = 60) -> list[dict]:
    """Reciprocal rank fusion of the embedding rank and the cross-encoder rank.

    Each model votes 1 / (c + rank); a chunk both models rank well wins. Ranks, not raw
    scores, are fused because the two models' scores are on different scales.
    """
    hits = retrieve(question, k=candidates)  # already in embedding order
    by_ce = rescore(question, list(hits), len(hits))
    ce_rank = {id(hit): r for r, hit in enumerate(by_ce, start=1)}
    for r, hit in enumerate(hits, start=1):
        hit["score"] = 1 / (c + r) + 1 / (c + ce_rank[id(hit)])
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:k]


if __name__ == "__main__":
    # Check: the top hit should still be pump_p101_maintenance.md / "2. Bearing lubrication"
    for hit in rerank("How often should the P-101 pump bearings be relubricated?"):
        print(f"{hit['score']:.3f}", hit["doc"], hit["section"])
