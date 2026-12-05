"""Recall@5, MRR@5 and margin for retrieval alone vs retrieval + re-ranker.

Run from the repo root: python -m evals.recall
"""
import json
import sys
from collections.abc import Callable
from pathlib import Path

from src.rag.rerank import hybrid, rerank
from src.rag.retrieve import retrieve

GOLDEN = Path(__file__).resolve().parent / "golden_set.jsonl"
K = 5
SYSTEMS: dict[str, Callable[..., list[dict]]] = {"retrieve": retrieve, "rerank": rerank, "hybrid": hybrid}


def load_answerable(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row["answerable"]]


def gold_rank(row: dict, results: list[dict]) -> int | None:
    """1-based rank of the first chunk from the gold doc and section, or None on a miss."""
    gold = (row["gold_doc"], row["gold_section"])
    for rank, r in enumerate(results, start=1):
        if (r["doc"], r["section"]) == gold:
            return rank
    return None


def margin(results: list[dict]) -> float:
    """How far rank 1 is ahead of rank 2, as higher-is-better score.

    Retrieval has a distance (lower is better), so it is negated. The two systems use
    different scales, so compare margins within one system, not across systems.
    """
    s1, s2 = (r.get("score", -r["distance"]) for r in results[:2])
    return s1 - s2


def evaluate(name: str, search: Callable[..., list[dict]], rows: list[dict]) -> None:
    print(f"\n== {name} ==")
    hits, rr_sum = 0, 0.0
    for row in rows:
        results = search(row["q"], k=K)
        rank = gold_rank(row, results)
        hits += rank is not None
        rr_sum += 1 / rank if rank else 0.0
        label = "MISS  " if rank is None else f"rank {rank}"
        print(f"{row['id']}  {label}  margin {margin(results):6.3f}  {row['q']}")
    print(f"Recall@{K}: {hits} / {len(rows)}   MRR@{K}: {rr_sum / len(rows):.3f}")


def main() -> None:
    rows = load_answerable(Path(sys.argv[1]) if len(sys.argv) > 1 else GOLDEN)
    for name, search in SYSTEMS.items():
        evaluate(name, search, rows)


if __name__ == "__main__":
    main()
