"""Recall@5 and MRR@5: is the gold section in the top 5, and how high does it rank?

Run from the repo root: python -m evals.recall
"""
import json
from pathlib import Path

from src.rag.retrieve import retrieve

GOLDEN = Path(__file__).resolve().parent / "golden_set.jsonl"
K = 5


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


def main() -> None:
    rows = load_answerable(GOLDEN)
    hits, rr_sum = 0, 0.0
    for row in rows:
        rank = gold_rank(row, retrieve(row["q"], k=K))
        hits += rank is not None
        rr_sum += 1 / rank if rank else 0.0
        print(f"{row['id']}  {'MISS' if rank is None else f'rank {rank}'}  {row['q']}")
    print(f"\nRecall@{K}: {hits} / {len(rows)}")
    print(f"MRR@{K}: {rr_sum / len(rows):.3f}")


if __name__ == "__main__":
    main()
