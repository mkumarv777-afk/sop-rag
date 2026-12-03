"""Recall@5: does retrieval return the gold section for each answerable question?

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


def is_hit(row: dict, results: list[dict]) -> bool:
    """A hit means any of the top-k chunks comes from the gold doc and section."""
    gold = (row["gold_doc"], row["gold_section"])
    return any((r["doc"], r["section"]) == gold for r in results)


def main() -> None:
    rows = load_answerable(GOLDEN)
    hits = 0
    for row in rows:
        hit = is_hit(row, retrieve(row["q"], k=K))
        hits += hit
        print(f"{row['id']}  {'HIT ' if hit else 'MISS'}  {row['q']}")
    print(f"\n{hits} / {len(rows)}")


if __name__ == "__main__":
    main()
