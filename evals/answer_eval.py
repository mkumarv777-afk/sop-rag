"""Step 8 eval: cited answers for answerable questions, refusals for the rest.

Checks per question:
- answerable: Claude answers and cites the gold doc and section.
- unanswerable: Claude refuses (answerable = false).
Answer text is printed next to the reference for a human check; an LLM judge comes later.

Run from the repo root: python -m evals.answer_eval
"""
import json
import sys
from pathlib import Path

from src.rag.answer import Answer, answer

GOLDEN = Path(__file__).resolve().parent / "golden_set.jsonl"


def passed(row: dict, result: Answer) -> bool:
    if not row["answerable"]:
        return not result.answerable
    cited = {(c.doc, c.section) for c in result.citations}
    return result.answerable and (row["gold_doc"], row["gold_section"]) in cited


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else GOLDEN
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    passes = 0
    for row in rows:
        result = answer(row["q"])
        ok = passed(row, result)
        passes += ok
        cites = "; ".join(f"{c.doc} / {c.section}" for c in result.citations) or "none"
        print(f"{row['id']}  {'PASS' if ok else 'FAIL'}  {row['q']}")
        print(f"      answer: {result.answer}")
        print(f"      ref:    {row['reference']}")
        print(f"      cites:  {cites}")
    print(f"\nPassed: {passes} / {len(rows)}")


if __name__ == "__main__":
    main()
