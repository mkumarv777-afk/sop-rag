"""Step 16: compare answer routes on both golden sets: Opus only, Haiku only, and Haiku first
with escalation to Opus. Pass = the answer_eval rule (gold citation, or refusal when unanswerable).

Run from the repo root: python -m evals.routing
"""
import json
import statistics
import time
from pathlib import Path

from evals.answer_eval import passed
from src.rag.answer import MODEL, answer_with_sources

SETS = [Path(__file__).resolve().parent / name for name in ("golden_set.jsonl", "golden_hard.jsonl")]
ROUTES = ["opus", "haiku", "routed"]


def main() -> None:
    rows = [json.loads(line) for path in SETS for line in path.read_text().splitlines() if line.strip()]
    for route in ROUTES:
        passes, costs, seconds, escalated, fails = 0, [], [], 0, []
        for row in rows:
            start = time.perf_counter()
            result = answer_with_sources(row["q"], route=route)
            seconds.append(time.perf_counter() - start)
            costs.append(result.cost)
            escalated += route == "routed" and result.model == MODEL
            ok = passed(row, result.answer)
            passes += ok
            if not ok:
                fails.append(row["id"])
        print(f"{route:<7} passed {passes}/{len(rows)}   Opus used {escalated if route == 'routed' else ('all' if route == 'opus' else 0)}"
              f"   cost ${sum(costs):.4f} total (${statistics.mean(costs):.5f}/question)"
              f"   median {statistics.median(seconds):.2f}s   fails: {', '.join(fails) or 'none'}")


if __name__ == "__main__":
    main()
