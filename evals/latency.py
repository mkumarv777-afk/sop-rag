"""Latency per stage and Claude cost per question, over all 15 golden questions.

Stages: retrieve (embed + chromadb, top 10), re-rank (cross-encoder on those 10),
Claude (answer call). Models are loaded first, so timings are for warm, normal use.
Cost uses claude-opus-5-5 list prices; output tokens include thinking, which is billed.

Run from the repo root: python -m evals.latency
"""
import json
import statistics
import time
from pathlib import Path

from src.rag.answer import SCHEMA, SYSTEM, ask_json, build_prompt
from src.rag.rerank import rescore
from src.rag.retrieve import retrieve

GOLDEN = Path(__file__).resolve().parent / "golden_set.jsonl"
PRICE_IN, PRICE_OUT = 4.00 / 1e6, 20.00 / 1e6  # $ per token, claude-opus-5-5


def timed(fn, *args, **kwargs) -> tuple:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start


def summary(name: str, seconds: list[float]) -> str:
    return f"{name:<9} median {statistics.median(seconds):6.2f}s   max {max(seconds):6.2f}s"


def main() -> None:
    # Warm-up: one untimed retrieve + re-rank, so model loading and chromadb's first
    # index load aren't counted as a question's latency.
    rescore("warm-up", retrieve("warm-up", k=10), 5)
    rows = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    times: dict[str, list[float]] = {"retrieve": [], "rerank": [], "claude": [], "total": []}
    costs = []
    for row in rows:
        hits, t_retrieve = timed(retrieve, row["q"], k=10)
        chunks, t_rerank = timed(rescore, row["q"], hits, 5)
        (_, usage), t_claude = timed(ask_json, SYSTEM, build_prompt(row["q"], chunks), SCHEMA)
        cost = usage.input_tokens * PRICE_IN + usage.output_tokens * PRICE_OUT
        costs.append(cost)
        for stage, t in [("retrieve", t_retrieve), ("rerank", t_rerank),
                         ("claude", t_claude), ("total", t_retrieve + t_rerank + t_claude)]:
            times[stage].append(t)
        print(f"{row['id']}  claude {t_claude:5.2f}s  in {usage.input_tokens:5d}  out {usage.output_tokens:5d}  ${cost:.4f}")
    print()
    for stage, seconds in times.items():
        print(summary(stage, seconds))
    print(f"\nCost per question: median ${statistics.median(costs):.4f}, max ${max(costs):.4f}")
    print(f"Cost for all {len(rows)} questions: ${sum(costs):.3f}")


if __name__ == "__main__":
    main()
