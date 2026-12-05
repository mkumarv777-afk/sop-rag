"""LLM judge: is every claim in an answer supported by the sections it cites?

For each answerable question: get the answer, fetch the text of the cited sections,
and ask Claude to split the answer into claims and mark each one supported or not.
It also checks whether the answer contains the reference fact.

Faithfulness = supported claims / all claims. Correctness = answers with the reference fact.
Run from the repo root: python -m evals.faithfulness
"""
import json
import sys
from pathlib import Path

from src.rag.answer import Answer, answer, ask_json
from src.rag.retrieve import load_collection

GOLDEN = Path(__file__).resolve().parent / "golden_set.jsonl"

JUDGE_SYSTEM = """You check an answer against its sources. Be strict.
- Split the answer into its individual factual claims.
- A claim is supported only if the sources state it; paraphrase is fine, but nothing may be added or inferred.
- Separately, say whether the answer contains the key fact in the reference answer."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
                "additionalProperties": False,
            },
        },
        "contains_reference": {"type": "boolean"},
    },
    "required": ["claims", "contains_reference"],
    "additionalProperties": False,
}


def cited_text(result: Answer) -> str:
    """Text of the cited sections, looked up by chunk id (doc::section)."""
    ids = [f"{c.doc}::{c.section}" for c in result.citations]
    found = load_collection().get(ids=ids)
    return "\n\n".join(f"<source id=\"{i}\">\n{t}\n</source>" for i, t in zip(found["ids"], found["documents"]))


def judge(row: dict, result: Answer) -> dict:
    prompt = (
        f"{cited_text(result)}\n\nQuestion: {row['q']}\n"
        f"Reference answer: {row['reference']}\nAnswer to check: {result.answer}"
    )
    verdict, _ = ask_json(JUDGE_SYSTEM, prompt, JUDGE_SCHEMA)
    return verdict


def sanity_check() -> None:
    """A judge that passes everything is useless: it must flag a planted false and an invented claim."""
    row = {"q": "How often should the P-101 pump bearings be relubricated?", "reference": "Every 500 operating hours."}
    bad = Answer.model_validate({
        "answerable": True,
        "answer": "Relubricate the P-101 bearings every 1000 operating hours. Always wear a face shield while greasing.",
        "citations": [{"doc": "pump_p101_maintenance.md", "section": "2. Bearing lubrication"}],
    })
    verdict = judge(row, bad)
    assert not verdict["contains_reference"], "judge missed the wrong interval"
    assert sum(not c["supported"] for c in verdict["claims"]) >= 2, "judge missed a planted claim"
    print("Judge sanity check passed: planted errors were caught.\n")


def main() -> None:
    sanity_check()
    lines = (Path(sys.argv[1]) if len(sys.argv) > 1 else GOLDEN).read_text().splitlines()
    rows = [r for r in (json.loads(line) for line in lines if line.strip()) if r["answerable"]]
    supported = total = correct = 0
    for row in rows:
        verdict = judge(row, answer(row["q"]))
        claims = verdict["claims"]
        ok = sum(c["supported"] for c in claims)
        supported, total = supported + ok, total + len(claims)
        correct += verdict["contains_reference"]
        flag = "correct" if verdict["contains_reference"] else "MISSES REFERENCE"
        print(f"{row['id']}  claims {ok}/{len(claims)} supported  {flag}")
        for c in claims:
            if not c["supported"]:
                print(f"      UNSUPPORTED: {c['claim']}")
    print(f"\nFaithfulness: {supported} / {total} claims supported ({supported / total:.0%})")
    print(f"Correctness: {correct} / {len(rows)} answers contain the reference fact")


if __name__ == "__main__":
    main()
