"""LLM judge: is every claim in an answer supported by the sections it cites?

For each answerable question: get the answer, fetch the text of the cited sections,
and ask Claude to split the answer into claims and mark each one supported or not.
It also checks whether the answer contains the reference fact.

Faithfulness = supported claims / all claims. Correctness = answers with the reference fact.
JUDGE=claude (default), gemini, or both. Gemini is a different vendor's model, so it can't
favour Claude's own wording; with both, each answer is graded twice and agreement is reported.
Gemini uses GEMINI_API_KEY (a free AI Studio key) if set; otherwise Vertex AI, which needs
`gcloud auth application-default login`, GOOGLE_CLOUD_PROJECT and a paid billing account.
Run from the repo root: python -m evals.faithfulness [golden file]
"""
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from src.rag.answer import Answer, answer, ask_json
from src.rag.retrieve import load_collection

GOLDEN = Path(__file__).resolve().parent / "golden_set.jsonl"
JUDGE = os.environ.get("JUDGE", "claude")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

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


@lru_cache(maxsize=1)
def gemini():
    from google import genai  # only needed for the Gemini judge
    from google.genai import types

    timeout = types.HttpOptions(timeout=120_000)  # ms; a busy free tier can otherwise hang a run
    if os.environ.get("GEMINI_API_KEY"):  # free AI Studio key
        return genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=timeout)
    return genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"], location="global", http_options=timeout)


def ask_gemini(system: str, prompt: str, schema: dict) -> dict:
    from google.genai import errors, types

    config = types.GenerateContentConfig(
        system_instruction=system, response_mime_type="application/json", response_json_schema=schema
    )
    for wait in (10, 30, 60, 120, 0):  # the free tier returns 503 "high demand" at busy times
        try:
            return json.loads(gemini().models.generate_content(model=GEMINI_MODEL, contents=prompt, config=config).text)
        except errors.ServerError:
            if not wait:
                raise
            time.sleep(wait)


def judge(row: dict, result: Answer, judge_name: str = "claude") -> dict:
    prompt = (
        f"{cited_text(result)}\n\nQuestion: {row['q']}\n"
        f"Reference answer: {row['reference']}\nAnswer to check: {result.answer}"
    )
    if judge_name == "gemini":
        return ask_gemini(JUDGE_SYSTEM, prompt, JUDGE_SCHEMA)
    verdict, _ = ask_json(JUDGE_SYSTEM, prompt, JUDGE_SCHEMA)
    return verdict


def sanity_check(judge_name: str) -> None:
    """A judge that passes everything is useless: it must flag a planted false and an invented claim."""
    row = {"q": "How often should the P-101 pump bearings be relubricated?", "reference": "Every 500 operating hours."}
    bad = Answer.model_validate({
        "answerable": True,
        "answer": "Relubricate the P-101 bearings every 1000 operating hours. Always wear a face shield while greasing.",
        "citations": [{"doc": "pump_p101_maintenance.md", "section": "2. Bearing lubrication"}],
    })
    verdict = judge(row, bad, judge_name)
    assert not verdict["contains_reference"], f"{judge_name} judge missed the wrong interval"
    assert sum(not c["supported"] for c in verdict["claims"]) >= 2, f"{judge_name} judge missed a planted claim"
    print(f"{judge_name} judge sanity check passed: planted errors were caught.")


def main() -> None:
    judges = ["claude", "gemini"] if JUDGE == "both" else [JUDGE]
    for name in judges:
        sanity_check(name)
    lines = (Path(sys.argv[1]) if len(sys.argv) > 1 else GOLDEN).read_text().splitlines()
    rows = [r for r in (json.loads(line) for line in lines if line.strip()) if r["answerable"]]
    totals = {name: [0, 0, 0] for name in judges}  # supported claims, all claims, correct answers
    agree = 0
    for row in rows:
        result = answer(row["q"])
        outcomes = set()
        for name in judges:
            verdict = judge(row, result, name)
            claims = verdict["claims"]
            ok = sum(c["supported"] for c in claims)
            totals[name][0] += ok
            totals[name][1] += len(claims)
            totals[name][2] += verdict["contains_reference"]
            outcomes.add((ok == len(claims), verdict["contains_reference"]))
            flag = "correct" if verdict["contains_reference"] else "MISSES REFERENCE"
            print(f"{row['id']}  {name:<6} claims {ok}/{len(claims)} supported  {flag}")
            for c in claims:
                if not c["supported"]:
                    print(f"      UNSUPPORTED: {c['claim']}")
        agree += len(outcomes) == 1
    for name, (supported, total, correct) in totals.items():
        print(f"\n{name}: faithfulness {supported} / {total} claims supported ({supported / total:.0%}), "
              f"correctness {correct} / {len(rows)}")
    if len(judges) > 1:
        print(f"\nJudges agree (all claims supported? contains reference?) on {agree} / {len(rows)} answers")


if __name__ == "__main__":
    main()
