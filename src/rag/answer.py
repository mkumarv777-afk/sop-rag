"""Step 8: answer a question from the re-ranked chunks, with citations or a refusal.

Concept: Claude may only use the retrieved chunks. Every answer must cite the doc and
section it came from, and if the chunks don't hold the answer, it must refuse rather
than guess. Structured output makes the answer, citations and refusal machine-checkable.
"""
import json
import os
from dataclasses import dataclass
from functools import lru_cache

import anthropic
from pydantic import BaseModel

from src.rag.rerank import hybrid

MODEL = "claude-opus-5-5"
FAST_MODEL = "claude-haiku-5-5"
PRICES = {MODEL: (4.00, 20.00), FAST_MODEL: (0.10, 0.50)}  # $ per 1M input / output tokens
# opus: Opus only. haiku: Haiku only. routed: Haiku first, Opus when needs_escalation() says so.
ROUTE = os.environ.get("RAG_ROUTE", "routed")

SYSTEM = """You answer questions about plant SOPs using only the sources given.
- If the sources contain the answer, set answerable to true, answer in one or two sentences, and cite the doc and section of every source the answer relies on.
- Cite every section your answer relies on, so each claim traces to a cited source. That includes a Scope or Purpose section when you use it to identify the machine (for example, which pump is on the coolant line).
- Never cite a Scope or Purpose section as the source of a fact it does not state; cite the section that states it.
- If the sources do not contain the answer, set answerable to false, say the SOPs do not cover it, and leave citations empty. Never answer from general knowledge."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"doc": {"type": "string"}, "section": {"type": "string"}},
                "required": ["doc", "section"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answerable", "answer", "citations"],
    "additionalProperties": False,
}


class Citation(BaseModel):
    doc: str
    section: str


class Answer(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation]


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    """Reads ANTHROPIC_API_KEY from the environment."""
    return anthropic.Anthropic()


def format_sources(chunks: list[dict]) -> str:
    return "\n\n".join(
        f'<source doc="{c["doc"]}" section="{c["section"]}">\n{c["text"]}\n</source>' for c in chunks
    )


def ask_json(system: str, prompt: str, schema: dict, model: str = MODEL) -> tuple[dict, anthropic.types.beta.BetaUsage]:
    """One Claude call whose reply must match `schema`. Shared by the answer step and the judge.

    Also returns the token usage, so the evals can compute cost.
    """
    # Server-side refusal fallbacks exist for Opus, not for Haiku.
    fallback = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if model == MODEL else {}
    response = client().beta.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
        **fallback,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {response.stop_details}")
    return json.loads(next(b.text for b in response.content if b.type == "text")), response.usage


def build_prompt(question: str, chunks: list[dict]) -> str:
    return f"{format_sources(chunks)}\n\nQuestion: {question}"


@dataclass
class Result:
    answer: Answer
    chunks: list[dict]  # the ranked chunks Claude saw, so a UI can show the cited text
    model: str  # the model whose answer was kept
    cost: float  # $ for every Claude call this question made


def ask_model(model: str, prompt: str) -> tuple[Answer, float]:
    data, usage = ask_json(SYSTEM, prompt, SCHEMA, model)
    price_in, price_out = PRICES[model]
    return Answer.model_validate(data), (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1e6


def needs_escalation(result: Answer, chunks: list[dict]) -> bool:
    """Send Haiku's answer to Opus if it refuses (a wrong refusal hides a real answer),
    gives no citation, or cites a section it was never given."""
    given = {(c["doc"], c["section"]) for c in chunks}
    cited = {(c.doc, c.section) for c in result.citations}
    return not result.answerable or not cited or not cited <= given


def answer_with_sources(question: str, k: int = 5, route: str = ROUTE) -> Result:
    chunks = hybrid(question, k=k)
    prompt = build_prompt(question, chunks)
    if route == "opus":
        result, cost = ask_model(MODEL, prompt)
        return Result(result, chunks, MODEL, cost)
    result, cost = ask_model(FAST_MODEL, prompt)
    if route == "routed" and needs_escalation(result, chunks):
        result, extra = ask_model(MODEL, prompt)
        return Result(result, chunks, MODEL, cost + extra)
    return Result(result, chunks, FAST_MODEL, cost)


def answer(question: str, k: int = 5) -> Answer:
    return answer_with_sources(question, k).answer


if __name__ == "__main__":
    # Check: should cite pump_p101_maintenance.md / "2. Bearing lubrication"
    print(answer("How often should the P-101 pump bearings be relubricated?").model_dump_json(indent=2))
