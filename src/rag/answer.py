"""Step 8: answer a question from the re-ranked chunks, with citations or a refusal.

Concept: Claude may only use the retrieved chunks. Every answer must cite the doc and
section it came from, and if the chunks don't hold the answer, it must refuse rather
than guess. Structured output makes the answer, citations and refusal machine-checkable.
"""
import json
from functools import lru_cache

import anthropic
from pydantic import BaseModel

from src.rag.rerank import hybrid

MODEL = "claude-opus-5-5"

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


def ask_json(system: str, prompt: str, schema: dict) -> tuple[dict, anthropic.types.beta.BetaUsage]:
    """One Claude call whose reply must match `schema`. Shared by the answer step and the judge.

    Also returns the token usage, so the latency eval can compute cost.
    """
    response = client().beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {response.stop_details}")
    return json.loads(next(b.text for b in response.content if b.type == "text")), response.usage


def build_prompt(question: str, chunks: list[dict]) -> str:
    return f"{format_sources(chunks)}\n\nQuestion: {question}"


def answer_with_sources(question: str, k: int = 5) -> tuple[Answer, list[dict]]:
    """The answer plus the ranked chunks Claude saw, so a UI can show the cited text."""
    chunks = hybrid(question, k=k)
    data, _ = ask_json(SYSTEM, build_prompt(question, chunks), SCHEMA)
    return Answer.model_validate(data), chunks


def answer(question: str, k: int = 5) -> Answer:
    return answer_with_sources(question, k)[0]


if __name__ == "__main__":
    # Check: should cite pump_p101_maintenance.md / "2. Bearing lubrication"
    print(answer("How often should the P-101 pump bearings be relubricated?").model_dump_json(indent=2))
