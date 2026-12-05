"""Step 15: public demo (Gradio, for Hugging Face Spaces). Ask a question, get a cited answer or a refusal.

Run locally from the repo root: python app.py
"""
import datetime
import os

import anthropic
import gradio as gr

from src.rag.answer import answer
from src.rag.index import build_index
from src.rag.ingest import chunk_document, load_documents
from src.rag.rerank import hybrid

DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "100"))
MAX_CHARS = 500
# ponytail: in-memory, resets when Cloud Run restarts the instance (max 1 instance).
# The hard cost guard is the spending limit on the demo API key in the Anthropic console.
usage = {"day": "", "count": 0}

EXAMPLES = [
    "How often should the P-101 pump bearings be relubricated?",
    "At what shaking level must the coolant pump be stopped?",
    "Is flash of 0.8 mm on the parting line a major defect?",
    "What is the oil change interval for the HP-40 press?",  # not in the SOPs: should be refused
]


def build() -> None:
    """The Space starts empty, so build the 20-chunk index at start-up (a few seconds)."""
    build_index([c for name, text in load_documents().items() for c in chunk_document(name, text)])


def over_limit() -> bool:
    today = datetime.date.today().isoformat()
    if usage["day"] != today:
        usage.update(day=today, count=0)
    if usage["count"] >= DAILY_LIMIT:
        return True
    usage["count"] += 1
    return False


def ask(question: str) -> str:
    question = question.strip()
    if not question:
        return "Type a question about the plant SOPs."
    if len(question) > MAX_CHARS:
        return f"Please keep questions under {MAX_CHARS} characters."
    if over_limit():
        return "The demo has reached its daily question limit. Please try again tomorrow."
    try:
        result = answer(question)
    except anthropic.APIError:
        return "The answer service is unavailable right now. Please try again."
    if not result.answerable:
        return f"**Not covered by the SOPs.** {result.answer}"
    sources = "\n".join(f"- {c.doc} / {c.section}" for c in result.citations)
    return f"{result.answer}\n\n**Sources**\n{sources}"


DESCRIPTION = """Ask about 5 synthetic plant SOPs: pump P-101 maintenance, conveyor C-200 lubrication,
compressor CM-7 troubleshooting, hydraulic press HP-40 lockout, and moulded-housing defect classification.
Every answer cites its SOP section. Questions the SOPs don't cover are refused.
[Code, evals and design notes on GitHub](https://github.com/mkumarv777-afk/sop-rag)"""

demo = gr.Interface(
    fn=ask,
    inputs=gr.Textbox(label="Question", max_length=MAX_CHARS),
    outputs=gr.Markdown(label="Answer"),
    examples=EXAMPLES,
    cache_examples=False,
    title="Plant SOP assistant: cited answers or refusal",
    description=DESCRIPTION,
    flagging_mode="never",
)

if __name__ == "__main__":
    build()
    hybrid("warm-up")  # load both models now, so the first visitor doesn't wait
    # Cloud Run sets PORT and needs 0.0.0.0; locally, stay on localhost:7860.
    port = os.environ.get("PORT")
    demo.launch(server_name="0.0.0.0" if port else None, server_port=int(port) if port else None)
