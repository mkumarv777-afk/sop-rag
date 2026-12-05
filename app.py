"""Step 15: public demo (Gradio, deployed on Google Cloud Run). Ask a question, get a cited answer or a refusal.

Run locally from the repo root: python app.py
"""
import datetime
import html
import os
import time

import anthropic
import gradio as gr

from src.rag.answer import FAST_MODEL, answer_with_sources
from src.rag.index import build_index
from src.rag.ingest import chunk_document, load_documents
from src.rag.rerank import hybrid

DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "100"))
MAX_CHARS = 500
# ponytail: in-memory, resets when Cloud Run restarts the instance (max 1 instance).
# The hard cost guard is the spending limit on the demo API key in the Anthropic console.
usage = {"day": "", "count": 0}
GITHUB = "https://github.com/mkumarv777-afk/sop-rag"

EXAMPLES = [
    "How often should the P-101 pump bearings be relubricated?",
    "At what shaking level must the coolant pump be stopped?",
    "Is flash of 0.8 mm on the parting line a major defect?",
    "What is the oil change interval for the HP-40 press?",  # not in the SOPs: should be refused
]

CSS = """
.hero h1 {font-size: 2rem; margin-bottom: 0.2rem;}
.hero p {color: #555; margin: 0;}
.steps {display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.8rem 0;}
.step {flex: 1; min-width: 150px; background: #f4f5fb; border-radius: 10px; padding: 0.6rem 0.8rem; font-size: 0.88rem;}
.step b {display: block; color: #4338ca;}
.answer {border-left: 4px solid #4338ca; background: #f7f7fd; border-radius: 8px; padding: 0.9rem 1rem; font-size: 1.05rem;}
.refusal {border-left: 4px solid #d97706; background: #fffbeb; border-radius: 8px; padding: 0.9rem 1rem; font-size: 1.05rem;}
.cite {border: 1px solid #e3e4ee; border-radius: 8px; padding: 0.5rem 0.8rem; margin-top: 0.5rem;}
.cite summary {cursor: pointer; font-weight: 600;}
.cite pre {white-space: pre-wrap; font-size: 0.85rem; color: #333; margin: 0.5rem 0 0;}
.meta {color: #777; font-size: 0.82rem; margin-top: 0.6rem;}
.badge {display: inline-block; border-radius: 999px; padding: 0.1rem 0.6rem; font-size: 0.78rem; font-weight: 600; margin-right: 0.4rem;}
.fast {background: #dcfce7; color: #166534;}
.strong {background: #ede9fe; color: #5b21b6;}
.stat {font-size: 0.9rem; line-height: 1.7;}
"""

HEADER = f"""<div class="hero">
<h1>Plant SOP Assistant</h1>
<p>Cited answers from plant SOPs, or an honest refusal. A RAG demo built by <b>V Manoj Kumar</b> ·
<a href="{GITHUB}" target="_blank">code, evals and design notes</a></p>
<div class="steps">
<div class="step"><b>1. Retrieve</b>Top 10 SOP sections by embedding (bge-small + chromadb)</div>
<div class="step"><b>2. Rank</b>Embedding rank fused with a cross-encoder rank; keep 5</div>
<div class="step"><b>3. Answer</b>Claude Haiku answers from those 5, citing each section; refusals and doubtful answers escalate to Claude Opus</div>
<div class="step"><b>4. Refuse</b>If the SOPs don't cover it, it says so instead of guessing</div>
</div></div>"""

SIDEBAR = """<div class="stat">
<b>SOPs in the corpus</b><br>
Pump P-101 maintenance<br>Conveyor C-200 lubrication<br>Compressor CM-7 troubleshooting<br>
Hydraulic press HP-40 lockout<br>Moulded-housing defect classification<br><br>
<b>Eval results (31 questions)</b><br>
Correct section ranked 1st: 25/25<br>Correct citation or refusal: 31/31<br>
Claims supported by source: 100%<br><br>
<b>Model routing</b><br>
Haiku first, Opus for refusals and doubtful answers<br>
Cost: $0.0014 per question (5x less than Opus alone)<br>
Median answer time: 1.7 s<br><br>
<i>Synthetic SOPs, for demonstration only.</i></div>"""


def build() -> None:
    """The container starts with no index, so build the 20-chunk index at start-up (a few seconds)."""
    build_index([c for name, text in load_documents().items() for c in chunk_document(name, text)])


def over_limit() -> bool:
    today = datetime.date.today().isoformat()
    if usage["day"] != today:
        usage.update(day=today, count=0)
    if usage["count"] >= DAILY_LIMIT:
        return True
    usage["count"] += 1
    return False


def notice(text: str) -> tuple[str, str]:
    return f'<div class="refusal">{html.escape(text)}</div>', ""


def render(question: str) -> tuple[str, str]:
    """Returns (answer + citation cards, under-the-hood ranking) as HTML."""
    question = question.strip()
    if not question:
        return notice("Type a question about the plant SOPs, or pick an example below.")
    if len(question) > MAX_CHARS:
        return notice(f"Please keep questions under {MAX_CHARS} characters.")
    if over_limit():
        return notice("The demo has reached its daily question limit. Please try again tomorrow.")
    start = time.perf_counter()
    try:
        out = answer_with_sources(question)
    except anthropic.APIError:
        return notice("The answer service is unavailable right now. Please try again.")
    seconds = time.perf_counter() - start
    result, chunks = out.answer, out.chunks

    if not result.answerable:
        body = f'<div class="refusal"><b>Not covered by the SOPs.</b> {html.escape(result.answer)}</div>'
    else:
        text = {(c["doc"], c["section"]): c["text"] for c in chunks}
        cards = "".join(
            f'<details class="cite"><summary>📄 {html.escape(c.doc)} · {html.escape(c.section)}</summary>'
            f'<pre>{html.escape(text.get((c.doc, c.section), "(section text not in the retrieved set)"))}</pre></details>'
            for c in result.citations
        )
        body = f'<div class="answer">{html.escape(result.answer)}</div><p><b>Sources</b> (click to read the SOP text)</p>{cards}'
    badge = ('<span class="badge fast">Claude Haiku 5.5</span>' if out.model == FAST_MODEL
             else '<span class="badge strong">Escalated to Claude Opus 5.5</span>')
    body += f'<div class="meta">{badge}Answered in {seconds:.1f} s · ${out.cost:.4f}</div>'

    rows = "".join(
        f"<tr><td>{rank}</td><td>{html.escape(c['doc'])}</td><td>{html.escape(c['section'])}</td></tr>"
        for rank, c in enumerate(chunks, start=1)
    )
    hood = f"<p>The 5 sections Claude was given, in ranked order:</p><table><tr><th>Rank</th><th>SOP</th><th>Section</th></tr>{rows}</table>"
    return body, hood


with gr.Blocks(title="Plant SOP Assistant: RAG demo by V Manoj Kumar") as demo:
    gr.HTML(HEADER)
    with gr.Row():
        with gr.Column(scale=3):
            question = gr.Textbox(label="Your question", placeholder="e.g. How often should the P-101 bearings be greased?", max_length=MAX_CHARS)
            ask = gr.Button("Ask", variant="primary")
            gr.Examples(EXAMPLES, inputs=question, label="Try an example (the last one should be refused)")
            output = gr.HTML()
            with gr.Accordion("Under the hood: retrieved sections", open=False):
                hood = gr.HTML()
        with gr.Column(scale=1):
            gr.HTML(SIDEBAR)
    ask.click(render, inputs=question, outputs=[output, hood])
    question.submit(render, inputs=question, outputs=[output, hood])

if __name__ == "__main__":
    build()
    hybrid("warm-up")  # load both models now, so the first visitor doesn't wait
    # Cloud Run sets PORT and needs 0.0.0.0; locally, stay on localhost:7860.
    port = os.environ.get("PORT")
    demo.launch(
        server_name="0.0.0.0" if port else None,
        server_port=int(port) if port else None,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=CSS,
    )
