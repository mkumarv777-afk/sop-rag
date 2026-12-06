# SOP question answering with citations (RAG)

*Personal capstone project for learning. All SOPs are synthetic; not affiliated with any employer.*

Answers questions about plant SOPs for maintenance technicians and quality inspectors. Every answer cites the SOP section it came from. If the SOPs don't cover a question, the system refuses instead of guessing.

**Live demo:** https://rag-demo-manoj-277754795977.us-central1.run.app (Gradio on Google Cloud Run, limited to 100 questions a day; the first request after an idle period takes about 30 s while it starts).

![Demo: a cited answer to a paraphrased question, then a refusal on a question the SOPs don't cover](docs/demo.gif)

The corpus is 5 synthetic SOPs (pump maintenance, conveyor lubrication, compressor troubleshooting, hydraulic press lockout, defect classification), split into 20 sections.

## How it works
1. **Ingest:** split each SOP into sections, embed them with `BAAI/bge-small-en-v1.5`, and store them in chromadb.
2. **Retrieve:** get the 10 sections closest to the question.
3. **Rank:** combine the embedding rank with a cross-encoder rank (`BAAI/bge-reranker-base`) using reciprocal rank fusion, and keep the top 5.
4. **Answer:** Claude Haiku answers only from those 5 sections and returns JSON with `answerable`, `answer` and `citations` (doc and section). If Haiku refuses, cites nothing, or cites a section it wasn't given, the question escalates to Claude Opus.
5. **Serve:** FastAPI `POST /ask`, plus a Gradio demo (`app.py`) deployed to Google Cloud Run from the `Dockerfile`.

## Results
Two golden sets: 15 original questions, and 16 harder ones (paraphrases and near-miss questions that sound covered but aren't).

| Metric | Original | Hard |
|---|---|---|
| Recall@5 / MRR@5 | 13/13 / 1.000 | 12/12 / 1.000 |
| Correct citation or refusal | 15/15 | 16/16 |
| Faithfulness (LLM judge, claims supported) | 31/31 | 31/31 |
| Answers contain the reference fact | 13/13 | 12/12 |

Model routing, measured on all 31 questions (`python -m evals.routing`):

| Route | Correct citation or refusal | Cost per question | Median time |
|---|---|---|---|
| Opus only | 31/31 | $0.0071 | 2.6 s |
| Haiku only | 31/31 | $0.0002 | 1.7 s |
| Haiku first, Opus on doubt (default) | 31/31, Opus used on the 6 refusals | $0.0014 | 1.7 s |

- The LLM judge must catch planted errors before it scores anything.
- A second judge from another vendor (Google Gemini) graded the same answers and agreed with Claude's judge on 24 of 25. The one disagreement was an ambiguity in the grading rule, not a wrong answer (see DECISIONS.md, D-009).

The harder set exposed two problems that the original set hid:
- The cross-encoder alone pushed one paraphrase down to rank 3. Rank fusion fixed it.
- One true fact went uncited. A prompt change fixed it.

Details are in [docs/BUILD_LOG.md](docs/BUILD_LOG.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

## How it was built
In VS Code, with Claude Code as a coding assistant. I set the design, the evals and the acceptance bar for each step. Every change was verified against both golden sets before it was committed. Design decisions and failures are documented in DECISIONS.md and BUILD_LOG.md.

## Run it
Requires Python 3.12 and an `ANTHROPIC_API_KEY` environment variable.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.rag.index                       # build the vector store (20 chunks)
python -m evals.recall                        # free: retrieval metrics
python -m evals.answer_eval                   # paid: citations and refusals
python -m evals.faithfulness evals/golden_hard.jsonl
python -m evals.routing                       # paid: compare Opus, Haiku and routed
uvicorn api.main:app                          # then POST /ask {"question": "..."}
```

Run the tests with `pytest tests`. The `/ask` tests are skipped if no API key is set.
