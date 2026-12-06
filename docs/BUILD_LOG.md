# Build Log

Format for each entry: Date, What was built, What broke, How it was fixed, Commit.

## 2026-12-01: Setup
- Built: Homebrew, Python 3.12, GitHub CLI (logged in), Claude Code 2.1.291, Git. VS Code installed. Project folder with CLAUDE.md, requirements.txt, and the docs folder. Corpus of 5 synthetic SOPs and a 15-question golden set.
- Broke: Python 3.9 on macOS was too old. VS Code's `code` command was not on PATH. Homebrew downloads were slow.
- Fixed: Installed Python 3.12 with Homebrew. Skipped the `code` command and opened the folder from VS Code's File menu. Installed VS Code from the browser route.
- Commit: not yet made.
## 2026-12-01 Step 3: ingest
- Wrote load_documents: reads every .md file in data/raw, keyed by bare filename.
- Wrote chunk_document: one chunk per "## " section, text = title + heading + body, id = doc::section.
- Check passes: 20 chunks, unique ids, section "2. Bearing lubrication" found.
- Problems hit: indentation errors, terminal in the wrong folder, unsaved edits. Fixed by saving and running from rag-system.
- Committed and pushed to github.com/mkumarv777-afk/rag-system.

## 2026-12-01 Step 4: index
- Wrote build_index: embeds all chunk texts with bge-small-en-v1.5 and stores them in a persistent chromadb collection.
- Each chunk is stored with its id as the key, plus doc and section as metadata.
- Deletes the old collection before each run, so reruns don't duplicate chunks.
- Check passes: "Indexed 20 chunks (expected 20)."
- Problems hit: the loop passed one argument to chunk_document (load_documents returns a dict), and IDs were index numbers instead of chunk ids. Fixed both.
- Commit: 65ebd29 "Add step 4: embed chunks and store in chromadb"
## 2026-12-01 Step 5: retrieve
- Built: retrieve.py with load_collection (opens the sop_chunks collection), embed_question (encodes one question to a list of floats), load_model (cached, so the model loads once), and retrieve (embeds the question, queries chromadb for the k nearest chunks, returns dicts with id, doc, section, text, distance).
- Broke: retrieve() still had "..." in its body, so it returned None and the loop failed with a TypeError. I pasted a shell command into the file by mistake. I also ran a Python line directly in zsh, which gave a parse error, and a relative .venv path failed from inside src/rag.
- Fixed: wrote the function bodies, removed the pasted line and a stray pydoc import, and ran the script from the project root.
- Check passes: top hit is pump_p101_maintenance.md / "2. Bearing lubrication" at distance 0.343.
- Commit: 5b3a6bc "Step 5: retrieve top-k chunks from chromadb"
## 2026-12-02 Step 6: recall eval
- Built: a script that checks whether the correct section is in the top 5 chunks. It loads the golden set (a JSONL file) and counts a hit when a chunk has the same doc and section as the gold answer.
- Skipped q14 and q15 because they are unanswerable, so there is no gold section to find. They get tested later, at the refusal step.
- Broke: running `python evals/recall.py` could not import src. Fixed by running `python -m evals.recall` from the repo root.
- Check passes: 13 / 13. This tells me the correct section is in the top 5, but not at which rank. With only 20 chunks, the top 5 is a quarter of the corpus, so 13/13 is easy to get.
- Commit: "Step 6: Recall@5 eval over golden set"
## 2026-12-03 Step 6b: MRR
- Built: recall.py now reports the rank of the correct section for each question, plus MRR@5 (average of 1/rank, a miss counts as 0).
- Broke: nothing.
- Check passes: Recall@5 13 / 13, MRR@5 1.000. Every correct section is at rank 1, so this golden set cannot show a re-ranker gain.
- Commit: "Step 6b: add MRR@5 to recall eval"
## 2026-12-03 Step 7: re-rank
- Built: src/rag/rerank.py. It retrieves the top 10 chunks, scores each (question, chunk) pair with the bge-reranker-base cross-encoder, and keeps the best 5. recall.py now runs both systems and prints a margin (how far rank 1 is ahead of rank 2).
- Broke: the 1.1 GB re-ranker download stalled twice. First a dropped connection, then huggingface_hub's Xet transfer wrote 0 bytes on my network. My first retry also downloaded every file in the repo instead of only the weights I needed.
- Fixed: downloaded only config, tokenizer and model.safetensors, with HF_HUB_DISABLE_XET=1 so it used plain HTTP. About 45 minutes at ~25 MB/min.
- Check passes: both systems Recall@5 13/13, MRR@5 1.000. Closest call in both is q08: HP-40's "1. Scope" section matches the question's words but has no answer (re-ranker scores 0.991 vs 0.950).
- Commit: "Step 7: cross-encoder re-ranker, compared in eval"
## 2026-12-03 Step 8: cited answer with refusal
- Built: src/rag/answer.py. It re-ranks to the top 5 chunks, sends them to Claude (claude-opus-5-5) with the question, and gets back JSON: answerable, answer, citations (doc and section). If the chunks don't hold the answer, Claude sets answerable to false. evals/answer_eval.py runs all 15 golden questions and checks citations and refusals.
- Broke: the API key. First the example text from the instructions was saved as the key (401 invalid x-api-key). Then the real key was pasted after the closing quote in ~/.zshrc, so zsh said "not valid in this context". A terminal screenshot also showed the full key.
- Fixed: one line in ~/.zshrc with the key inside the quotes, then source ~/.zshrc. Checked the key with a free models.list call instead of guessing from its prefix. Revoke any key that appears in a screenshot.
- Check passes: 15 / 15. q01-q13 cite the gold section, q08 cites section 2 (not the Scope trap), q14 and q15 are refused. Answers match the references by eye but add extra facts from the same section; faithfulness is checked later with an LLM judge.
- Commit: "Step 8: cited answers with refusal, answer eval"
## 2026-12-03 Step 9: LLM judge (faithfulness)
- Built: evals/faithfulness.py. For each answerable question it gets the answer, fetches the cited sections by chunk id (doc::section), and asks Claude to split the answer into claims and mark each one supported or not. It also checks the answer contains the reference fact. The Claude call in answer.py became a shared ask_json() helper so the judge reuses it.
- Broke: nothing, but a perfect score raised a question: is the judge checking, or passing everything?
- Fixed: added a sanity check that runs first. It feeds the judge a planted bad answer ("1000 hours" plus an invented face-shield rule) and fails if the judge doesn't catch both.
- Check passes: faithfulness 31 / 31 claims supported (100%), correctness 13 / 13, sanity check caught both planted errors.
- Commit: "Step 9: LLM judge for faithfulness with planted-error check"
## 2026-12-03 Step 10: latency and cost
- Built: evals/latency.py. It times retrieve, re-rank and the Claude call for all 15 questions, and computes cost from the API's token counts at claude-opus-5-5 prices. ask_json() now also returns token usage, and rerank() was split into retrieve + rescore so each stage can be timed on its own.
- Broke: two measurement bugs. Re-rank showed -0.01s, because I subtracted two separately timed runs. Retrieve showed a 6.81s max, because the warm-up loaded the models but never ran a search, so the first question paid chromadb's start-up cost.
- Fixed: timed retrieve and rescore directly instead of subtracting, and made the warm-up run one full retrieve + re-rank before timing.
- Check passes: median 2.71s per question (retrieve 0.20s, re-rank 0.22s, Claude 2.27s), max 3.77s. Cost about $0.0067 per question, $0.10 for all 15. Recall eval still 13/13 after the split.
- Commit: "Step 10: latency and cost per stage"
## 2026-12-03 Step 11: API
- Built: api/main.py with FastAPI. POST /ask takes {"question": "..."} and returns answerable, answer and citations; GET /health returns ok. A warm-up retrieve + re-rank runs at start-up. Questions must be 1-500 characters. If Claude fails, the API returns 502 with a short message. tests/test_api.py has 4 tests.
- Broke: nothing.
- Check passes: 4 / 4 tests (health, empty question rejected, answer cites the gold section, off-topic question refused). Real server with curl: first request 2.6s with the correct citation, so the warm-up removed the ~7s cold start.
- Commit: "Step 11: FastAPI /ask endpoint with start-up warm-up"
## 2026-12-05 Step 12: harder golden set
- Built: evals/golden_hard.jsonl with 16 questions: 12 paraphrases (several name the machine only by its location, which is a Scope/Purpose trap) and 4 near-miss refusals (P-102, HP-40 oil change, C-200 grease, guard bolt torque). golden_set.jsonl is unchanged. recall.py, answer_eval.py and faithfulness.py take an optional file argument, for example python -m evals.recall evals/golden_hard.jsonl.
- Broke: the paid evals could not run because the ANTHROPIC_API_KEY line was removed from ~/.zshrc while the old key was revoked.
- Fixed: added the key back to ~/.zshrc and checked its length before running the paid evals.
- Check passes (free recall eval): Recall@5 12/12 for both systems. MRR@5 retrieve 1.000, re-rank 0.944. On h03 the re-ranker dropped the gold section from rank 1 to rank 3 (shaking vs vibration). Margins are thinner than on the original set (h09 0.047, h04 0.061).
- Commit: "Step 12: harder golden set; re-ranker hurts one paraphrase"
## 2026-12-05 Step 13: every claim traces to a citation
- Built: changed the answer prompt in src/rag/answer.py. The old rule said not to cite Scope or Purpose sections. The new rules say to cite every section the answer relies on, including a Scope or Purpose section used to identify the machine, but never to cite one for a fact it doesn't state.
- Broke: on the hard set, h03 ("coolant line pump") had an unsupported claim, "Pump P-101 is a coolant pump". The answer was right, but the fact came from the Purpose section, and the old prompt told Claude not to cite it.
- Fixed: the prompt change above. h03 now cites "1. Purpose" and "4. Vibration limits".
- Check passes (before -> after):
  - Hard answer eval 16/16 -> 16/16 (all 4 near-miss refusals held)
  - Hard faithfulness 30/31 (97%) -> 35/35 (100%); correctness 12/12 -> 12/12
  - Original answer eval 15/15 -> 15/15. q08 still cites "2. Lockout before maintenance", but now also cites "1. Scope": an extra citation, not a wrong one.
  - Original faithfulness 31/31 -> 31/31; correctness 13/13 -> 13/13
- Commit: "Step 13: cite every section an answer relies on"
## 2026-12-05 Step 14: hybrid scoring (embedding rank + re-ranker rank)
- Built: hybrid() in src/rag/rerank.py. It retrieves 10 chunks, ranks them by embedding and by cross-encoder, and sums 1/(60 + rank) from each (reciprocal rank fusion). The answer step and the API now use hybrid instead of rerank. recall.py compares retrieve, rerank and hybrid.
- Broke: nothing. The h03 margin printed as 0.000 and looked like a tie, but it was 0.0005 rounded to 3 decimals: gold (embedding 1, re-ranker 3) beat CM-7 (embedding 5, re-ranker 1).
- Check passes:
  - Recall eval: hybrid Recall@5 12/12 and 13/13, MRR@5 1.000 on both sets (re-rank alone was 0.944 on the hard set).
  - Hard set: answer eval 16/16, faithfulness 31/31 (100%), correctness 12/12.
  - Original set: answer eval 15/15, faithfulness 31/31, correctness 13/13.
  - API tests 4/4.
  - The claim count changes between runs because the answers are worded differently; what matters is that every claim is supported.
- Commit: "Step 14: hybrid scoring fixes the h03 re-rank regression"
## 2026-12-05 Step 15: public demo on Google Cloud Run
- Built: app.py, a Gradio page with a header, a "how it works" strip, answer cards, click-to-expand citation cards showing the SOP text, an amber refusal box, an "under the hood" table of the 5 ranked sections, and a side panel with the eval results. answer.py gained answer_with_sources() so the UI can show the cited text; answer() is unchanged. A Dockerfile installs CPU-only torch and bakes both models and the index into the image. Limits: 500 characters per question, 100 questions a day, 1 instance.
- Broke: Hugging Face Spaces now requires a paid plan for Gradio apps. On Cloud Run, the first deploy failed with a 403 because the build service account couldn't read the uploaded source.
- Fixed: moved to Google Cloud Run, and granted roles/run.builder to the compute service account. The API key is stored in Secret Manager, and it's a separate demo key, so it can be revoked without touching the dev setup.
- Check passes: local run with all 4 examples (3 cited answers, 1 refusal), API tests 4/4, and the live URL answered a paraphrase with citations (4-6 s) and refused the near-miss question.
- Commit: "Step 15: polished demo UI on Cloud Run"
## 2026-12-05 Step 16: model routing (Haiku first, Opus on doubt)
- Built: answer_with_sources() in src/rag/answer.py now asks Claude Haiku 5.5 first. It escalates to Claude Opus 5.5 when Haiku refuses, gives no citations, or cites a section that was not in the 5 retrieved chunks. RAG_ROUTE picks the route (opus, haiku or routed; routed is the default). evals/routing.py runs both golden sets through all three routes. The demo shows which model answered, the time and the cost.
- Broke: nothing in the evals. Haiku alone passed 31/31, so escalation is a safety net, not a fix for a failure we measured.
- Check passes (31 questions, both sets):
  - opus: 31/31, $0.00707 per question, median 2.64 s
  - haiku: 31/31, $0.00017 per question, median 1.68 s
  - routed: 31/31, Opus used 6 times (exactly the 6 refusals), $0.00144 per question, median 1.71 s
  - API tests 4/4. Live demo: the paraphrase was answered by Haiku; the HP-40 near-miss was escalated to Opus and refused.
- Commit: "Step 16: route to Haiku first, escalate refusals and doubtful answers to Opus"
## 2026-12-05 Step 17: a second judge from a different vendor (Google Gemini)
- Built: JUDGE=claude|gemini|both in evals/faithfulness.py. With both, Claude and Gemini grade the same answers with the same instructions and schema, and the run reports each judge's scores and how often they agree (all claims supported? reference fact present?). Gemini must pass the same planted-error check first.
- Broke: (1) Vertex AI refused Gemini on the free-trial Cloud account ("requires an eligible paid billing account"). (2) The free AI Studio key hit 503 "high demand" on gemini-3.8-flash, and two runs hung for an hour. (3) The free tier allows 20 requests a day per model, and some model names share one quota.
- Fixed: use a free AI Studio key (GEMINI_API_KEY) instead of Vertex; retry 503s with backoff; a 2-minute timeout per call so a run fails instead of hanging; switched to gemini-3.6-flash (1.7 s per call vs 20 s).
- Check passes:
  - Both judges caught the planted errors.
  - Original set: Claude 24/24 claims supported, Gemini 20/20; correctness 13/13 for both; judges agree on 13/13 answers.
  - Hard set (2026-12-06, gemini-3.1-flash-lite, because the larger Flash models were overloaded; it passed the planted-error check): Claude 32/32 claims supported, Gemini 26/27 (96%); correctness 12/12 for both; the judges agree on 11/12 answers.
  - The one disagreement, h09: the answer says a 0.4 mm sink mark is a major defect, because the SOP sets the limit at sink marks deeper than 0.3 mm. Gemini marked that claim unsupported, because the source never says 0.4 mm; the answer applies the rule to the question's number. Claude accepted it. The answer is right; the judge rule "nothing may be added or inferred" is ambiguous about applying a stated rule to the question's own facts. Next fix: say in the judge prompt that applying a rule the source states to facts given in the question counts as supported, then rerun both judges.
  - Claims counts differ because each judge splits answers into claims differently; the verdicts match.
- Commit: "Step 17: independent Gemini judge agrees with Claude's judge"
## 2026-12-05 Project close
- The PRD is complete: ingest, retrieve, rank, cited answers with refusal, evals, API, and a public demo. Extras beyond the PRD: a harder golden set, hybrid ranking, model routing and a second-vendor judge.
- Final numbers (31 questions): gold section ranked 1st on all 25 answerable; 31/31 correct citation or refusal; 100% of claims supported by Claude's judge; a Gemini judge agreed on 24/25 answers, and the one disagreement was a judge-rule ambiguity, not a wrong answer; $0.0014 per question, median 1.7 s.
- Known limits: 5 short synthetic SOPs; the judge rule needs a line about applying a stated rule to the question's facts; no auth, logging or caching beyond the demo limits.
