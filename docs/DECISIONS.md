# Decisions

Format for each entry: Decision, Alternatives considered, Why, Measured result (fill in when known).

## D-000: Development setup
- Decision: Python 3.12 in a project venv. Claude Code in guided mode inside VS Code. Git and a private GitHub repo.
- Alternatives: Python 3.9 (macOS system version, too old for current libraries). Cursor (used before). Terminal-only Claude Code.
- Why: Python 3.12 supports the current LangGraph and sentence-transformers releases. VS Code shows every change the agent makes. Guided mode keeps the core code written by the owner.
- Measured result: not applicable.
## D-001: Chunk by section
- Decision: one chunk per "## " heading, with the document title in every chunk.
- Alternatives considered: fixed-size character chunks (rejected).
- Why: the golden set labels answers by section, so Recall@5 is measured per section. The title keeps each chunk readable on its own.
- Tradeoff: section lengths vary, so some chunks are long and some short.
- Measured result: Recall@5 = 13/13 on the answerable golden questions (20 chunks in the index).
## D-002: Recall@5 eval by (doc, section)
- Decision: I count a hit when one of the top 5 chunks has the same doc and section as the gold answer.
- Alternatives: matching by chunk ID. I didn't, because the golden set labels sections, not chunks.
- Why: to score the system on the same unit the answers are tagged with.
- Tradeoff: there are only 20 chunks, so the top 5 is a quarter of the corpus and a perfect score is easy.
- Measured result: 13/13, embeddings only, no re-ranker.
- Next: add MRR so I can see at which rank the correct section shows up.
## D-003: Re-rank top 10 down to 5 with a cross-encoder
- Decision: retrieve 10 chunks, re-score them with BAAI/bge-reranker-base, keep the top 5.
- Alternatives considered: retrieval only (already 13/13); re-ranking only the top 5 (cannot rescue a correct chunk sitting at rank 6-10); re-ranking all 20 chunks (works at this size, but does not scale).
- Why: the embedding model scores question and chunk separately; the cross-encoder reads them together, so it judges relevance better. It is slower, so it only sees a short list.
- Tradeoff: one extra 1.1 GB model and slower queries. Margins are on different scales, so they compare questions within one system, not the two systems.
- Measured result: no gain on this golden set. Both systems Recall@5 13/13, MRR@5 1.000. The re-ranker separates rank 1 from rank 2 sharply on 12 of 13 questions; q08 stays a near tie (0.991 vs 0.950) against the Scope section.
- Update (2026-12-05, hard set of 16 questions): the re-ranker made one case worse. h03 ("At what shaking level must the coolant pump be stopped?") fell from rank 1 to rank 3, because the cross-encoder did not link shaking to vibration or stopped to trip; it ranked CM-7's "shut the compressor down" first, with every score near 0. Retrieve-only MRR@5 1.000 vs re-rank 0.944; Recall@5 12/12 for both. Kept for now: the correct section stays in the top 5, so Claude still sees it.
- Update (Step 14): replaced plain re-ranking with reciprocal rank fusion of the embedding rank and the cross-encoder rank (1/(60 + rank) each). Ranks are fused, not scores, because the two models' scores are on different scales. Alternative not taken: bge-reranker-large (a 2.2 GB download, and it might share the same synonym blind spot). Result: hard-set MRR@5 back to 1.000 (h03 rank 1); original set unchanged; same two model calls, so latency is unchanged.
## D-004: Structured JSON output for citations and refusal
- Decision: Claude returns JSON with answerable (true/false), answer, and citations (doc and section), enforced with output_config json_schema.
- Alternatives considered: free text with "[doc / section]" tags (needs fragile parsing); the API's built-in citations feature (cites character ranges, not our section labels); a refusal phrase like "I don't know" (has to be string-matched).
- Why: the eval can check the citation and the refusal directly, without reading prose. The sources are labelled with doc and section, so the citations use the same unit as the golden set.
- Tradeoff: the answer text itself is not checked; it is wordier than the references. Faithfulness needs an LLM judge.
- Measured result: 15/15 on the golden set (13 cited correctly, 2 refused). About $0.30-0.50 for a full run on claude-opus-5-5.
- Update (Step 13): the first prompt said not to cite Scope or Purpose sections, so a fact taken from Purpose ("P-101 is the coolant pump") went uncited and the judge marked it unsupported. Now the prompt says to cite every section the answer relies on, and never to cite one for a fact it doesn't state. Hard-set faithfulness went from 30/31 to 35/35; the original set stayed at 15/15 and 31/31. Cost of the change: q08 now also cites Scope, an extra citation.
## D-005: LLM judge for faithfulness, with a planted-error check
- Decision: Claude splits each answer into claims and marks each one supported or not by the cited sections only. Scores: faithfulness (supported / all claims) and correctness (answer contains the reference fact). A sanity check with a planted bad answer runs before every judge run.
- Alternatives considered: exact match against the reference (fails on correct paraphrases and extra true details); human review only (does not scale or repeat); a different model as judge (more independent, kept as an option).
- Why: the Step 8 eval checks citations, not whether each sentence is true to the source. Checking per claim shows exactly which sentence is unsupported. The planted check proves the judge is not just passing everything.
- Tradeoff: the same model writes and judges the answers, which can be lenient on its own work. Costs about $0.60-0.90 per run.
- Measured result: faithfulness 31/31 (100%), correctness 13/13, planted errors caught.
## D-006: Measure latency per stage, warm, with cost from token counts
- Decision: time retrieve, re-rank and Claude separately over all 15 questions after an untimed warm-up query; report median and max. Cost = input tokens x $4/M + output tokens x $20/M (claude-opus-5-5; output includes billed thinking).
- Alternatives considered: one end-to-end timer (hides where the time goes); timing rerank() and subtracting retrieve (gave negative times); no warm-up (first question looks ~7s slow).
- Why: per-stage numbers show what to optimise. Median shows normal use; max shows the worst case.
- Tradeoff: one machine, one network, 15 questions; numbers will differ on a server.
- Measured result: median 2.71s (retrieve 0.20s, re-rank 0.22s, Claude 2.27s), max 3.77s; about $0.0067 per question. Claude is about 85% of the wait; the re-ranker adds only 0.22s.
## D-007: FastAPI endpoint with start-up warm-up
- Decision: POST /ask returns the Answer JSON; GET /health for checks. A lifespan hook runs one retrieve + re-rank at start-up. Plain def endpoint (runs in a worker thread). Questions limited to 1-500 characters. Claude API errors return 502.
- Alternatives considered: async def endpoint (answer() blocks, so it would freeze the server during each call); lazy model loading on the first request (first user waits ~7s); no length limit (huge prompts cost money).
- Why: the Step 10 cold start showed the first request would be slow, so the server pays that cost at start-up instead. Input checks at the boundary protect cost and stability.
- Tradeoff: start-up takes a few seconds longer. No auth, rate limits or caching yet.
- Measured result: 4/4 tests pass; first real request 2.6s instead of ~7s.
## D-008: Haiku first, escalate to Opus on refusal or doubtful citations
- Decision: Claude Haiku 5.5 answers first. Escalate to Claude Opus 5.5 if Haiku refuses, gives no citations, or cites a section it was not given.
- Alternatives considered: Opus for everything (5x the cost, slower); Haiku only (cheapest, also 31/31 here, but nothing double-checks a refusal); a separate classifier to pick the model (one more model to build and evaluate).
- Why: most questions are lookups a small model handles. A wrong refusal is the costly mistake for a technician, so every refusal gets a second opinion from the strongest model. The escalation checks are plain code, so they cost nothing.
- Tradeoff: an escalated question pays for two calls and takes longer (about 6 s on the live demo). Haiku alone passed the same 31 questions, so on this set the routing only proves itself on refusals; a larger set could show Haiku errors that the checks don't catch (a wrong fact with a correct citation).
- Measured result (31 questions): routed 31/31, Opus used on 6 (the 6 refusals), $0.00144 per question vs $0.00707 for Opus only (about 5x less), median 1.71 s vs 2.64 s.
## D-009: A second judge from a different vendor
- Decision: grade the same answers with Gemini as well as Claude (JUDGE=both), with the same instructions, JSON schema and planted-error check, and report agreement.
- Alternatives considered: only the Claude judge (cheapest, but it grades a Claude model's answers, so it may be lenient); human review (the most trusted, but slow and not repeatable); Gemini on Vertex AI (blocked on a free-trial billing account).
- Why: if a judge from another vendor reaches the same verdicts, the 100% faithfulness score isn't just one model approving its own family's wording.
- Tradeoff: two judges double the judging calls. The free AI Studio tier is limited to 20 requests a day per model and is sometimes overloaded, so the code retries, times out, and lets you pick the model with GEMINI_MODEL.
- Measured result: original set, judges agree on 13/13 answers (Claude 24/24 claims, Gemini 20/20). Hard set (gemini-3.1-flash-lite), agree on 11/12; Gemini 26/27 claims. The one disagreement (h09) was Gemini refusing to count "0.4 mm is major" as supported when the source says "deeper than 0.3 mm is major". The answer is right; the strict wording of my judge rule allowed both readings. So a second judge is useful not only to confirm scores, but to find ambiguities in the grading rule itself. Different Gemini models graded the two sets (gemini-3.6-flash, then flash-lite) because of free-tier limits.
