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
