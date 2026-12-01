# Decisions

Format for each entry: Decision, Alternatives considered, Why, Measured result (fill in when known).

## D-000: Development setup
- Decision: Python 3.12 in a project venv. Claude Code in guided mode inside VS Code. Git and a private GitHub repo.
- Alternatives: Python 3.9 (macOS system version, too old for current libraries). Cursor (used before). Terminal-only Claude Code.
- Why: Python 3.12 supports the current LangGraph and sentence-transformers releases. VS Code shows every change the agent makes. Guided mode keeps the core code written by the owner.
- Measured result: not applicable.
