# Build Log

Format for each entry: Date, What was built, What broke, How it was fixed, Commit.

## 2026-12-01: Setup
- Built: Homebrew, Python 3.12, GitHub CLI (logged in), Claude Code 2.1.291, Git. VS Code installed. Project folder with CLAUDE.md, requirements.txt, and the docs folder. Corpus of 5 synthetic SOPs and a 15-question golden set.
- Broke: Python 3.9 on macOS was too old. VS Code's `code` command was not on PATH. Homebrew downloads were slow.
- Fixed: Installed Python 3.12 with Homebrew. Skipped the `code` command and opened the folder from VS Code's File menu. Installed VS Code from the browser route.
- Commit: not yet made.
2026-12-01