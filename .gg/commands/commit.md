---
name: commit
description: Run checks, agent code review, commit with AI message, and push
---

1. Run quality checks, fix ALL errors before continuing:
   `uv run ruff check . --fix` (auto-fix) then `uv run ruff check .`
   `uv run pyright`
   `uv run pytest tests/ -q`

2. Review: `git status`, `git diff --staged`, `git diff`

3. Fast review gate: spawn ONE subagent with the full diff. Review ONLY for real bugs,
   regressions, leftover debug code, unintended changes. Score each issue 0-100 confidence
   (pre-existing/nitpicks = false positives). Report ONLY issues >= 80 confidence with
   file:line + one-line fix. If none, reply "CLEAR".

4. If CLEAR: skip to step 5 and push WITHOUT asking. If issues reported: STOP, ask:
   "A) Fix first then commit & push  B) Commit & push anyway". On A: fix, re-run step 1.
   On B: continue.

5. `git add` specific files (not -A)

6. Commit message: start with verb (Add/Update/Fix/Remove/Refactor), one line, concise.

7. `git commit -m "message" && git push` — no pause.
