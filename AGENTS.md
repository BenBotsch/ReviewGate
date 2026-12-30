# Rules for contributors and coding agents

- Python 3.12, `uv`, `ruff` with line length 100, `mypy --strict`, Google-style docstrings.
- Before a commit: `ruff check`, `ruff format --check`, `mypy`, `pytest`.
- The model gets read-only tools. Writing happens in the graph after an approval.
- Do not tune prompts or rules on `cases/test.json`. Use `cases/dev.json`.
- All example documents are invented.
