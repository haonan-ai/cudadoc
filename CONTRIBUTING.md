# Contributing to cudadoc

1. Keep `cudadoc` **zero-dependency** (Python 3.10+ standard library only) and **100% read-only**.
2. Never import `torch` or allocate GPU memory during diagnostics.
3. Run tests and linter before submitting PRs:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
ruff check src tests
```
