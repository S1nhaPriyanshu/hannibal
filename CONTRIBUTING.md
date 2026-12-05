# Contributing to Hannibal

1. Fork the repository and create a feature branch.
2. Set up a local virtual environment:
   ```bash
   uv venv .venv --python 3.12
   uv pip install -e ".[dev]"
   ```
3. Run offline tests and lint before opening a PR:
   ```bash
   .venv/bin/ruff check src tests
   .venv/bin/pytest -q
   ```
4. If you modify `web/`, rebuild the bundled static assets:
   ```bash
   cd web && npm install && npm run build
   ```
