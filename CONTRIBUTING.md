# Contributing

Thank you for your interest in `GPU_CPU_hybrid`.

## Maintainership

This repository is owned and maintained by **ARtoRiAs10**. To keep ownership and
provenance unambiguous, **ARtoRiAs10 is the only contributor** to this
repository. External issues and design discussions are welcome, but unsolicited
pull requests may be closed without merge. Do not add other maintainers or
commit authors.

## Development workflow

1. Open an issue describing the bug or design change (for non-trivial work).
2. Clone the repository and create a topic branch from `main`.
3. Install the development environment:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   pre-commit install   # optional, if configured
   ```

4. Make focused changes with tests and documentation updates.
5. Run the local checks:

   ```bash
   ruff check .
   pytest -q
   ```

6. Commit using a clear message (Conventional Commits preferred:
   `feat:`, `fix:`, `docs:`, `test:`, `build:`, `ci:`, `refactor:`, `perf:`).
7. Push the branch and open a pull request targeting `main`.

## Coding standards

- Python: 3.11+, type hints on public APIs, `ruff` clean.
- C++/CUDA (when added): C++20, `clang-tidy`/`clang-format`, RAII and no raw
  owning pointers, explicit error handling at device boundaries.
- Every new behavior needs a test. Performance-sensitive changes need a
  benchmark entry and before/after numbers.
- Never commit secrets, credentials, private datasets, or proprietary model
  data.

## Commit authorship

All commits must be authored as **ARtoRiAs10**
(`121500265+ARtoRiAs10@users.noreply.github.com`). AI-assisted code is allowed,
but do not add `Co-authored-by` trailers naming other accounts.

## Reporting security issues

Do **not** open a public issue for a vulnerability. Follow
[`SECURITY.md`](SECURITY.md).
