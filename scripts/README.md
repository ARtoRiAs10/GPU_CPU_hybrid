# Scripts

Developer and release utilities live here. Keep scripts dependency-free where
possible, deterministic, and safe to run locally.

Planned:

- `bootstrap_dev.sh` — create `.venv`, install dev dependencies, run checks.
- `check.sh` — lint, format check, tests (used locally and mirrored by CI).
- `release.sh` — tag-driven build/verification helper (Phase 4).
- `gpu_smoke.py` — verify CUDA device availability and copy bandwidth (Phase 2).
