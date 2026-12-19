# Scripts

Developer and release utilities live here. Keep scripts dependency-free where
possible, deterministic, and safe to run locally.

Planned / available:

- `python -m hybrid_kv demo` — end-to-end smoke demo (in package CLI).
- `python benchmarks/bench.py --quick` — benchmark smoke test.
- `python -m hybrid_kv serve` — health/metrics sidecar.
- `bootstrap_dev.sh` — create `.venv`, install dev dependencies, run checks.
- `gpu_smoke.py` — verify CUDA device availability and copy bandwidth (needs GPU).
