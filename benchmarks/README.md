# Benchmarks

Planned in **Phase 3** of [`docs/PRODUCTION_PLAN.md`](../docs/PRODUCTION_PLAN.md).

The harness will measure, per workload (uniform, Zipf, shared-prefix, streaming):

- tier hit ratio and eviction counts;
- API latency p50/p95/p99 (metadata vs transfer wait);
- effective decode throughput overhead against a GPU-only baseline;
- host↔device copy bandwidth utilization;
- pinned-block accounting and fragmentation.

Every published result must record hardware, driver, CUDA/runtime versions,
clock/power mode, and commit SHA, and must be reproducible with a single command.
