# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-19

### Added

- `KVBlockStore` with real payload storage across GPU/CPU/NVMe tiers, fixed-size
  blocks, generation-safe handles, tenant quotas, pinning, LRU/SLRU eviction.
- File-backed NVMe tier with atomic replace, `fsync`, CRC32 verification, and
  zeroization on release.
- Async `put_async`/`get_async` API backed by a bounded `TransferScheduler` with
  retries, flush, and `BackpressureError`.
- Optional PyTorch CUDA GPU-tier payloads via `StoreConfig.cuda_device`
  (fail-fast when CUDA is unavailable) on a dedicated copy stream/event.
- Dependency-free metrics registry (counters/gauges/histograms, Prometheus
  rendering), `stats()`, `health()`, and HTTP sidecar (`/healthz`, `/stats`,
  `/metrics`).
- Prefix-cache hashing helpers and bounded `PrefixIndex`.
- Request-scoped paged-attention adapter (`RequestKVAdapter`).
- Benchmark harness (uniform/Zipf/prefix workloads) and CLI
  (`python -m hybrid_kv demo|bench|serve|info`; `hybrid-kv` entry point).
- Expanded tests: store integrity, NVMe corruption, zeroization, concurrency,
  async backpressure/retries, policies, metrics, server, CLI, benchmark, adapter.
- Operational runbook (`docs/RUNBOOK.md`).

### Changed

- Package version bumped to `0.2.0`; README updated with implementation status,
  API examples, CUDA opt-in, and remaining production gaps.
- CI now also runs the demo and quick benchmark smoke checks.

## [0.1.0] - 2026-12-19

### Added

- Repository kickoff: README, architecture notes, production plan, ADR template.
- Pure-Python reference tiered block manager (`hybrid_kv`) with LRU eviction,
  pinning, promotion/demotion, and per-tier statistics.
- CPU-only CI (lint + tests), issue/PR templates, CODEOWNERS, Dependabot.
