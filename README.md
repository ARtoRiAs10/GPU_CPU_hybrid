# GPU_CPU_hybrid

**Hybrid GPU/CPU tiered KV-cache storage for LLM inference.**

[![CI](https://github.com/ARtoRiAs10/GPU_CPU_hybrid/actions/workflows/ci.yml/badge.svg)](https://github.com/ARtoRiAs10/GPU_CPU_hybrid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-planning-orange.svg)](docs/PRODUCTION_PLAN.md)

`GPU_CPU_hybrid` keeps the hot working set of transformer KV cache in GPU HBM
and overflows/caches blocks in CPU DRAM (with an optional NVMe/remote tier).
The goal is to serve more concurrent tokens on the same GPU while keeping
transfer overhead and tail latency within production SLOs.

> **Status:** kickoff / reference design. The repository currently contains a
> pure-Python reference block manager and the production-grade engineering plan
> in [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md). CUDA transfer
> engine and inference-framework adapters are planned in phases 2–4.

## Why this project

LLM serving is increasingly memory-bound: KV cache grows with context length ×
batch size and often dominates GPU HBM. A tiered cache lets operators trade
cheap host memory and bandwidth for scarce GPU memory without changing model
semantics.

Design principles:

1. **Correctness first** — block ownership, pinning, and eviction are
   deterministic and tested on CPU before any CUDA code runs.
2. **Overlap, don't serialize** — host↔device copies run on dedicated CUDA
   streams and overlap with compute.
3. **Observable by default** — every tier, transfer, eviction, and OOM event is
   measured; performance regressions fail CI.
4. **Framework-friendly** — a small C++/CUDA core with Python bindings and
   adapters for vLLM-style paged attention schedulers.
5. **Safe for multi-tenant serving** — tenant-isolated namespaces, bounded
   queues, and zeroization on release.

## Architecture at a glance

```text
┌──────────────────────────────────────────────────────────────────────┐
│                      Inference runtime / scheduler                   │
│             (vLLM, SGLang, TensorRT-LLM adapter, or SDK)            │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ allocate / get / put / pin / release
┌───────────────────────────────▼──────────────────────────────────────┐
│                     Tiered KV Cache Manager (core)                   │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────────────────┐  │
│  │ BlockTable   │  │ PolicyEngine │  │ TransferScheduler         │  │
│  │ refcounts    │  │ LRU / SLRU / │  │ backpressure, retries,    │  │
│  │ pinning      │  │ prefix-aware │  │ stream/event ordering     │  │
│  └──────────────┘  └──────────────┘  └────────────┬──────────────┘  │
└───────────────┬───────────────────┬───────────────┬──────────────────┘
                │                   │               │
        ┌───────▼──────┐    ┌───────▼──────┐  ┌────▼──────────────┐
        │ GPU tier     │    │ CPU tier     │  │ NVMe / remote tier│
        │ HBM blocks   │    │ pinned DRAM  │  │ optional          │
        └──────────────┘    └──────────────┘  └───────────────────┘
```

Full component responsibilities, data model, APIs, and failure semantics are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Current reference implementation

The pure-Python reference package models the tiered allocator and eviction
semantics without requiring a GPU:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

```python
from hybrid_kv import BlockKey, Tier, TieredBlockManager

mgr = TieredBlockManager(
    capacities={Tier.GPU: 1024, Tier.CPU: 8192},
    block_size_bytes=1024,
)
key = BlockKey(tenant="default", block_id=1)
block = mgr.insert(key)
mgr.get(key)  # updates recency (and optionally promotes)
mgr.pin(key)  # protect from eviction while in use
mgr.unpin(key)
mgr.release(key)
print(mgr.stats())
```

## Production plan

The phased plan to take this from reference prototype to production-grade
library is in [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md). It covers:

- target workloads, SLOs, and capacity model;
- architecture, memory ownership, and transfer-engine design;
- reliability, security, multi-tenancy, and failure modes;
- testing pyramid, CUDA CI strategy, and performance regression gates;
- packaging, observability, release engineering, and operations;
- a phase-by-phase roadmap with exit criteria and a readiness checklist.

## Repository layout

```text
.
├── docs/
│   ├── ARCHITECTURE.md          # component design and API contracts
│   ├── PRODUCTION_PLAN.md       # production-grade roadmap and gates
│   └── adr/                     # architecture decision records
├── src/hybrid_kv/               # reference Python package
├── tests/                       # unit tests (CPU-only)
├── benchmarks/                  # benchmark harness (planned)
├── scripts/                     # developer utilities
└── .github/                     # CI, templates, CODEOWNERS
```

## Contributing

This repository is maintained by **ARtoRiAs10**. See
[`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md) before
opening an issue or pull request.

## License

MIT — see [`LICENSE`](LICENSE).
