# GPU_CPU_hybrid

**Hybrid GPU/CPU tiered KV-cache storage for LLM inference.**

[![CI](https://github.com/ARtoRiAs10/GPU_CPU_hybrid/actions/workflows/ci.yml/badge.svg)](https://github.com/ARtoRiAs10/GPU_CPU_hybrid/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-v0.2%20implementation-blue.svg)](CHANGELOG.md)

`GPU_CPU_hybrid` keeps the hot working set of transformer KV cache in GPU memory
and spills warm blocks to CPU memory, with an optional file-backed NVMe tier.
The goal is to serve more concurrent tokens on the same GPU while making
transfer behavior observable, bounded, and testable.

> **Status:** v0.2 Python implementation. The core store, tiering, NVMe
> persistence, async transfer scheduler, metrics sidecar, CLI, benchmark, and
> request-scoped adapter are implemented and covered by CPU CI. The GPU tier is
> memory-buffer based by default and uses PyTorch CUDA tensors when
> `cuda_device` is configured on a CUDA-capable host (requires
> `pip install "hybrid-kv[cuda]"`; no GPU is required for the core test suite).
> See [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md) for the remaining
> production roadmap (C++/CUDA core, hardware benchmarks, release signing).

## Features

- **Three tiers:** GPU (hot), CPU (warm), optional NVMe (cold, crash-safe files
  with atomic replace, `fsync`, CRC32 verification, and zeroization).
- **Eviction policies:** LRU and SLRU (probation/protected approximation).
- **Generation-safe handles:** stale handles are rejected; tenant quotas are
  isolated.
- **Pinning and reference counting:** blocks in use are never evicted;
  releasing zeroizes and frees payloads.
- **Async API with backpressure:** `put_async`/`get_async` use a bounded worker
  pool with retries and explicit `BackpressureError` instead of unbounded queues.
- **Observability:** Prometheus text metrics, structured `stats()`/`health()`,
  and a dependency-free HTTP sidecar (`/healthz`, `/stats`, `/metrics`).
- **Prefix cache helpers:** stable content-addressed prefix keys and a bounded
  `PrefixIndex`.
- **Runtime adapter:** request-scoped paged-attention-style facade that tracks
  and releases logical blocks.
- **CLI + benchmark harness:** reproducible workloads (uniform, Zipf,
  shared-prefix) with latency percentiles and hit ratios.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests and lint
ruff check .
pytest -q

# End-to-end demo (uses a temporary NVMe directory)
python -m hybrid_kv demo

# Benchmark (CPU/simulated-GPU; use --json for machine-readable output)
python benchmarks/bench.py --quick
python benchmarks/bench.py --workload zipf --policy slru --ops 20000 --json
```

### Library example

```python
from pathlib import Path
from hybrid_kv import BlockKey, KVBlockStore, StoreConfig, Tier

B = 4096
config = StoreConfig(
    gpu_bytes=8 * B,          # hot GPU blocks
    cpu_bytes=32 * B,         # warm CPU blocks
    nvme_bytes=64 * B,        # optional cold tier
    block_size_bytes=B,
    policy="lru",
    quotas={"tenant-a": 16 * B},
    zeroize=True,
    nvme_dir=Path("/var/lib/hybrid-kv"),
)
store = KVBlockStore(config)
try:
    handle = store.put(BlockKey("tenant-a", 1), b"\x01" * B)
    data = store.read(handle, promote=True)
    assert data == b"\x01" * B

    store.pin(handle)
    store.unpin(handle)
    store.release(handle)

    print(store.stats())
    print(store.health())
    print(store.metrics_prometheus())
finally:
    store.close()
```

### Optional CUDA device tier

On a host with PyTorch + CUDA:

```bash
pip install -e ".[cuda]"
```

```python
config = StoreConfig(
    gpu_bytes=8 * B,
    cpu_bytes=32 * B,
    block_size_bytes=B,
    cuda_device="cuda:0",
)
```

The GPU tier then stores blocks as CUDA `uint8` tensors and transfers through a
dedicated CUDA stream/event. If CUDA is unavailable, configuration fails fast
with a clear error instead of silently falling back.

### HTTP sidecar

```bash
python -m hybrid_kv serve --host 127.0.0.1 --port 8080
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/metrics
```

### Request adapter example

```python
from hybrid_kv import RequestKVAdapter

adapter = RequestKVAdapter(store, tenant="serve", key_prefix="req")
adapter.write_block("request-1", 0, b"\x02" * B)
assert adapter.read_block("request-1", 0) == b"\x02" * B
adapter.release_request("request-1")
```

## Architecture

```text
Inference runtime / scheduler
        │ allocate / put / get / pin / release
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│                          KVBlockStore                                │
│  BlockTable + generations │ PolicyEngine (LRU/SLRU) │ TransferQueue  │
│  quotas, pinning, checks  │ eviction/demotion       │ bounded retries│
│  MetricsRegistry / health │ NVMe crash-safe layer   │ async futures  │
└───────────────┬────────────────────┬────────────────────┬────────────┘
                ▼                    ▼                    ▼
           GPU tier             CPU tier             NVMe tier
      memory / CUDA tensor   memory buffer      atomic files + CRC32
```

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — invariants, contracts, error taxonomy
- [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md) — phased production roadmap and gates
- [`docs/RUNBOOK.md`](docs/RUNBOOK.md) — operational procedures
- [`docs/adr/`](docs/adr/) — architecture decision records

## Repository layout

```text
.
├── docs/                         # architecture, plan, runbook, ADRs
├── src/hybrid_kv/
│   ├── store.py                  # tiered KV block store + NVMe + CUDA path
│   ├── block_manager.py          # metadata-only reference manager
│   ├── policies.py               # LRU / SLRU
│   ├── transfer.py               # bounded async transfer scheduler
│   ├── adapter.py                # request-scoped runtime adapter
│   ├── prefix.py                 # prefix hashing + index
│   ├── metrics.py                # counters/gauges/histograms + Prometheus
│   ├── server.py                 # /healthz, /stats, /metrics sidecar
│   ├── bench.py                  # benchmark harness
│   └── cli.py                    # `python -m hybrid_kv`
├── tests/                        # unit + integration + concurrency tests
├── benchmarks/bench.py           # CLI wrapper for benchmarks
└── .github/                      # CI, templates, CODEOWNERS, Dependabot
```

## Production plan and current gaps

`docs/PRODUCTION_PLAN.md` remains the source of truth. Remaining before a
sellable/GA release:

1. **Verified GPU performance evidence** — run benchmarks on real GPU hardware
   (H100/L40S/A100 class) and publish reproducible numbers.
2. **Native C++/CUDA core** — move the hot path out of Python for low-latency
   scheduling and true overlap of DMA with compute.
3. **Inference-framework integration** — validate the adapter against a real
   vLLM/SGLang-style paged-attention runtime and benchmark end-to-end tokens/s.
4. **GPU CI runner** — execute CUDA tests, stress/soak/chaos suites, and
   benchmark regression gates on real hardware.
5. **Release hardening** — wheels/containers, SBOM, signed artifacts, license
   audit, and runbook validation.

## Contributing

Maintained solely by **ARtoRiAs10**. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`SECURITY.md`](SECURITY.md).

## License

MIT — see [`LICENSE`](LICENSE).
