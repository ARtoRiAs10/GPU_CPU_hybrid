# GPU_CPU_hybrid — Production-Grade Engineering Plan

**Owner / sole contributor:** ARtoRiAs10
**Status:** Draft v1.0 (kickoff)
**Last updated:** 2026-12-19

This document is the execution plan for turning the reference tiered KV-cache
prototype into a production-grade library that can be embedded in LLM serving
stacks. It defines the target system, SLOs, architecture, engineering standards,
milestones, and production-readiness gates.

---

## 1. Executive summary

`GPU_CPU_hybrid` provides a tiered KV-cache store: hot KV blocks live in GPU
HBM, warm blocks spill to pinned CPU DRAM, and an optional cold tier can use
NVMe or remote memory. The project ships as a C++/CUDA core with Python
bindings, a pure-Python reference implementation for CPU-only development, and
adapters for paged-attention inference runtimes.

**Problem:** KV cache grows with context length × concurrency and often caps GPU
utilization before compute does. Naively copying blocks between host and device
adds latency spikes and destroys p99 throughput.

**Approach:** a deterministic block manager, an asynchronous transfer engine
that overlaps DMA with compute, an eviction/promotion policy engine, and
first-class observability and backpressure.

**Production definition:** reproducible wheels and containers, CUDA and CPU CI,
benchmarked SLOs, fault-injection tests for OOM/transfer failures, a documented
threat model, runbooks, and a release/support process.

---

## 2. Goals, non-goals, and constraints

### 2.1 Goals

| ID | Goal | Measure |
|---|---|---|
| G1 | Increase effective KV capacity per GPU | ≥ 4× tokens with CPU tier vs GPU-only (workload-dependent) |
| G2 | Keep transfer overhead bounded | ≤ 5% throughput regression on steady-state decode; p99 latency overhead ≤ 10% |
| G3 | Correctness under pressure | Zero data corruption across stress/soak/chaos suites |
| G4 | Predictable memory behavior | No unbounded allocation; every queue and pool has a hard cap |
| G5 | Easy integration | Python API stable within a major version; adapters for at least one paged-attention runtime |
| G6 | Operable in production | Metrics, traces, health checks, runbooks, and rollback documented |

### 2.2 Non-goals (v1)

- Training-time KV/activation checkpoint storage.
- Model weights, tokenizer, or prompt storage.
- Cross-datacenter distributed cache consistency (out of scope until Phase 6).
- Supporting arbitrary tensor layouts before the block format is stabilized.

### 2.3 Constraints

- Linux-first (x86_64; aarch64 planned), NVIDIA CUDA 12.x for GPU builds.
- Python 3.11–3.13 for the reference and binding layers.
- CPU-only environments must be able to run the full unit test suite and
  reference implementation.
- Single maintainer (`ARtoRiAs10`); automation and documentation must reduce
  bus-factor risk.

---

## 3. Target workloads and SLOs

### 3.1 Reference workloads

| Workload | Shape | Why it matters |
|---|---|---|
| Long-context chat | 1–8 concurrent requests, 32k–128k context | KV larger than HBM; hit ratio matters |
| High-concurrency decode | 32–256 short requests, 2k–8k context | Transfer latency and scheduling overhead dominate |
| Shared-prefix RAG | Many requests sharing system prompt/documents | Prefix caching and copy-on-write |
| Multi-tenant serving | Mixed tenants with isolated caches | Isolation, quotas, zeroization |
| Burst/preemption | Sudden batch growth, scheduler preemption | Eviction correctness and recovery |

### 3.2 Service-level objectives (single node, H100/L40S/A100 class GPU)

| Metric | Target |
|---|---|
| Steady-state decode throughput overhead vs GPU-only baseline | ≤ 5% |
| p99 time-to-first-token regression caused by KV transfers | ≤ 10% |
| CPU-tier hit ratio on long-context workload | ≥ 70% at 4× oversubscription |
| Host↔device transfer bandwidth utilization | ≥ 80% of measured peak for large blocks |
| OOM / crash rate under target load | 0 |
| Metadata operation latency (allocate/get/pin) | p99 ≤ 50 µs (CPU thread) |
| Recovery from failed transfer or poisoned block | Automatic retry/eviction; no corruption |
| Memory overhead (metadata + fragmentation) | ≤ 5% of configured tier capacity |

SLO numbers are provisional until Phase 2 baselines are measured on target
hardware; they become hard CI gates in Phase 5.

---

## 4. System architecture

### 4.1 Component map

```text
Inference runtime / scheduler
        │  (stable API: allocate, insert, get, pin, unpin, release)
        ▼
┌──────────────────────────────────────────────────────────────────┐
│                    TieredKVCacheManager                          │
│  ┌──────────────┐ ┌───────────────┐ ┌──────────────────────────┐ │
│  │ BlockTable   │ │ PolicyEngine  │ │ TransferScheduler        │ │
│  │ refcounts    │ │ LRU/SLRU/     │ │ queues, streams, events, │ │
│  │ pin state    │ │ prefix-aware  │ │ retries, backpressure    │ │
│  │ tenant map   │ │ admission     │ │                          │ │
│  └──────┬───────┘ └──────┬────────┘ └───────────┬──────────────┘ │
│         └────────────────┴──────────────────────┘                │
│                          │                                       │
│  ┌───────────────────────▼───────────────────────────────────┐   │
│  │ MemoryPool (per tier): fixed-size slab, free list,        │   │
│  │ stats, zeroize-on-release, NUMA awareness (CPU)            │   │
│  └───────┬────────────────────┬───────────────────────┬───────┘   │
└──────────┼────────────────────┼───────────────────────┼───────────┘
           ▼                    ▼                       ▼
      GPU tier             CPU tier              NVMe / remote tier
      cudaMalloc slab      cudaHostAlloc/pinned  io_uring / RDMA / store
      device kernels       (NUMA-local preferred) optional
```

### 4.2 Responsibilities

| Component | Responsibility | Must not |
|---|---|---|
| `BlockTable` | Map `(tenant, block_id)` → location, refcount, pin count, generation; enforce isolation | Perform I/O or eviction policy decisions |
| `MemoryPool` | Pre-allocated slab per tier, fixed block size, free list, zeroization, accounting | Allocate per request from OS/CUDA driver |
| `PolicyEngine` | Eviction (LRU now; SLRU/prefix-aware later), promotion/demotion, admission control, QoS | Block on device transfers |
| `TransferScheduler` | Submit async copies on dedicated streams, track events, order dependencies, retry transient failures, enforce queue bounds | Expose raw CUDA handles to callers |
| `Codec` (Phase 4) | Optional lossless/lossy KV compression/quantization for CPU tier | Change semantics silently; must be opt-in |
| `Telemetry` | Metrics, structured logs, traces, dashboards, alert hooks | Log raw KV contents or secrets |
| `Adapters` | Translate runtime paged-cache calls to manager API | Reach into internal pools |

### 4.3 Block lifecycle

```text
FREE ──allocate──▶ RESERVED ──write complete──▶ CLEAN/READY
                      │                              │
                      │ release                      ├─ get ─▶ access (recency update)
                      ▼                              ├─ pin ─▶ pinned (not evictable)
                    FREE ◀── release/evict ──────────┘
                                 │
                                 └─ demote ─▶ transfer QUEUED ─▶ IN_FLIGHT ─▶ resident in lower tier
                                                              └─ failure ─▶ retry / poison / evict
```

Invariants:

1. A block is resident in exactly one tier at a time (or in-flight with a
   single authoritative source).
2. A pinned block cannot be evicted or demoted until unpinned.
3. Refcount reaches zero only after all readers/writers have released; writers
   complete before the block becomes readable.
4. Generation counters detect use-after-free and stale handles.
5. Tenant ownership never changes; cross-tenant handles are rejected.

### 4.4 Memory and transfer engine (Phase 2–3)

- **Pools:** one slab per tier; GPU memory from `cudaMalloc` (or a supplied
  allocator/stream-ordered pool); CPU memory from `cudaHostAlloc` with fallback
  to `mmap`+registration; NUMA-first-touch policy for CPU pools.
- **Streams:** dedicated high-priority copy streams, one or more per direction;
  compute streams never wait on metadata locks.
- **Copies:** `cudaMemcpyAsync` for block transfers, batched where possible;
  pinned buffers enable true async DMA. Optional `cudaMemcpy3D`/batched APIs
  for multi-block coalescing.
- **Events:** completion events are recorded per batch; callers can wait,
  poll, or register callbacks. No busy-wait by default.
- **Backpressure:** bounded submission and completion queues; when full, API
  returns `WOULD_BLOCK`/`BUSY` or applies admission rejection instead of
  unbounded growth.
- **Alignment:** blocks aligned to 256 B (GPU) and page/2 MB boundaries for
  large host allocations to maximize DMA efficiency.
- **Error handling:** every CUDA call checked; poisoned blocks are never
  re-served; device errors surface as typed exceptions and increment metrics.

### 4.5 API sketch

Python (stable surface):

```python
mgr = TieredKVCacheManager(
    gpu_bytes=...,
    cpu_bytes=...,
    block_size=...,
    policy="lru",
    tenant_quotas={"tenant-a": ...},
    zeroize=True,
)
handle = mgr.allocate(tenant="t", block_id=7, tier="gpu")  # returns handle/gen
mgr.insert(handle, tensor)  # or write via callback
mgr.get(handle, promote=True)  # -> view/handle
mgr.pin(handle)
mgr.unpin(handle)
mgr.release(handle)
mgr.stats()  # structured metrics
mgr.close()  # idempotent
```

C++ core API is versioned separately (`hybrid_kv::Manager`); Python bindings
must not leak CUDA types into user-facing signatures.

### 4.6 Integration adapters

- **vLLM-style paged attention:** map logical KV block IDs to manager handles;
  hook preemption/eviction; write-through on block finalization.
- **SGLang / TensorRT-LLM:** evaluate after v1 block format is stable.
- **Standalone:** SDK + CLI/benchmark binary for reproducible experiments.

Adapters live in separate packages/modules so the core does not depend on a
specific runtime version.

---

## 5. Reliability and failure modes

| Failure | Detection | Behavior |
|---|---|---|
| GPU OOM during alloc | allocator returns null | Try eviction/demotion; if still unavailable return typed OOM; never crash |
| Host OOM | allocation failure | Same; optionally reject admission; metrics + log |
| `cudaMemcpyAsync` error | checked return + event status | Retry limited times; poison block; surface error; never serve partial data |
| Device lost / reset | error code on stream/context | Fail fast, mark cache unusable, report actionable error, require manager reinit |
| Stale handle / double release | generation + state check | Raise `InvalidHandleError`; no memory mutation |
| Cancelled request during transfer | handle state | Transfer completes or is cancelled safely; buffer not reused until event done |
| Process crash | n/a | On restart, host/device pools are fresh; no persistent on-disk state in v1 |
| Tenant exceeds quota | accounting check | Reject or evict only that tenant's blocks; no cross-tenant eviction |
| Slow NVMe/remote tier | timeout + queue depth | Circuit breaker, fall back to GPU/CPU or return busy |

Design rule: **any failure path must leave the block table consistent**; tests
inject failures at every transition.

---

## 6. Security and multi-tenancy

Threat model (v1):

- **Tenant data leakage** via handle guessing, reused buffers, or logs.
  Mitigation: tenant-scoped handles + random generation IDs, zeroize host
  buffers on release, never log KV payloads or prompts.
- **Denial of service** via unbounded allocations, huge block counts, or
  transfer queue flooding. Mitigation: per-tenant quotas, max block count,
  bounded queues, admission control, request size limits.
- **Side channels** (v1 best-effort): document that shared-GPU timing side
  channels are outside the v1 boundary unless dedicated-GPU mode is used.
- **Supply chain:** pinned dependencies, lockfiles, Dependabot, secret scanning,
  SBOM generation, signed release artifacts (Phase 5).
- **Memory safety:** C++ core built with ASan/UBSan in CI; fuzz tests for
  handle/state machine and serialization; no `reinterpret_cast` across untrusted
  boundaries.

Operational security: no secrets required at runtime; any optional remote-tier
credentials come from environment/secret manager and are redacted in logs.

---

## 7. Observability

### 7.1 Metrics (Prometheus naming)

- `hybrid_kv_tier_capacity_bytes{tier}`, `hybrid_kv_tier_used_bytes{tier}`
- `hybrid_kv_blocks{tier,state}`
- `hybrid_kv_hits_total{tier}`, `hybrid_kv_misses_total`, `hybrid_kv_evictions_total{tier,reason}`
- `hybrid_kv_transfers_total{src,dst,result}`, `hybrid_kv_transfer_bytes_total{src,dst}`
- `hybrid_kv_transfer_latency_seconds{src,dst}` (histogram)
- `hybrid_kv_queue_depth{queue}`, `hybrid_kv_backpressure_total`
- `hybrid_kv_pinned_blocks`, `hybrid_kv_fragmentation_bytes`
- `hybrid_kv_errors_total{type}`

### 7.2 Logs and traces

- Structured JSON logs with `tenant` hashed or omitted by policy; no payloads.
- OpenTelemetry spans around API calls and batch transfers, with queue wait vs
  device copy time separated.
- `hybrid_kv.health()` returns ready/degraded state and configuration summary.

### 7.3 Dashboards and alerts

- Dashboard: tier utilization, hit ratio, transfer latency heatmap, queue depth,
  eviction reasons, pinned-block count, error rate.
- Alerts: unavailable tier, transfer error rate > threshold, queue depth
  sustained near cap, fragmentation > 5%, zero free GPU blocks while pinned.

---

## 8. Performance engineering

- **Benchmark harness** (`benchmarks/`): configurable block size, tenant count,
  access pattern (uniform, Zipf, shared-prefix, streaming), concurrency, and
  tier capacities; reports throughput, hit ratio, p50/p95/p99 API latency,
  transfer bandwidth, and GPU memory saved.
- **Baselines:** record hardware, driver, CUDA, PyTorch/runtime versions,
  clocks, and power mode in every result file.
- **Regression gates:** after Phase 4, CI on the GPU runner runs a short
  benchmark suite; >5% regression on key metrics blocks merge unless waived in
  writing in the PR.
- **Profiles:** Nsight Systems/Compute traces checked in as text summaries (not
  large binaries) for transfer overlap validation.
- **Tuning knobs:** stream count, batch size, promotion threshold, prefetch
  depth, eviction policy parameters; defaults documented in one table.

---

## 9. Testing strategy

| Layer | Scope | Runs on |
|---|---|---|
| Unit | reference manager, policies, state machine, metrics, config validation | CPU CI, every PR |
| Property-based | invariants: no double-residency, pin safety, quota isolation, generation checks | CPU CI, every PR |
| CUDA unit | pool alloc, async copy correctness, event ordering, zeroize | GPU runner |
| Integration | runtime adapter against a tiny model / mock scheduler; end-to-end prefill/decode | GPU runner |
| Stress | randomized alloc/get/pin/release with oversubscription; multi-threaded clients | CPU + GPU |
| Soak | ≥ 24 h mixed workload; memory/handle leak detection | GPU runner nightly |
| Chaos | injected copy errors, OOM, device reset, cancellation at every state | GPU runner nightly |
| Security | handle fuzzing, cross-tenant attempts, secret scan, dependency audit | CPU CI |
| Performance | benchmark suite with baseline comparison | GPU runner on PR + nightly |

Coverage target: ≥ 90% line coverage for the core Python reference and C++
public paths; no untested error branches.

CUDA CI strategy: GitHub-hosted CPU runners for lint/unit/property tests;
self-hosted GPU runner (or cloud GPU job) for CUDA tests and benchmarks, with
strict concurrency limits and artifact retention.

---

## 10. Build, packaging, and CI/CD

- **Build system:** Python package via `pyproject.toml`; C++/CUDA extension via
  scikit-build-core/CMake; CUDA toolkit version matrix (12.x, one pinned
  primary).
- **Artifacts:** source distribution, CPU-only wheel, CUDA wheels tagged by
  CUDA major/minor, multi-arch container images (CPU dev image and GPU runtime
  image), SBOM (CycloneDX), checksums, optional Sigstore signing.
- **CI stages:** lint/format → type check → secret scan → unit/property tests →
  build wheels/containers → GPU tests → benchmark gate → release (tag-driven).
- **Release process:** Semantic Versioning; changelog updated per release;
  `vX.Y.Z` tag triggers build, artifacts, GitHub release notes, and SBOM.
- **Branch protection on `main`:** require CI, linear history, signed commits
  (once keys are set up), no force pushes; `CODEOWNERS` assigns `@ARtoRiAs10`.
- **Dependabot:** pip, GitHub Actions, and (later) container base images.

---

## 11. Operations and deployment

- **Deployment modes:** local process/SDK embedded in the inference server;
  container sidecar/linked library; Kubernetes DaemonSet/library injection docs.
- **Configuration:** environment variables + explicit Python config object;
  validate at startup and fail fast with actionable messages. No implicit
  defaults that silently disable security features.
- **Health/readiness:** `health()`/`/healthz` for any sidecar mode; reports tier
  availability, CUDA init status, configured capacities.
- **Runbooks:** setup on a new GPU host, tuning for long-context vs
  high-concurrency, diagnosing transfer stalls, handling device-lost, rolling
  back a release, emergency disable of CPU tier.
- **Capacity planning:** spreadsheet/formula for required host RAM given GPU
  HBM, target oversubscription, block size, and metadata overhead.
- **Support:** issue templates request hardware, versions, logs/metrics, and
  minimal reproduction. Security reports use GitHub private reporting.

---

## 12. Documentation plan

- `README.md` — problem, quick start, current status, architecture overview.
- `docs/ARCHITECTURE.md` — design contracts and diagrams.
- `docs/PRODUCTION_PLAN.md` — this plan.
- `docs/adr/` — one decision record per significant architectural choice.
- `docs/runbook.md` (Phase 5) — operational procedures.
- `docs/benchmarks.md` (Phase 3+) — methodology and published results.
- API reference generated from docstrings (Phase 4).
- `CONTRIBUTING.md`, `SECURITY.md`, `CHANGELOG.md`, license.

---

## 13. Governance and ownership

- **Owner:** `@ARtoRiAs10` is the sole maintainer and sole contributor.
- `CODEOWNERS` requires `@ARtoRiAs10` review on all paths.
- No other collaborators, bots with write access, or co-authors on commits.
- AI-assisted development is permitted, but a human maintainer remains
  accountable for every merged change.
- Decisions with long-term impact are recorded as ADRs in `docs/adr/`.
- License: MIT (permissive; suitable for embedding in commercial serving
  stacks). Dependency licenses must be compatible; a license audit runs before
  each release.

---

## 14. Phased roadmap

Estimates assume one full-time maintainer; each phase ends with a demo, docs,
and a tagged or merged milestone.

### Phase 0 — Kickoff and guardrails (Week 1) ✅ mostly complete

- [x] Create repository under `ARtoRiAs10` with MIT license.
- [x] README, architecture overview, production plan, ADR template.
- [x] CI for lint + CPU tests, issue/PR templates, CODEOWNERS, Dependabot,
      security policy, contributing guide.
- [x] Pure-Python reference block manager with tests.
- [ ] Enable branch protection, secret scanning, Dependabot alerts on GitHub.
- [ ] Add hardware/workload survey and confirm SLO targets with initial
      microbenchmarks on available GPU (or document lack of GPU).

**Exit criteria:** clean CI on `main`; repo settings hardened; plan approved.

### Phase 1 — Core reference and specifications (Weeks 2–3)

- Finalize block format, handle/generation semantics, state machine, error
  taxonomy, and API contracts in `docs/ARCHITECTURE.md` + ADRs.
- Implement full reference manager: quotas, pinning, promotion/demotion,
  SLRU/prefix-aware hooks, zeroization, stats, typed errors.
- Property-based tests + model checker for invariants; thread-safety contract.
- Config validation and structured telemetry interfaces (no heavy deps).

**Exit criteria:** reference implementation passes ≥ 90% coverage; all
invariants property-tested; API freeze for v0.1.

### Phase 2 — CUDA core and transfer engine (Weeks 4–6)

- C++/CUDA extension build (scikit-build-core), CPU-only fallback stub.
- Slab allocators for GPU/pinned host memory, alignment, NUMA policy.
- Async transfer scheduler with streams/events, batching, bounded queues,
  cancellation, retries, error mapping.
- CUDA unit tests on self-hosted runner; ASan/UBSan CI job.

**Exit criteria:** correct host↔device block round-trips under stress; no leaks
in 1-hour soak; transfer bandwidth ≥ 80% peak for large blocks.

### Phase 3 — Performance and policy (Weeks 7–8)

- Benchmark harness + baseline results on target GPU(s).
- LRU, SLRU, prefix-aware/shared-prefix caching (copy-on-write), admission and
  promotion tuning.
- Prefetching and overlap validation with Nsight traces.
- Publish `docs/benchmarks.md` with methodology.

**Exit criteria:** meet G1/G2 on reference workloads or document gaps with
mitigation plan; benchmark regression job in CI.

### Phase 4 — Runtime adapter and beta (Weeks 9–10)

- Reference adapter for a paged-attention runtime; end-to-end tiny-model demo.
- Optional CPU-tier compression/quantization (opt-in, correctness tests).
- Packaging: CPU + CUDA wheels, containers, SBOM, release workflow.
- Public beta (`v0.5.0`) with docs and migration notes.

**Exit criteria:** external user can install a wheel, run the demo, and read
metrics; adapter passes end-to-end correctness tests.

### Phase 5 — Production hardening (Weeks 11–13)

- Chaos/fault-injection suite, 24h soak, multi-tenant isolation tests, fuzzing.
- Observability completion: Prometheus/OpenTelemetry integration, dashboard
  JSON, alert rules, runbook and incident procedures.
- Security review against threat model, dependency/license audit, signed
  artifacts, branch protection and release checklist.
- SLO verification on target hardware; capacity-planning calculator.

**Exit criteria:** all production-readiness gates in §16 pass; `v1.0.0-rc1`
tagged.

### Phase 6 — Post-1.0 evolution (ongoing)

- Multi-GPU/NVLink-aware placement, NVMe/remote tier via io_uring/RDMA,
  distributed KV exchange, additional runtime adapters, aarch64 support,
  long-term support/versioning policy.

---

## 15. Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| No reliable GPU CI hardware | High | High | Reproducible CPU reference; nightly/self-hosted runner; cloud GPU budget; gate CUDA merges on manual evidence until runner exists |
| Transfer overhead erases gains | Medium | High | Overlap design, batching, prefetch; benchmark gates from Phase 3; document when CPU tier is not worthwhile |
| Single-maintainer bus factor | High | Medium | Docs, ADRs, automation, runbooks, reproducible builds |
| CUDA/runtime version drift | High | Medium | Pinned primary versions, version matrix, container images, compatibility docs |
| Memory safety bugs in C++/CUDA | Medium | High | RAII, sanitizers, fuzzing, small unsafe surface, code review checklist |
| Scope creep (distributed/remote tier) | Medium | Medium | Non-goals list; Phase 6 gate |
| Block format becomes public contract too early | Medium | Medium | Mark v0 APIs experimental; freeze at v1 |

---

## 16. Production-readiness checklist (v1.0 gates)

**Correctness**
- [ ] Unit + property tests green; ≥ 90% core coverage.
- [ ] CUDA tests green on runner; stress, 24h soak, and chaos suites pass.
- [ ] No known P0/P1 correctness bug; fuzzing clean for 72h.

**Performance**
- [ ] Benchmarks reproducible from `docs/benchmarks.md`.
- [ ] SLOs G1/G2 met on at least one documented GPU configuration.
- [ ] Regression gate active in CI.

**Reliability & operations**
- [ ] Bounded queues/pools verified; OOM and device-lost behavior documented.
- [ ] Health endpoint/API, metrics, traces, dashboards, alerts, and runbook.
- [ ] Capacity-planning guidance and tuning table.

**Security**
- [ ] Threat model reviewed; tenant-isolation tests pass; zeroization test.
- [ ] Secret scanning, dependency audit, SBOM, and signed release artifacts.
- [ ] Private vulnerability reporting enabled; security policy current.

**Packaging & release**
- [ ] Versioned wheels (CPU + CUDA), containers, and sdist build reproducibly.
- [ ] Changelog, migration notes, API docs, license audit complete.
- [ ] Tag-driven release workflow produces artifacts and notes.

**Governance**
- [ ] `main` protected, CODEOWNERS enforced, sole contributor `ARtoRiAs10`.
- [ ] Support and deprecation policy documented.

---

## 17. Immediate next steps (first 2 weeks)

1. Harden repository settings and enable security features (branch protection,
   secret scanning, Dependabot alerts, private vulnerability reporting).
2. Expand the reference manager with quotas, promotion/demotion, typed errors,
   and property-based invariant tests.
3. Write the ADRs for block format, handle semantics, and transfer scheduling.
4. Measure host↔device copy bandwidth on available hardware (or document the
   absence of GPU) and finalize baseline SLO numbers.
5. Move from reference-only tasks to Phase 2 CUDA project scaffolding.

---

## 18. Definition of Done (per change)

A change is complete when: implementation + tests pass CI, public API is
documented, observability/metrics are updated where relevant, ADR is added or
updated for architectural choices, changelog entry exists for user-visible
changes, and no secrets or non-`ARtoRiAs10` commit metadata are introduced.
