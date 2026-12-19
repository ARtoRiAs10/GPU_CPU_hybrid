# Architecture

**Status:** draft for v0.1. See ADRs under `docs/adr/` for decisions.

## 1. Scope

`GPU_CPU_hybrid` is a library that owns KV-cache blocks across memory tiers. It
does not schedule requests or run attention kernels; an inference runtime calls
the manager to allocate, store, fetch, pin, and release blocks.

## 2. Tiers

| Tier | Backing memory | Typical role | Notes |
|---|---|---|---|
| `gpu` | CUDA device memory slab | Hot active blocks | Lowest latency; scarce |
| `cpu` | Pinned host memory (`cudaHostAlloc`) | Warm overflow/prefix cache | NUMA-local preferred; zeroized |
| `nvme` | Local SSD via `io_uring` (Phase 6) | Cold capacity | Async, optional |
| `remote` | RDMA/object store (Phase 6) | Shared/distributed | Out of scope for v1 |

All tiers use the same fixed `block_size_bytes` so transfers and accounting are
uniform. A future variable-size block format requires an ADR.

## 3. Data model

```text
BlockKey      = (tenant: str, block_id: int)
BlockHandle   = (tenant, block_id, generation)
BlockState    = FREE | RESERVED | READY | PINNED | TRANSFER_QUEUED | IN_FLIGHT | POISONED
BlockRecord   = key, generation, tier, state, refcount, pin_count,
                size_bytes, last_accessed_ns, checksum(optional)
```

Invariants:

1. **Single residency.** A block is resident in exactly one tier, except during
   a transfer where the source is authoritative until the destination completes.
2. **No eviction of pinned blocks.** `pin_count > 0` blocks are uneligible.
3. **Generation safety.** Handles include a generation; stale handles fail with
   `InvalidHandleError` and never mutate state.
4. **Tenant isolation.** Lookup and eviction are tenant-scoped; a tenant quota
   exhaustion cannot evict another tenant's blocks.
5. **Write completion.** A block becomes readable only after its write event
   completes; readers wait on the block's readiness event/state.
6. **Quota accounting.** Every allocated byte is charged to its tenant and tier
   atomically.

## 4. Components and contracts

### 4.1 TieredBlockManager (Python/C++ façade)

- Owns the block table, policies, and memory pools.
- Public operations: `allocate`, `insert`, `get`, `pin`, `unpin`, `release`,
  `promote`, `demote`, `stats`, `close`.
- Thread-safety: the reference Python implementation is single-threaded;
  production core uses sharded locks/fine-grained metadata locks with a
  documented happens-before for block writes. The API contract states which
  operations may run concurrently.

### 4.2 MemoryPool

- Pre-allocates a slab at startup; allocation/free are O(1) free-list ops.
- Enforces alignment (256 B minimum; 2 MB host pages for large pools).
- Tracks `used_bytes`, `free_bytes`, high-water mark, fragmentation estimate.
- Zeroization on release when enabled (required for multi-tenant servers).
- Returns typed allocation errors; never throws across C ABI boundaries.

### 4.3 PolicyEngine

- v0.1: LRU eviction using a monotonic access clock.
- Next: SLRU (protected/probation segments), prefix-aware sharing with
  copy-on-write, admission control, and per-tenant weighted eviction.
- Pure decision function: it selects victim blocks; the manager and transfer
  scheduler perform state changes. This makes policies unit-testable.

### 4.4 TransferScheduler

- Input: transfer requests `(src_tier, dst_tier, block, direction)`.
- Maintains bounded queues; returns backpressure signals to callers.
- Uses dedicated CUDA streams and events; batches adjacent transfers when
  possible; records completion and error status.
- Ensures a block is not source and destination of conflicting transfers
  simultaneously (per-block sequencing).
- Retry policy: bounded retries for transient errors; poison block after
  repeated failure and surface an error.

### 4.5 Telemetry

- Counter/gauge/histogram interfaces independent of backend.
- Default implementation is a no-op; Prometheus/OpenTelemetry adapters live in
  optional modules to keep the core dependency-light.

## 5. Request flow (decode with CPU-resident block)

1. Runtime calls `get(handle, promote=True)`.
2. Manager updates recency; sees block is in `cpu` tier.
3. If caller waits synchronously, scheduler enqueues GPU copy, returns a future
   or waits on event; if async mode, returns a pending handle.
4. On completion, block table atomically marks `gpu` resident and evicts an
   unpinned GPU victim via `PolicyEngine` if needed (demoting to CPU or freeing).
5. Runtime reads block on its compute stream after waiting on the returned
   event; `pin` protects lifetime until compute finishes.

Failure at any step leaves the block either in its original resident tier or
`POISONED`; partial data is never marked `READY`.

## 6. Threading and concurrency model

- Reference Python: explicit locks not required; documented single-thread use.
- Core: metadata operations take short locks; DMA happens outside locks; block
  state transitions use generation checks.
- Callbacks from CUDA completion are executed on a dedicated completion thread
  and must not call blocked manager methods (documented).
- Shutdown drains queues, waits for in-flight events with timeout, then frees
  pools; `close()` is idempotent.

## 7. Error taxonomy

| Exception/Code | Meaning |
|---|---|
| `InvalidHandleError` | Unknown key, wrong tenant, or stale generation |
| `OutOfMemoryError` | No tier has evictable capacity after retries |
| `BlockPinnedError` | Operation incompatible with an active pin |
| `QuotaExceededError` | Tenant quota would be exceeded |
| `BackpressureError` / `Busy` | Bounded queue full; caller should retry |
| `TransferError` | CUDA/IO failure after retries; block poisoned |
| `ConfigurationError` | Invalid capacity/block size/policy at startup |
| `DeviceLostError` | CUDA context unusable; manager must be reinitialized |

## 8. Deployment view

- Embedded library in the inference process (preferred; zero-copy access to
  runtime tensors).
- Optional thin sidecar for diagnostics/metrics in non-embedded deployments.
- No network service dependency in v1.

## 9. Open questions (tracked as ADRs)

- Block format for multi-layer/multi-head KV tensors (contiguous vs per-layer).
- Copy granularity and whether to support variable-size blocks.
- Whether CPU tier should use compression by default (opt-in vs auto).
- Multi-GPU block placement and peer-to-peer copies.
