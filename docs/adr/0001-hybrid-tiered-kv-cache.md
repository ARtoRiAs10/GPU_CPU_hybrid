# ADR 0001: Hybrid tiered KV-cache with a fixed-block model

- **Status:** accepted
- **Date:** 2026-12-19
- **Deciders:** ARtoRiAs10

## Context

KV cache for long-context / high-concurrency inference exceeds GPU HBM. Copying
blocks between host and device can recover capacity but introduces latency and
memory-safety hazards. We need an initial architecture that is testable without
a GPU and maps cleanly onto paged-attention runtimes.

## Decision

1. Model KV cache as fixed-size blocks with a `BlockTable` keyed by
   `(tenant, block_id)` and generation-safe handles.
2. Tier blocks across GPU (hot), pinned CPU (warm), and optional NVMe/remote
   (cold, later).
3. Keep policy decisions (eviction/promotion) separate from transfer execution
   so policies are unit-testable and the transfer engine can be replaced.
4. Ship a pure-Python reference implementation first; add a C++/CUDA core
   behind the same contracts after the state machine and error taxonomy are
   property-tested.
5. Use dedicated asynchronous transfer streams with bounded queues and
   backpressure; never block metadata operations on DMA.

## Consequences

- CPU-only CI can test all state-machine and policy logic; CUDA tests focus on
  memory and transfer correctness.
- Fixed block size simplifies accounting and DMA alignment; variable-size blocks
  would require a future ADR.
- The runtime adapter must translate its paged block IDs to manager handles.

## Alternatives considered

- **Single GPU tier with recompute:** avoids transfers but wastes compute and
  cannot meet long-context capacity goals.
- **Host-only KV store with synchronous copies:** simpler but serializes copy
  latency into the request path and fails p99 goals.
- **Variable-size blocks from day one:** higher flexibility, much harder
  allocator/transfer correctness before product fit is validated.
