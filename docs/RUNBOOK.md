# Operations Runbook

**Owner:** ARtoRiAs10
**Applies to:** `hybrid-kv` 0.2.x

## 1. Health checks

`store.health()` (or `GET /healthz`) returns:

```json
{
  "ready": true,
  "status": "ok",
  "checks": {
    "nvme_configured": true,
    "pending_async": 0,
    "total_blocks": 12,
    "full_tiers": ["gpu"]
  },
  "reasons": []
}
```

- `ready: false` means the store is closed or cannot serve; return HTTP 503.
- `full_tiers` is informational when the store can still demote/evict.
- A tier being full is normal; saturation becomes an error only when all blocks
  are pinned (`OutOfMemoryError` on insert/promote).

## 2. Metrics and alerts

Scrape `GET /metrics` (Prometheus text format) or call
`store.metrics_prometheus()`.

Key series:

| Metric | Meaning | Suggested alert |
|---|---|---|
| `hybrid_kv_tier_used_bytes{tier}` | used bytes per tier | > 90% sustained while pinned |
| `hybrid_kv_blocks{tier}` | resident block count | drop to 0 unexpectedly |
| `hybrid_kv_hits_total{tier}` / `misses_total` | hit/miss counters | hit ratio collapse vs baseline |
| `hybrid_kv_evictions_total{tier,reason}` | evictions by reason (evict/release/delete/corruption/close) | `reason="corruption"` > 0 |
| `hybrid_kv_transfers_total{src,dst,result}` | transfer outcomes | `result="error"` rate > 0 |
| `hybrid_kv_transfer_latency_seconds` | transfer latency histogram | p99 > SLO |
| `hybrid_kv_queue_depth{queue="async"}` | pending async operations | sustained at capacity |
| `hybrid_kv_backpressure_total` | rejected async submissions | > 0 sustained |
| `hybrid_kv_errors_total{error}` | typed error counts | any spike |

## 3. Common incidents

### Transfer queue full / backpressure

**Symptom:** `BackpressureError`, `hybrid_kv_backpressure_total` increasing.

**Actions:**
1. Reduce caller concurrency or batch size.
2. Increase `StoreConfig.max_workers` and `max_queue` within memory limits.
3. Check NVMe latency and disk space if the NVMe tier is configured.
4. Verify no tier is starved of evictable (unpinned) blocks.

### OutOfMemoryError on insert/promote

**Symptom:** `OutOfMemoryError: no tier has evictable capacity...`

**Actions:**
1. Inspect `stats()["pinned_blocks"]` and per-tenant usage.
2. Check for a caller that forgot to `unpin`/`release` blocks.
3. Confirm quotas and tier capacities in configuration.
4. Increase CPU/NVMe capacity or reduce concurrency.

### CorruptionError on read

**Symptom:** `CorruptionError: checksum mismatch...`

**Actions:**
1. The affected block is automatically removed and counted under
   `reason="corruption"`.
2. Inspect the NVMe filesystem/device health (`dmesg`, SMART).
3. If corruption recurs, disable or replace the NVMe tier and re-run the
   workload; data is a cache and can be recomputed by the caller.

### NVMe write/read failure

**Symptom:** `TransferError` with `failed to write/read NVMe block`.

**Actions:**
1. Check disk space, permissions, and mount health for `nvme_dir`.
2. Verify `nvme_dir` is writable and on a local filesystem.
3. Move the store to CPU-only mode (`nvme_bytes=0`) to keep serving while
   repairing storage.

### Store closed

**Symptom:** `HybridKVError: store is closed`.

**Actions:**
1. Recreate `KVBlockStore` from configuration.
2. Ensure `close()` is only called during shutdown; it drains async work,
   zeroizes/removes payloads, and is idempotent.

## 4. Configuration checklist

- `block_size_bytes` matches the runtime's KV block byte size exactly.
- `gpu_bytes`, `cpu_bytes`, `nvme_bytes` are multiples of `block_size_bytes`
  (remainders are wasted; capacities round down to whole blocks).
- `nvme_dir` is set if `nvme_bytes > 0`, on local storage with free space.
- `quotas` cover every tenant in multi-tenant deployments.
- `zeroize=True` (default) for multi-tenant or sensitive workloads.
- `cuda_device` only set when PyTorch+CUDA is installed and `gpu_bytes > 0`.

## 5. Capacity planning

```text
blocks = floor(tier_capacity_bytes / block_size_bytes)
max_resident_blocks = sum(blocks across tiers)
host_memory_needed ≈ cpu_bytes + metadata_overhead (~5% target)
nvme_needed ≈ nvme_bytes + filesystem headroom (20% recommended)
```

For a target oversubscription factor `K`, size CPU+NVMe tiers so:
`(gpu_capacity + cpu_capacity + nvme_capacity) / gpu_capacity >= K`, then
validate with the benchmark harness on target hardware.

## 6. Release / rollback

- Pin the package version in the host inference image.
- Rollback: redeploy the previous image and keep the same `nvme_dir` layout
  (block files are content-addressed by tenant hash + block id and ephemeral
  metadata is rebuilt at process start; v0.2 does not persist block metadata).
- After rollback, stale NVMe files are harmless but can be removed if the
  directory is dedicated to this store.

## 7. Benchmark and verification

```bash
python -m hybrid_kv demo
python benchmarks/bench.py --quick
python benchmarks/bench.py --workload zipf --ops 20000 --json
pytest -q
```

Record hardware, driver, CUDA, PyTorch, and commit SHA with any published
performance numbers.
