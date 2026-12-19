# Benchmarks

Implemented in `hybrid_kv.bench` and exposed through `benchmarks/bench.py`.

```bash
python benchmarks/bench.py --quick
python benchmarks/bench.py --workload zipf --policy slru --ops 20000 --json
python benchmarks/bench.py --workload prefix --keys 1024 --ops 20000
```

Workloads:

- `uniform` — uniform random access over the key space.
- `zipf` — skewed access (`--zipf-alpha` in `BenchmarkConfig`).
- `prefix` — hot shared-prefix subset with configurable fraction/probability.

Reported fields:

- hit ratio, hits, misses, throughput (ops/s), duration;
- API latency mean / p50 / p95 / p99 / max (ms);
- per-tier capacity/used/blocks and aggregated metric counters;
- `simulated_gpu: true` when running without a CUDA device tier.

Results are CPU/simulated-GPU unless `StoreConfig.cuda_device` is configured on
a CUDA host. Every published result should record hardware, driver, CUDA,
PyTorch, and commit SHA, and be reproducible with a single command.
