#!/usr/bin/env python3
"""CLI wrapper for the hybrid KV block-store benchmark harness.

Examples:
    python benchmarks/bench.py --quick
    python benchmarks/bench.py --workload zipf --ops 20000 --json
    python benchmarks/bench.py --workload prefix --policy slru
"""

from __future__ import annotations

import argparse
import json

from hybrid_kv.bench import BenchmarkConfig, format_result, run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the hybrid KV block store")
    parser.add_argument("--gpu-blocks", type=int, default=32)
    parser.add_argument("--cpu-blocks", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=4096)
    parser.add_argument("--keys", type=int, default=512)
    parser.add_argument("--ops", type=int, default=5000)
    parser.add_argument("--workload", choices=["uniform", "zipf", "prefix"], default="uniform")
    parser.add_argument("--policy", choices=["lru", "slru"], default="lru")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--quick", action="store_true", help="small smoke benchmark")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.gpu_blocks, args.cpu_blocks, args.keys, args.ops = 8, 16, 64, 256
    cfg = BenchmarkConfig(
        gpu_blocks=args.gpu_blocks,
        cpu_blocks=args.cpu_blocks,
        block_size_bytes=args.block_size,
        keys=args.keys,
        ops=args.ops,
        workload=args.workload,
        policy=args.policy,
        seed=args.seed,
    )
    result = run_benchmark(cfg)
    print(json.dumps(result, indent=2, sort_keys=True) if args.json else format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
