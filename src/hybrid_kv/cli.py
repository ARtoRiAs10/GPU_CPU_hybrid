"""Command-line interface for the hybrid KV block store."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from hybrid_kv import __version__
from hybrid_kv.bench import BenchmarkConfig, format_result, run_benchmark
from hybrid_kv.block_manager import BlockKey
from hybrid_kv.config import StoreConfig
from hybrid_kv.server import make_server
from hybrid_kv.store import KVBlockStore


def _demo(args: argparse.Namespace) -> int:
    block_size = args.block_size
    with tempfile.TemporaryDirectory(prefix="hybrid-kv-demo-") as tmp:
        config = StoreConfig(
            gpu_bytes=args.gpu_blocks * block_size,
            cpu_bytes=args.cpu_blocks * block_size,
            nvme_bytes=args.nvme_blocks * block_size,
            block_size_bytes=block_size,
            policy=args.policy,
            nvme_dir=Path(tmp) / "nvme" if args.nvme_blocks > 0 else None,
        )
        store = KVBlockStore(config)
        try:
            handles = []
            for i in range(args.blocks):
                data = bytes([i % 256]) * block_size
                handles.append(store.put(BlockKey("demo", i), data))
            reads = 0
            for handle in handles:
                if store.get(handle, promote=True) is not None:
                    reads += 1
            print(
                json.dumps(
                    {
                        "reads": reads,
                        "stats": store.stats(),
                        "health": store.health(),
                        "metrics": store.metrics_snapshot(),
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
        finally:
            store.close()
    return 0


def _bench(args: argparse.Namespace) -> int:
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
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_result(result))
    return 0


def _serve(args: argparse.Namespace) -> int:
    block_size = args.block_size
    config = StoreConfig(
        gpu_bytes=args.gpu_blocks * block_size,
        cpu_bytes=args.cpu_blocks * block_size,
        block_size_bytes=block_size,
    )
    store = KVBlockStore(config)
    server = make_server(store, host=args.host, port=args.port)
    host, port = server.server_address[:2]
    print(f"serving health/metrics on http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        store.close()
    return 0


def _info(_args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {
        "version": __version__,
        "cuda_available": False,
        "python": sys.version.split()[0],
    }
    try:
        import torch

        payload["torch_version"] = torch.__version__
        payload["cuda_available"] = bool(torch.cuda.is_available())
    except ImportError:
        payload["torch_version"] = None
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hybrid-kv", description="Hybrid GPU/CPU KV-cache tools")
    parser.add_argument("--version", action="version", version=f"hybrid-kv {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run an in-memory end-to-end demo")
    demo.add_argument("--blocks", type=int, default=24)
    demo.add_argument("--gpu-blocks", type=int, default=4)
    demo.add_argument("--cpu-blocks", type=int, default=8)
    demo.add_argument("--nvme-blocks", type=int, default=4)
    demo.add_argument("--block-size", type=int, default=1024)
    demo.add_argument("--policy", choices=["lru", "slru"], default="lru")
    demo.set_defaults(func=_demo)

    bench = sub.add_parser("bench", help="run the benchmark harness")
    bench.add_argument("--gpu-blocks", type=int, default=32)
    bench.add_argument("--cpu-blocks", type=int, default=128)
    bench.add_argument("--block-size", type=int, default=4096)
    bench.add_argument("--keys", type=int, default=512)
    bench.add_argument("--ops", type=int, default=5000)
    bench.add_argument("--workload", choices=["uniform", "zipf", "prefix"], default="uniform")
    bench.add_argument("--policy", choices=["lru", "slru"], default="lru")
    bench.add_argument("--seed", type=int, default=1337)
    bench.add_argument("--json", action="store_true")
    bench.set_defaults(func=_bench)

    serve = sub.add_parser("serve", help="serve /healthz, /stats, and /metrics")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--gpu-blocks", type=int, default=16)
    serve.add_argument("--cpu-blocks", type=int, default=64)
    serve.add_argument("--block-size", type=int, default=4096)
    serve.set_defaults(func=_serve)

    info = sub.add_parser("info", help="show environment and version information")
    info.set_defaults(func=_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
