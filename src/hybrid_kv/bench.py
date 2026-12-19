"""Reproducible benchmark harness for the tiered KV block store."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

from hybrid_kv.block_manager import BlockKey, Tier
from hybrid_kv.config import StoreConfig
from hybrid_kv.store import KVBlockStore

WORKLOADS = ("uniform", "zipf", "prefix")


@dataclass(frozen=True)
class BenchmarkConfig:
    """Parameters for one benchmark run."""

    gpu_blocks: int = 32
    cpu_blocks: int = 128
    block_size_bytes: int = 4096
    keys: int = 512
    ops: int = 5000
    workload: str = "uniform"
    policy: str = "lru"
    seed: int = 1337
    zipf_alpha: float = 1.2
    prefix_hot_fraction: float = 0.2
    prefix_hot_probability: float = 0.8

    def __post_init__(self) -> None:
        if self.gpu_blocks <= 0 or self.cpu_blocks <= 0:
            raise ValueError("gpu_blocks and cpu_blocks must be positive")
        if self.block_size_bytes <= 0:
            raise ValueError("block_size_bytes must be positive")
        if self.keys <= 0 or self.ops <= 0:
            raise ValueError("keys and ops must be positive")
        if self.workload not in WORKLOADS:
            raise ValueError(f"workload must be one of {WORKLOADS}")


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, math.ceil(fraction * len(sorted_values)) - 1))
    return sorted_values[index]


def _make_payload(block_id: int, size: int) -> bytes:
    seed = (block_id * 2654435761) & 0xFFFFFFFF
    repeat = (seed.to_bytes(4, "little") * ((size // 4) + 1))[:size]
    return repeat


class _KeySampler:
    def __init__(self, cfg: BenchmarkConfig, rng: random.Random) -> None:
        self._cfg = cfg
        self._rng = rng
        self._weights: list[float] | None = None
        if cfg.workload == "zipf":
            weights = [1.0 / ((i + 1) ** cfg.zipf_alpha) for i in range(cfg.keys)]
            total = sum(weights)
            self._weights = [w / total for w in weights]
        self._hot_count = max(1, int(cfg.keys * cfg.prefix_hot_fraction))

    def sample(self) -> int:
        cfg = self._cfg
        if cfg.workload == "uniform":
            return self._rng.randrange(cfg.keys)
        if cfg.workload == "zipf":
            assert self._weights is not None
            return self._rng.choices(range(cfg.keys), weights=self._weights, k=1)[0]
        if self._rng.random() < cfg.prefix_hot_probability:
            return self._rng.randrange(self._hot_count)
        return self._rng.randrange(cfg.keys)


def run_benchmark(cfg: BenchmarkConfig) -> dict[str, Any]:
    """Execute one benchmark and return a JSON-serializable result."""
    rng = random.Random(cfg.seed)
    store_config = StoreConfig(
        gpu_bytes=cfg.gpu_blocks * cfg.block_size_bytes,
        cpu_bytes=cfg.cpu_blocks * cfg.block_size_bytes,
        nvme_bytes=0,
        block_size_bytes=cfg.block_size_bytes,
        policy=cfg.policy,
        zeroize=True,
        max_workers=2,
        max_queue=128,
    )
    store = KVBlockStore(store_config)
    payloads = {i: _make_payload(i, cfg.block_size_bytes) for i in range(cfg.keys)}
    keys = {i: BlockKey(tenant="bench", block_id=i) for i in range(cfg.keys)}
    sampler = _KeySampler(cfg, rng)
    latencies_ns: list[float] = []
    hits = 0
    misses = 0
    started = time.perf_counter()
    try:
        # Warm the tiers with the full key space; capacity may force demotions.
        for i in range(cfg.keys):
            if keys[i] in store:
                store.delete(keys[i])
            store.put(keys[i], payloads[i], tier=Tier.GPU)
        for _ in range(cfg.ops):
            key_id = sampler.sample()
            t0 = time.perf_counter_ns()
            value = store.get(keys[key_id], promote=True)
            latencies_ns.append(float(time.perf_counter_ns() - t0))
            if value is None:
                misses += 1
            else:
                hits += 1
        elapsed = time.perf_counter() - started
        latencies_ms = sorted(ns / 1_000_000 for ns in latencies_ns)
        result: dict[str, Any] = {
            "config": asdict(cfg),
            "duration_seconds": elapsed,
            "ops": cfg.ops,
            "hits": hits,
            "misses": misses,
            "hit_ratio": hits / cfg.ops if cfg.ops else 0.0,
            "throughput_ops_per_sec": cfg.ops / elapsed if elapsed > 0 else 0.0,
            "latency_ms": {
                "mean": sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0,
                "p50": _percentile(latencies_ms, 0.50),
                "p95": _percentile(latencies_ms, 0.95),
                "p99": _percentile(latencies_ms, 0.99),
                "max": latencies_ms[-1] if latencies_ms else 0.0,
            },
            "tiers": store.stats()["tiers"],
            "metrics": store.metrics_snapshot(),
            "simulated_gpu": True,
        }
    finally:
        store.close()
    return result


def format_result(result: dict[str, Any]) -> str:
    """Render a compact human-readable benchmark summary."""
    lat = result["latency_ms"]
    cfg = result["config"]
    lines = [
        f"workload={cfg['workload']} policy={cfg['policy']} ops={result['ops']} keys={cfg['keys']}",
        f"hit_ratio={result['hit_ratio']:.3f} hits={result['hits']} misses={result['misses']}",
        (
            f"throughput={result['throughput_ops_per_sec']:.0f} ops/s "
            f"duration={result['duration_seconds']:.3f}s"
        ),
        (
            f"latency_ms mean={lat['mean']:.4f} p50={lat['p50']:.4f} "
            f"p95={lat['p95']:.4f} p99={lat['p99']:.4f} max={lat['max']:.4f}"
        ),
        f"metrics={json.dumps(result['metrics'], sort_keys=True)}",
    ]
    return "\n".join(lines)
