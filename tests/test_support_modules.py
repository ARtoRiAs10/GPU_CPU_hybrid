"""Tests for policies, prefix helpers, metrics, and config validation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hybrid_kv import (
    BlockHandle,
    BlockKey,
    ConfigurationError,
    LRUPolicy,
    MetricsRegistry,
    PrefixIndex,
    SLRUPolicy,
    StoreConfig,
    Tier,
    make_policy,
    prefix_block_keys,
    prefix_hash,
)


def block(key_id: int, last: int, accesses: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        key=BlockKey("t", key_id),
        last_accessed=last,
        access_count=accesses,
        pin_count=0,
    )


def test_lru_selects_oldest() -> None:
    policy = LRUPolicy()
    candidates = [block(1, 10), block(2, 5), block(3, 20)]
    assert policy.select_victim(candidates).key.block_id == 2  # type: ignore[union-attr]
    assert policy.select_victim([]) is None


def test_slru_prefers_probation_over_protected() -> None:
    policy = SLRUPolicy()
    protected = block(1, 1, accesses=3)
    probation = block(2, 2, accesses=1)
    assert policy.select_victim([protected, probation]).key.block_id == 2  # type: ignore[union-attr]
    assert policy.select_victim([protected]).key.block_id == 1  # type: ignore[union-attr]


def test_make_policy_and_unknown() -> None:
    assert isinstance(make_policy("lru"), LRUPolicy)
    assert isinstance(make_policy("slru"), SLRUPolicy)
    with pytest.raises(KeyError, match="unknown policy"):
        make_policy("lfu")


def test_prefix_hashing_is_deterministic_and_tenant_scoped() -> None:
    tokens = list(range(1, 20))
    assert prefix_hash(tokens, tenant="a") == prefix_hash(tokens, tenant="a")
    assert prefix_hash(tokens, tenant="a") != prefix_hash(tokens, tenant="b")
    keys_a = prefix_block_keys(tokens, block_size_tokens=8, tenant="a")
    keys_b = prefix_block_keys(tokens, block_size_tokens=8, tenant="b")
    assert len(keys_a) == 3
    assert keys_a[0] == prefix_block_keys(tokens[:8], block_size_tokens=8, tenant="a")[0]
    assert keys_a != keys_b
    with pytest.raises(ValueError, match="block_size_tokens"):
        prefix_block_keys(tokens, block_size_tokens=0)


def test_prefix_index_lru_eviction_and_forget() -> None:
    index = PrefixIndex(max_entries=2)
    handle = BlockHandle(BlockKey("t", 1), 1)
    index.record("a", handle)
    index.record("b", handle)
    assert index.lookup("a") == handle
    index.record("c", handle)
    assert index.lookup("b") is None
    assert len(index) == 2
    assert index.forget("a") is True
    assert index.forget("a") is False
    index.record("d", handle)
    assert index.forget_key(handle.key) == 2
    assert len(index) == 0
    with pytest.raises(ValueError, match="max_entries"):
        PrefixIndex(0)


def test_metrics_registry_render() -> None:
    registry = MetricsRegistry()
    counter = registry.counter("requests_total", "Requests")
    gauge = registry.gauge("blocks", "Blocks")
    histogram = registry.histogram("latency_seconds", "Latency", buckets=(0.1, 1.0))
    counter.inc(2, tier="gpu")
    gauge.set(3, tier="cpu")
    histogram.observe(0.05, op="read")
    histogram.observe(0.5, op="read")
    histogram.observe(2.0, op="read")
    rendered = registry.render_prometheus()
    assert 'requests_total{tier="gpu"} 2' in rendered
    assert 'blocks{tier="cpu"} 3' in rendered
    assert 'latency_seconds_bucket{le="0.1",op="read"} 1' in rendered
    assert 'latency_seconds_bucket{le="1",op="read"} 2' in rendered
    assert 'latency_seconds_bucket{le="+Inf",op="read"} 3' in rendered
    assert 'latency_seconds_count{op="read"} 3' in rendered
    assert histogram.count(op="read") == 3
    assert histogram.total(op="read") == pytest.approx(2.55)
    with pytest.raises(ValueError, match="non-negative"):
        counter.inc(-1)


def test_metric_label_escaping() -> None:
    registry = MetricsRegistry()
    counter = registry.counter("escaped_total", "Escaped")
    counter.inc(1, path='a"b\\c\nd')
    rendered = registry.render_prometheus()
    assert 'path="a\\"b\\\\c\\nd"' in rendered


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"block_size_bytes": 0}, "block_size_bytes"),
        ({"gpu_bytes": -1}, "non-negative"),
        ({"gpu_bytes": 0, "cpu_bytes": 0, "nvme_bytes": 0}, "at least one tier"),
        ({"policy": "lfu"}, "policy"),
        ({"quotas": {"t": -1}}, "quota"),
        ({"max_workers": 0}, "max_workers"),
        ({"max_queue": 0}, "max_queue"),
        ({"max_retries": -1}, "max_retries"),
        ({"retry_delay_seconds": -1}, "retry_delay_seconds"),
        ({"nvme_bytes": 1024, "nvme_dir": None}, "nvme_dir"),
    ],
)
def test_store_config_validation(overrides: dict[str, object], message: str) -> None:
    params: dict[str, object] = {
        "gpu_bytes": 1024,
        "cpu_bytes": 0,
        "nvme_bytes": 0,
        "block_size_bytes": 1024,
        "nvme_dir": None,
    }
    params.update(overrides)
    with pytest.raises(ConfigurationError, match=message):
        StoreConfig(**params)  # type: ignore[arg-type]


def test_store_config_capacities_and_nvme_dir(tmp_path: Path) -> None:
    cfg = StoreConfig(
        gpu_bytes=10,
        cpu_bytes=20,
        nvme_bytes=30,
        block_size_bytes=4,
        nvme_dir=tmp_path,
    )
    assert cfg.capacities[Tier.GPU] == 10
    assert cfg.capacities[Tier.CPU] == 20
    assert cfg.capacities[Tier.NVME] == 30
