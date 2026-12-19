"""Integration tests for the real payload KVBlockStore."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from hybrid_kv import (
    BackpressureError,
    BlockKey,
    BlockPinnedError,
    CorruptionError,
    DuplicateBlockError,
    HybridKVError,
    InvalidHandleError,
    KVBlockStore,
    OutOfMemoryError,
    QuotaExceededError,
    StoreConfig,
    Tier,
    TransferScheduler,
)

B = 128


class FakeClock:
    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        self.now += 1
        return self.now


def payload(tag: int) -> bytes:
    return bytes([tag % 256]) * B


def config(tmp_path: Path, **overrides: object) -> StoreConfig:
    params: dict[str, object] = {
        "gpu_bytes": 2 * B,
        "cpu_bytes": 2 * B,
        "nvme_bytes": 2 * B,
        "block_size_bytes": B,
        "nvme_dir": tmp_path / "nvme",
    }
    params.update(overrides)
    return StoreConfig(**params)  # type: ignore[arg-type]


def store(tmp_path: Path, **overrides: object) -> KVBlockStore:
    return KVBlockStore(config(tmp_path, **overrides), clock=FakeClock())


def key(block_id: int, tenant: str = "t") -> BlockKey:
    return BlockKey(tenant=tenant, block_id=block_id)


def test_put_read_release_lifecycle(tmp_path: Path) -> None:
    s = store(tmp_path)
    try:
        handle = s.put(key(1), payload(1))
        assert key(1) in s
        assert len(s) == 1
        assert s.read(handle) == payload(1)
        assert s.read(key(1)) == payload(1)
        assert s.get(key(999)) is None
        assert s.get(key(999), default=b"x") == b"x"
        s.pin(handle)
        with pytest.raises(BlockPinnedError):
            s.release(handle)
        s.unpin(handle)
        s.release(handle)
        assert len(s) == 0
        assert handle not in s
        s.close()
    finally:
        s.close()


def test_duplicate_and_size_validation(tmp_path: Path) -> None:
    s = store(tmp_path)
    try:
        s.put(key(1), payload(1))
        with pytest.raises(DuplicateBlockError):
            s.put(key(1), payload(2))
        with pytest.raises(ValueError, match="exactly"):
            s.put(key(2), b"short")
    finally:
        s.close()


def test_quota_isolation(tmp_path: Path) -> None:
    s = store(tmp_path, quotas={"a": 2 * B, "b": B})
    try:
        s.put(key(1, "a"), payload(1))
        s.put(key(2, "a"), payload(2))
        with pytest.raises(QuotaExceededError):
            s.put(key(3, "a"), payload(3))
        s.put(key(1, "b"), payload(4))
        with pytest.raises(QuotaExceededError):
            s.put(key(2, "b"), payload(5))
        assert s.stats()["tenants"] == {"a": 2 * B, "b": B}
    finally:
        s.close()


def test_lru_demotes_and_preserves_data(tmp_path: Path) -> None:
    s = store(tmp_path)
    try:
        h1 = s.put(key(1), payload(1))
        h2 = s.put(key(2), payload(2))
        assert s.tier_of(h1) is Tier.GPU
        assert s.tier_of(h2) is Tier.GPU
        assert s.read(h1) == payload(1)  # key 2 becomes LRU
        h3 = s.put(key(3), payload(3))
        assert s.tier_of(h3) is Tier.GPU
        assert s.tier_of(h2) is Tier.CPU
        assert s.read(h2) == payload(2)
    finally:
        s.close()


def test_cascade_to_nvme_and_drop(tmp_path: Path) -> None:
    s = store(tmp_path, gpu_bytes=B, cpu_bytes=B, nvme_bytes=B)
    try:
        s.put(key(1), payload(1))
        s.put(key(2), payload(2))
        s.put(key(3), payload(3))
        assert s.tier_of(key(1)) is Tier.NVME
        assert s.tier_of(key(2)) is Tier.CPU
        assert s.tier_of(key(3)) is Tier.GPU
        # Next insert drops the LRU NVMe block (key 1).
        s.put(key(4), payload(4))
        assert key(1) not in s
        assert s.tier_of(key(2)) is Tier.NVME
        assert s.tier_of(key(3)) is Tier.CPU
        assert s.read(key(2)) == payload(2)
        assert s.read(key(3)) == payload(3)
        assert s.read(key(4)) == payload(4)
    finally:
        s.close()


def test_all_pinned_raises_oom(tmp_path: Path) -> None:
    s = store(tmp_path, gpu_bytes=B, cpu_bytes=B, nvme_bytes=0, nvme_dir=None)
    try:
        s.put(key(1), payload(1), pinned=True)
        s.put(key(2), payload(2), pinned=True)
        with pytest.raises(OutOfMemoryError):
            s.put(key(3), payload(3))
    finally:
        s.close()


def test_promote_and_demote(tmp_path: Path) -> None:
    s = store(
        tmp_path,
        gpu_bytes=B,
        cpu_bytes=3 * B,
        nvme_bytes=0,
        nvme_dir=None,
    )
    try:
        h1 = s.put(key(1), payload(1))
        s.put(key(2), payload(2))
        assert s.tier_of(h1) is Tier.CPU
        promoted = s.promote(h1, Tier.GPU)
        assert s.tier_of(promoted) is Tier.GPU
        assert s.read(promoted) == payload(1)
        demoted = s.demote(promoted, Tier.CPU)
        assert s.tier_of(demoted) is Tier.CPU
        assert s.read(demoted) == payload(1)
        # Promoting to same/hotter tier is a no-op.
        assert s.promote(demoted, Tier.CPU) == demoted
    finally:
        s.close()


def test_demote_raises_when_colder_full_and_pinned(tmp_path: Path) -> None:
    s = store(tmp_path, gpu_bytes=2 * B, cpu_bytes=B, nvme_bytes=0, nvme_dir=None)
    try:
        s.put(key(1), payload(1))
        s.put(key(2), payload(2))
        s.put(key(3), payload(3), tier=Tier.CPU, pinned=True)
        with pytest.raises(OutOfMemoryError):
            s.demote(key(1), Tier.CPU)
    finally:
        s.close()


def test_nvme_corruption_detected(tmp_path: Path) -> None:
    s = store(tmp_path, gpu_bytes=B, cpu_bytes=0, nvme_bytes=B)
    try:
        s.put(key(1), payload(1))
        s.put(key(2), payload(2))  # demotes key 1 to NVMe
        path = s._nvme_path(key(1))
        assert path.exists()
        path.write_bytes(b"x" * B)
        with pytest.raises(CorruptionError):
            s.read(key(1))
        assert key(1) not in s
        assert "CorruptionError" in s.metrics_prometheus()
        # Directory is cleaned up when its last file is removed.
        assert not path.parent.exists()
    finally:
        s.close()


def test_release_zeroizes_and_removes_files(tmp_path: Path) -> None:
    s = store(tmp_path, gpu_bytes=0, cpu_bytes=0, nvme_bytes=B)
    try:
        h = s.put(key(1), payload(9))
        path = s._nvme_path(key(1))
        assert path.exists()
        s.release(h)
        assert not path.exists()
        assert not path.parent.exists()
    finally:
        s.close()


def test_async_operations_and_flush(tmp_path: Path) -> None:
    s = store(tmp_path)
    try:
        future = s.put_async(key(1), payload(1))
        handle = future.result(timeout=5)
        assert s.get_async(handle).result(timeout=5) == payload(1)
        assert s.flush(timeout=5) is True
        assert s.stats()["pending_async"] == 0
    finally:
        s.close()


def test_backpressure_when_queue_full() -> None:
    scheduler = TransferScheduler(max_workers=1, max_queue=1)
    gate = threading.Event()
    started = threading.Event()

    def slow() -> int:
        started.set()
        gate.wait(timeout=5)
        return 1

    try:
        first = scheduler.submit(slow)
        assert started.wait(timeout=2)
        with pytest.raises(BackpressureError):
            scheduler.submit(slow)
        gate.set()
        assert first.result(timeout=5) == 1
    finally:
        gate.set()
        scheduler.shutdown(wait=True)


def test_scheduler_retries_and_flush_timeout() -> None:
    scheduler = TransferScheduler(max_workers=2, max_queue=4)
    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient")
        return "ok"

    try:
        assert scheduler.submit(flaky, retries=2).result(timeout=5) == "ok"
        assert attempts["n"] == 3
        assert scheduler.flush(timeout=1) is True
    finally:
        scheduler.shutdown(wait=True)


def test_concurrent_puts_and_reads(tmp_path: Path) -> None:
    s = store(
        tmp_path,
        gpu_bytes=64 * B,
        cpu_bytes=0,
        nvme_bytes=0,
        nvme_dir=None,
    )
    errors: list[Exception] = []

    def worker(tag: int) -> None:
        try:
            for i in range(10):
                k = key(tag * 100 + i)
                h = s.put(k, payload(tag * 100 + i))
                assert s.read(h) == payload(tag * 100 + i)
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        assert not errors
        assert s.flush(timeout=5)
        assert len(s) == 40
    finally:
        s.close()


def test_stats_health_metrics_and_close(tmp_path: Path) -> None:
    s = store(tmp_path)
    try:
        handle = s.put(key(1), payload(1), pinned=True)
        assert s.tier_of(handle) is Tier.GPU
        stats = s.stats()
        assert stats["total_blocks"] == 1
        assert stats["pinned_blocks"] == 1
        assert stats["tiers"]["gpu"]["used_bytes"] == B  # type: ignore[index]
        health = s.health()
        assert health["ready"] is True
        assert health["status"] == "ok"
        rendered = s.metrics_prometheus()
        assert "hybrid_kv_tier_used_bytes" in rendered
        assert 'tier="gpu"' in rendered
        assert s.metrics_prometheus().endswith("\n")
    finally:
        s.close()
    health = s.health()
    assert health["ready"] is False
    assert health["status"] == "closed"
    with pytest.raises(HybridKVError):
        s.put(key(2), payload(2))
    s.close()  # idempotent


def test_stale_generation_handle_rejected(tmp_path: Path) -> None:
    s = store(tmp_path)
    try:
        old = s.put(key(1), payload(1))
        s.release(old)
        new = s.put(key(1), payload(2))
        assert new.generation != old.generation
        with pytest.raises(InvalidHandleError):
            s.read(old)
        assert s.read(new) == payload(2)
    finally:
        s.close()


def test_slru_policy_and_tenant_isolation(tmp_path: Path) -> None:
    s = store(tmp_path, policy="slru", gpu_bytes=2 * B, cpu_bytes=2 * B)
    try:
        h1 = s.put(key(1), payload(1))
        h2 = s.put(key(2), payload(2))
        s.read(h1)  # h1 access_count == 1; read again makes it protected
        s.read(h1)
        s.put(key(3), payload(3))
        # h1 was accessed twice, so h2 is the SLRU probation victim.
        assert s.tier_of(h2) is Tier.CPU
        assert s.tier_of(h1) is Tier.GPU
        assert s.read(h1) == payload(1)
    finally:
        s.close()
