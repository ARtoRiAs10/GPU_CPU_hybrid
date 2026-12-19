"""Behavioral tests for the reference tiered block manager."""

from __future__ import annotations

import pytest

from hybrid_kv import (
    BlockKey,
    BlockPinnedError,
    ConfigurationError,
    DuplicateBlockError,
    InvalidHandleError,
    OutOfMemoryError,
    QuotaExceededError,
    Tier,
    TieredBlockManager,
)

BLOCK = 1024


class FakeClock:
    def __init__(self) -> None:
        self.now = 0

    def __call__(self) -> int:
        self.now += 1
        return self.now


def manager(**overrides: object) -> TieredBlockManager:
    params: dict[str, object] = {
        "capacities": {Tier.GPU: 2 * BLOCK, Tier.CPU: 4 * BLOCK, Tier.NVME: 0},
        "block_size_bytes": BLOCK,
        "clock": FakeClock(),
    }
    params.update(overrides)
    return TieredBlockManager(**params)  # type: ignore[arg-type]


def key(block_id: int, tenant: str = "t") -> BlockKey:
    return BlockKey(tenant=tenant, block_id=block_id)


def test_insert_get_and_stats() -> None:
    mgr = manager()
    block = mgr.insert(key(1))
    assert block.tier is Tier.GPU
    assert block.generation == 1
    assert mgr.get(key(1)).tier is Tier.GPU
    stats = mgr.stats()
    assert stats["total_blocks"] == 1
    assert stats["tiers"]["gpu"]["used_bytes"] == BLOCK  # type: ignore[index]
    assert stats["tiers"]["gpu"]["blocks"] == 1  # type: ignore[index]


def test_duplicate_insert_rejected() -> None:
    mgr = manager()
    mgr.insert(key(1))
    with pytest.raises(DuplicateBlockError):
        mgr.insert(key(1))


def test_unknown_key_rejected() -> None:
    mgr = manager()
    with pytest.raises(InvalidHandleError):
        mgr.get(key(99))


def test_pin_blocks_eviction_and_release() -> None:
    mgr = manager(capacities={Tier.GPU: BLOCK, Tier.CPU: 0})
    mgr.insert(key(1))
    mgr.pin(key(1))
    with pytest.raises(OutOfMemoryError):
        mgr.insert(key(2))
    with pytest.raises(BlockPinnedError):
        mgr.release(key(1))
    mgr.unpin(key(1))
    mgr.release(key(1))
    assert len(mgr) == 0
    mgr.insert(key(2))
    assert len(mgr) == 1


def test_gpu_overflow_demotes_lru_to_cpu() -> None:
    mgr = manager()
    first = mgr.insert(key(1))
    second = mgr.insert(key(2))
    assert first.tier is Tier.GPU
    assert second.tier is Tier.GPU
    mgr.get(key(1))  # key(2) is now LRU
    third = mgr.insert(key(3))
    assert third.tier is Tier.GPU
    assert mgr.get(key(1)).tier is Tier.GPU
    assert mgr.get(key(2)).tier is Tier.CPU
    assert mgr.get(key(3)).tier is Tier.GPU


def test_cascade_spills_cpu_to_nvme_and_drops_coldest() -> None:
    mgr = manager(capacities={Tier.GPU: BLOCK, Tier.CPU: BLOCK, Tier.NVME: BLOCK})
    mgr.insert(key(1))
    mgr.insert(key(2))  # 1 -> CPU
    mgr.insert(key(3))  # 1 -> NVME, 2 -> CPU
    mgr.insert(key(4))  # 1 (LRU in NVME) dropped, 2 -> NVME, 3 -> CPU
    with pytest.raises(InvalidHandleError):
        mgr.get(key(1))
    assert mgr.get(key(2)).tier is Tier.NVME
    assert mgr.get(key(3)).tier is Tier.CPU
    assert mgr.get(key(4)).tier is Tier.GPU


def test_all_tiers_pinned_raises_oom() -> None:
    mgr = manager(capacities={Tier.GPU: BLOCK, Tier.CPU: BLOCK})
    mgr.insert(key(1), pinned=True)
    mgr.insert(key(2), pinned=True)
    with pytest.raises(OutOfMemoryError):
        mgr.insert(key(3))


def test_tenant_quota_isolated() -> None:
    mgr = manager(
        capacities={Tier.GPU: 4 * BLOCK, Tier.CPU: 4 * BLOCK},
        quotas={"a": 2 * BLOCK, "b": 2 * BLOCK},
    )
    mgr.insert(key(1, tenant="a"))
    mgr.insert(key(2, tenant="a"))
    with pytest.raises(QuotaExceededError):
        mgr.insert(key(3, tenant="a"))
    mgr.insert(key(1, tenant="b"))  # other tenant still has quota
    assert mgr.stats()["tenants"] == {"a": 2 * BLOCK, "b": BLOCK}


def test_promote_and_demote_update_tiers() -> None:
    mgr = manager(capacities={Tier.GPU: BLOCK, Tier.CPU: 2 * BLOCK})
    mgr.insert(key(1))
    mgr.insert(key(2))  # 1 -> CPU
    assert mgr.get(key(1)).tier is Tier.CPU
    mgr.demote(key(2), Tier.CPU)
    assert mgr.get(key(2)).tier is Tier.CPU
    promoted = mgr.promote(key(1), Tier.GPU)
    assert promoted.tier is Tier.GPU
    assert mgr.get(key(2)).tier is Tier.CPU


def test_promote_with_pinned_gpu_tier_fails() -> None:
    mgr = manager(capacities={Tier.GPU: BLOCK, Tier.CPU: BLOCK})
    mgr.insert(key(1), tier=Tier.CPU)
    mgr.insert(key(2), pinned=True)
    with pytest.raises(OutOfMemoryError):
        mgr.promote(key(1), Tier.GPU)


def test_demote_when_cold_tier_full_and_pinned_fails() -> None:
    mgr = manager(capacities={Tier.GPU: 2 * BLOCK, Tier.CPU: BLOCK})
    mgr.insert(key(1))
    mgr.insert(key(2))
    mgr.insert(key(3), tier=Tier.CPU, pinned=True)
    with pytest.raises(OutOfMemoryError):
        mgr.demote(key(1), Tier.CPU)


def test_zeroize_flag_and_close_idempotent() -> None:
    mgr = manager(zeroize=True)
    mgr.insert(key(1))
    assert mgr.stats()["zeroize"] is True
    mgr.close()
    mgr.close()
    assert len(mgr) == 0
    with pytest.raises(ConfigurationError):
        mgr.insert(key(2))


def test_unpin_without_pin_rejected() -> None:
    mgr = manager()
    mgr.insert(key(1))
    with pytest.raises(InvalidHandleError):
        mgr.unpin(key(1))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"block_size_bytes": 0}, "block_size_bytes"),
        ({"capacities": {}}, "capacity"),
        ({"capacities": {Tier.GPU: -1}}, "non-negative"),
        ({"quotas": {"t": -1}}, "quota"),
        ({"policy": "lfu"}, "policy"),
    ],
)
def test_configuration_validation(fields: dict[str, object], message: str) -> None:
    params: dict[str, object] = {
        "capacities": {Tier.GPU: BLOCK},
        "block_size_bytes": BLOCK,
    }
    params.update(fields)
    with pytest.raises(ConfigurationError, match=message):
        TieredBlockManager(**params)  # type: ignore[arg-type]
