"""Pure-Python reference tiered KV block manager.

This module models the ownership, eviction, promotion/demotion, quota, and
pinning semantics of ``GPU_CPU_hybrid`` without touching CUDA. It is the
executable specification used by the CPU CI suite; the production C++/CUDA core
must preserve the same invariants.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from hybrid_kv.errors import (
    BlockPinnedError,
    ConfigurationError,
    DuplicateBlockError,
    InvalidHandleError,
    OutOfMemoryError,
    QuotaExceededError,
)


class Tier(StrEnum):
    """Memory tiers ordered from hottest to coldest."""

    GPU = "gpu"
    CPU = "cpu"
    NVME = "nvme"


TIER_ORDER: tuple[Tier, ...] = (Tier.GPU, Tier.CPU, Tier.NVME)


class BlockState(StrEnum):
    """Lifecycle state of a block."""

    READY = "ready"
    PINNED = "pinned"
    POISONED = "poisoned"


@dataclass(frozen=True, order=True)
class BlockKey:
    """Tenant-scoped block identifier."""

    tenant: str
    block_id: int


@dataclass(frozen=True, order=True)
class BlockHandle:
    """Generation-safe reference to a stored block."""

    key: BlockKey
    generation: int


@dataclass
class Block:
    """Metadata for one resident block."""

    key: BlockKey
    generation: int
    tier: Tier
    size_bytes: int
    state: BlockState = BlockState.READY
    refcount: int = 1
    pin_count: int = 0
    last_accessed: int = 0

    @property
    def pinned(self) -> bool:
        return self.pin_count > 0


class TieredBlockManager:
    """Reference tiered block manager with LRU eviction.

    Capacities are expressed in bytes and rounded down to whole blocks. All
    operations are single-threaded; concurrency belongs to the production core.
    """

    def __init__(
        self,
        capacities: Mapping[Tier, int],
        block_size_bytes: int,
        *,
        policy: str = "lru",
        quotas: Mapping[str, int] | None = None,
        zeroize: bool = True,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        if block_size_bytes <= 0:
            raise ConfigurationError("block_size_bytes must be positive")
        if policy != "lru":
            raise ConfigurationError(f"unsupported policy: {policy!r}")
        if not capacities:
            raise ConfigurationError("at least one tier capacity is required")

        self._block_size = block_size_bytes
        self._policy = policy
        self._zeroize = zeroize
        self._clock = clock

        self._slots: dict[Tier, int] = {}
        for tier in TIER_ORDER:
            cap = capacities.get(tier, 0)
            if cap < 0:
                raise ConfigurationError(f"capacity for {tier.value} must be non-negative")
            self._slots[tier] = cap // block_size_bytes

        self._quotas: dict[str, int] = {}
        for tenant, quota in (quotas or {}).items():
            if quota < 0:
                raise ConfigurationError(f"quota for {tenant!r} must be non-negative")
            self._quotas[tenant] = quota

        self._blocks: dict[BlockKey, Block] = {}
        self._tier_used: dict[Tier, int] = dict.fromkeys(TIER_ORDER, 0)
        self._tenant_used: dict[str, int] = {}
        self._generations: dict[BlockKey, int] = {}
        self._closed = False

    # ── public API ────────────────────────────────────────────────────────

    def insert(
        self,
        key: BlockKey,
        *,
        tier: Tier | None = None,
        pinned: bool = False,
    ) -> Block:
        """Allocate a new block, spilling/evicting lower-priority blocks as needed."""
        self._ensure_open()
        if key in self._blocks:
            raise DuplicateBlockError(f"block already exists: {key}")

        quota = self._quotas.get(key.tenant)
        if quota is not None and self._tenant_used.get(key.tenant, 0) + self._block_size > quota:
            raise QuotaExceededError(
                f"tenant {key.tenant!r} quota of {quota} bytes would be exceeded"
            )

        start = TIER_ORDER.index(tier) if tier is not None else 0
        for candidate in TIER_ORDER[start:]:
            if self._make_room(candidate, allow_drop=True):
                generation = self._generations.get(key, 0) + 1
                self._generations[key] = generation
                block = Block(
                    key=key,
                    generation=generation,
                    tier=candidate,
                    size_bytes=self._block_size,
                    refcount=1,
                    pin_count=1 if pinned else 0,
                    state=BlockState.PINNED if pinned else BlockState.READY,
                    last_accessed=self._clock(),
                )
                self._blocks[key] = block
                self._tier_used[candidate] += self._block_size
                self._tenant_used[key.tenant] = self._tenant_used.get(key.tenant, 0) + (
                    self._block_size
                )
                return block

        raise OutOfMemoryError("no tier has evictable capacity for a new block")

    def get(self, key: BlockKey, *, promote: bool = False) -> Block:
        """Fetch a block, refreshing recency and optionally promoting it to GPU."""
        self._ensure_open()
        block = self._require(key)
        block.last_accessed = self._clock()
        if promote and block.tier is not Tier.GPU:
            self.promote(key, Tier.GPU)
        return self._require(key)

    def pin(self, key: BlockKey) -> Block:
        """Protect a block from eviction until unpinned."""
        self._ensure_open()
        block = self._require(key)
        block.pin_count += 1
        block.state = BlockState.PINNED
        return block

    def unpin(self, key: BlockKey) -> Block:
        """Release one pin on a block."""
        self._ensure_open()
        block = self._require(key)
        if block.pin_count == 0:
            raise InvalidHandleError(f"block is not pinned: {key}")
        block.pin_count -= 1
        if block.pin_count == 0:
            block.state = BlockState.READY
        return block

    def release(self, key: BlockKey) -> None:
        """Drop one reference; frees the block when refcount reaches zero."""
        self._ensure_open()
        block = self._require(key)
        if block.pinned:
            raise BlockPinnedError(f"cannot release pinned block: {key}")
        block.refcount -= 1
        if block.refcount <= 0:
            self._remove(block)

    def promote(self, key: BlockKey, target: Tier = Tier.GPU) -> Block:
        """Move a block to a hotter tier, evicting/demoting as needed."""
        self._ensure_open()
        block = self._require(key)
        if TIER_ORDER.index(target) >= TIER_ORDER.index(block.tier):
            return block
        if not self._make_room(target, allow_drop=True, exclude=key):
            raise OutOfMemoryError(f"cannot make room in {target.value} for promotion")
        self._move(block, target)
        return block

    def demote(self, key: BlockKey, target: Tier) -> Block:
        """Move a block to a colder tier, raising if no room can be made."""
        self._ensure_open()
        block = self._require(key)
        if TIER_ORDER.index(target) <= TIER_ORDER.index(block.tier):
            return block
        if not self._make_room(target, allow_drop=False, exclude=key):
            raise OutOfMemoryError(f"cannot make room in {target.value} for demotion")
        self._move(block, target)
        return block

    def stats(self) -> dict[str, object]:
        """Return a structured snapshot for tests and telemetry adapters."""
        per_tier = {}
        for tier in TIER_ORDER:
            capacity = self._slots[tier] * self._block_size
            used = self._tier_used[tier]
            per_tier[tier.value] = {
                "capacity_bytes": capacity,
                "used_bytes": used,
                "free_bytes": capacity - used,
                "blocks": sum(1 for b in self._blocks.values() if b.tier is tier),
            }
        return {
            "policy": self._policy,
            "zeroize": self._zeroize,
            "block_size_bytes": self._block_size,
            "total_blocks": len(self._blocks),
            "pinned_blocks": sum(1 for b in self._blocks.values() if b.pinned),
            "tiers": per_tier,
            "tenants": dict(self._tenant_used),
        }

    def close(self) -> None:
        """Free all tracked blocks; idempotent."""
        self._blocks.clear()
        self._tier_used = dict.fromkeys(TIER_ORDER, 0)
        self._tenant_used.clear()
        self._closed = True

    def __len__(self) -> int:
        return len(self._blocks)

    # ── internals ─────────────────────────────────────────────────────────

    def _ensure_open(self) -> None:
        if self._closed:
            raise ConfigurationError("manager is closed")

    def _require(self, key: BlockKey) -> Block:
        block = self._blocks.get(key)
        if block is None:
            raise InvalidHandleError(f"unknown block: {key}")
        return block

    def _pick_victim(self, tier: Tier, exclude: BlockKey | None = None) -> Block | None:
        candidates = [
            b for b in self._blocks.values() if b.tier is tier and not b.pinned and b.key != exclude
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda b: (b.last_accessed, b.key))

    def _make_room(
        self,
        tier: Tier,
        *,
        allow_drop: bool,
        exclude: BlockKey | None = None,
    ) -> bool:
        """Make one block slot free in ``tier`` by demoting or dropping victims."""
        if self._tier_used[tier] + self._block_size <= self._slots[tier] * self._block_size:
            return True

        idx = TIER_ORDER.index(tier)
        while self._tier_used[tier] + self._block_size > self._slots[tier] * self._block_size:
            victim = self._pick_victim(tier, exclude=exclude)
            if victim is None:
                return False
            if idx + 1 < len(TIER_ORDER):
                colder = TIER_ORDER[idx + 1]
                if self._make_room(colder, allow_drop=allow_drop, exclude=victim.key):
                    self._move(victim, colder)
                    continue
                if not allow_drop:
                    return False
            if not allow_drop:
                return False
            self._remove(victim)
        return True

    def _move(self, block: Block, target: Tier) -> None:
        if block.tier is target:
            return
        self._tier_used[block.tier] -= block.size_bytes
        block.tier = target
        self._tier_used[target] += block.size_bytes

    def _remove(self, block: Block) -> None:
        self._tier_used[block.tier] -= block.size_bytes
        tenant_used = self._tenant_used.get(block.key.tenant, 0) - block.size_bytes
        if tenant_used <= 0:
            self._tenant_used.pop(block.key.tenant, None)
        else:
            self._tenant_used[block.key.tenant] = tenant_used
        del self._blocks[block.key]
