"""Eviction policy implementations.

Policies are pure decision helpers: given candidate blocks they return the
victim to demote or evict. The store performs the state and payload changes.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol


class BlockLike(Protocol):
    """Minimal metadata view required by policies."""

    key: Any
    last_accessed: int
    access_count: int
    pin_count: int


class EvictionPolicy(Protocol):
    """Selects a victim from unpinned candidates."""

    name: str

    def select_victim(self, candidates: Iterable[Any]) -> Any | None: ...


def _recency_key(block: Any) -> tuple[int, Any]:
    return (block.last_accessed, block.key)


class LRUPolicy:
    """Least-recently-used eviction."""

    name = "lru"

    def select_victim(self, candidates: Iterable[Any]) -> Any | None:
        blocks = list(candidates)
        if not blocks:
            return None
        return min(blocks, key=_recency_key)


class SLRUPolicy:
    """Segmented LRU approximation.

    Blocks accessed once live in the probation segment; blocks accessed at
    least twice are protected and evicted only after probation is exhausted.
    This implementation uses access counts as a stateless approximation that is
    deterministic and easy to validate; callers can later replace it with an
    explicit two-queue policy without changing the store contract.
    """

    name = "slru"
    protected_access_threshold = 2

    def select_victim(self, candidates: Iterable[Any]) -> Any | None:
        blocks = list(candidates)
        if not blocks:
            return None
        probation = [b for b in blocks if b.access_count < self.protected_access_threshold]
        pool = probation or blocks
        return min(pool, key=_recency_key)


POLICIES: dict[str, type[LRUPolicy] | type[SLRUPolicy]] = {
    "lru": LRUPolicy,
    "slru": SLRUPolicy,
}


def make_policy(name: str) -> LRUPolicy | SLRUPolicy:
    """Create a policy by name, raising KeyError for unknown names."""
    try:
        return POLICIES[name]()
    except KeyError as exc:
        raise KeyError(f"unknown policy: {name!r}") from exc
