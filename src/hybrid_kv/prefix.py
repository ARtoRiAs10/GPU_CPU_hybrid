"""Prefix-cache hashing and lookup helpers."""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterable

from hybrid_kv.block_manager import BlockHandle, BlockKey


def prefix_hash(tokens: Iterable[int], *, tenant: str = "") -> str:
    """Return a stable SHA-256 hex digest for a token prefix."""
    digest = hashlib.sha256()
    digest.update(tenant.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(",".join(str(int(t)) for t in tokens).encode("ascii"))
    return digest.hexdigest()


def prefix_block_keys(
    tokens: Iterable[int],
    *,
    block_size_tokens: int,
    tenant: str = "default",
) -> list[BlockKey]:
    """Split a token sequence into content-addressed block keys.

    Each block key hashes the tenant and the cumulative prefix up to and
    including that block, so two requests sharing a prefix produce identical
    keys for every shared block.
    """
    if block_size_tokens <= 0:
        raise ValueError("block_size_tokens must be positive")
    token_list = [int(t) for t in tokens]
    keys: list[BlockKey] = []
    for start in range(0, len(token_list), block_size_tokens):
        chunk = token_list[: start + block_size_tokens]
        digest = prefix_hash(chunk, tenant=tenant)
        block_id = int(digest[:16], 16)
        keys.append(BlockKey(tenant=tenant, block_id=block_id))
    return keys


class PrefixIndex:
    """Bounded LRU index from prefix hash to block handle."""

    def __init__(self, max_entries: int = 4096) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: OrderedDict[str, BlockHandle] = OrderedDict()
        self._lock = threading.Lock()

    def record(self, prefix: str, handle: BlockHandle) -> None:
        with self._lock:
            self._entries[prefix] = handle
            self._entries.move_to_end(prefix)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def lookup(self, prefix: str) -> BlockHandle | None:
        with self._lock:
            handle = self._entries.get(prefix)
            if handle is not None:
                self._entries.move_to_end(prefix)
            return handle

    def forget(self, prefix: str) -> bool:
        with self._lock:
            return self._entries.pop(prefix, None) is not None

    def forget_key(self, key: BlockKey) -> int:
        with self._lock:
            stale = [p for p, h in self._entries.items() if h.key == key]
            for prefix in stale:
                del self._entries[prefix]
            return len(stale)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
