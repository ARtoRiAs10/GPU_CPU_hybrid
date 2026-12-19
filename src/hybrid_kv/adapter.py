"""Minimal paged-attention runtime adapter.

The adapter maps request-scoped logical KV block IDs to generation-safe store
handles and tracks handles so a request can release all of its blocks when it
finishes or is preempted. It intentionally contains no runtime-specific
dependency and can be used as the reference for vLLM/SGLang style hooks.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from hybrid_kv.block_manager import BlockHandle, BlockKey, Tier
from hybrid_kv.errors import BlockPinnedError, InvalidHandleError
from hybrid_kv.store import KVBlockStore


@dataclass
class _RequestState:
    handles: dict[int, BlockHandle]


class RequestKVAdapter:
    """Request-scoped facade over :class:`KVBlockStore`."""

    def __init__(
        self,
        store: KVBlockStore,
        *,
        tenant: str = "default",
        key_prefix: str = "req",
    ) -> None:
        self.store = store
        self.tenant = tenant
        self.key_prefix = key_prefix
        self._requests: dict[str, _RequestState] = {}
        self._lock = threading.RLock()

    def block_key(self, request_id: str, logical_id: int) -> BlockKey:
        """Return the store key for a request's logical block."""
        return BlockKey(tenant=f"{self.tenant}:{self.key_prefix}:{request_id}", block_id=logical_id)

    def write_block(
        self,
        request_id: str,
        logical_id: int,
        data: bytes,
        *,
        tier: Tier | None = None,
        pinned: bool = False,
    ) -> BlockHandle:
        """Store a logical block for ``request_id`` and track its handle."""
        key = self.block_key(request_id, logical_id)
        with self._lock:
            handle = self.store.put(key, data, tier=tier, pinned=pinned)
            state = self._requests.setdefault(request_id, _RequestState(handles={}))
            state.handles[logical_id] = handle
            return handle

    def read_block(
        self,
        request_id: str,
        logical_id: int,
        *,
        promote: bool = True,
    ) -> bytes | None:
        """Read a logical block; returns None when not cached."""
        with self._lock:
            state = self._requests.get(request_id)
            handle = state.handles.get(logical_id) if state is not None else None
            if handle is None:
                return None
            try:
                return self.store.get(handle, promote=promote)
            except InvalidHandleError:
                if state is not None:
                    state.handles.pop(logical_id, None)
                return None

    def has_block(self, request_id: str, logical_id: int) -> bool:
        with self._lock:
            state = self._requests.get(request_id)
            if state is None or logical_id not in state.handles:
                return False
            return state.handles[logical_id] in self.store

    def release_request(self, request_id: str, *, ignore_pinned: bool = False) -> int:
        """Release all tracked blocks for a request; return count released.

        Pinned blocks are kept tracked (and surfaced as an error unless
        ``ignore_pinned`` is set) so callers can unpin and retry later.
        """
        with self._lock:
            state = self._requests.get(request_id)
            if state is None:
                return 0
            released = 0
            remaining: dict[int, BlockHandle] = {}
            pinned_error: BlockPinnedError | None = None
            for logical_id, handle in state.handles.items():
                if handle not in self.store:
                    continue
                try:
                    self.store.release(handle)
                    released += 1
                except BlockPinnedError as exc:
                    remaining[logical_id] = handle
                    pinned_error = exc
            if remaining:
                self._requests[request_id] = _RequestState(handles=remaining)
            else:
                self._requests.pop(request_id, None)
            if pinned_error is not None and not ignore_pinned:
                raise pinned_error
            return released
