"""Tiered KV block store with real payload storage and async transfers.

The store keeps fixed-size KV blocks across GPU, CPU, and optional NVMe tiers.
GPU and CPU tiers are represented as memory buffers in this reference package
(the CUDA backend is an optional accelerator path); the NVMe tier is
file-backed with checksum verification, atomic replacement, and optional
zeroization on release.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
import zlib
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_kv.block_manager import TIER_ORDER, BlockHandle, BlockKey, BlockState, Tier
from hybrid_kv.config import StoreConfig
from hybrid_kv.errors import (
    BlockPinnedError,
    ConfigurationError,
    CorruptionError,
    DuplicateBlockError,
    HybridKVError,
    InvalidHandleError,
    OutOfMemoryError,
    QuotaExceededError,
    TransferError,
)
from hybrid_kv.metrics import StoreMetrics
from hybrid_kv.policies import LRUPolicy, SLRUPolicy, make_policy
from hybrid_kv.transfer import TransferScheduler

ZERO_CHUNK = b"\x00" * 65536


@dataclass
class StoredBlock:
    """Metadata and payload location for one resident block."""

    key: BlockKey
    generation: int
    tier: Tier
    state: BlockState
    size_bytes: int
    payload: Any
    checksum: int
    refcount: int = 1
    pin_count: int = 0
    last_accessed: int = 0
    access_count: int = 0
    created_at: int = 0

    @property
    def pinned(self) -> bool:
        return self.pin_count > 0


class KVBlockStore:
    """Production-oriented Python KV block store with tiered storage."""

    def __init__(
        self,
        config: StoreConfig,
        *,
        clock: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.config = config
        self._block_size = config.block_size_bytes
        self._zeroize = config.zeroize
        self._clock = clock
        self._slots: dict[Tier, int] = {
            tier: config.capacities[tier] // self._block_size for tier in TIER_ORDER
        }
        self._nvme_dir: Path | None = Path(config.nvme_dir) if config.nvme_dir is not None else None
        if self._nvme_dir is not None:
            try:
                self._nvme_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise ConfigurationError(f"cannot create nvme_dir: {exc}") from exc

        policy: LRUPolicy | SLRUPolicy = make_policy(config.policy)
        self._policy = policy
        self._quotas: dict[str, int] = dict(config.quotas)
        self._blocks: dict[BlockKey, StoredBlock] = {}
        self._generations: dict[BlockKey, int] = {}
        self._tier_used: dict[Tier, int] = dict.fromkeys(TIER_ORDER, 0)
        self._tenant_used: dict[str, int] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._torch: Any = None
        self._torch_device: Any = None
        self._copy_stream: Any = None
        self._copy_event: Any = None
        if config.cuda_device is not None:
            self._init_cuda(config.cuda_device)
        self._metrics = StoreMetrics()
        self._scheduler = TransferScheduler(
            max_workers=config.max_workers,
            max_queue=config.max_queue,
            metrics=self._metrics,
        )
        self._sync_gauges()

    # ── public API ────────────────────────────────────────────────────────

    def put(
        self,
        key: BlockKey,
        data: bytes | bytearray | memoryview,
        *,
        tier: Tier | None = None,
        pinned: bool = False,
    ) -> BlockHandle:
        """Store a block, making room by demoting or evicting other blocks."""
        with self._lock:
            self._ensure_open()
            if key in self._blocks:
                raise DuplicateBlockError(f"block already exists: {key}")
            payload = bytes(data)
            if len(payload) != self._block_size:
                raise ValueError(
                    f"block payload must be exactly {self._block_size} bytes, got {len(payload)}"
                )
            quota = self._quotas.get(key.tenant)
            if (
                quota is not None
                and self._tenant_used.get(key.tenant, 0) + self._block_size > quota
            ):
                raise QuotaExceededError(
                    f"tenant {key.tenant!r} quota of {quota} bytes would be exceeded"
                )

            start = TIER_ORDER.index(tier) if tier is not None else 0
            for candidate in TIER_ORDER[start:]:
                if not self._tier_available(candidate):
                    continue
                if not self._make_room(candidate, allow_drop=True):
                    continue
                stored_payload = self._write_payload(candidate, key, payload)
                generation = self._generations.get(key, 0) + 1
                self._generations[key] = generation
                now = self._clock()
                block = StoredBlock(
                    key=key,
                    generation=generation,
                    tier=candidate,
                    state=BlockState.PINNED if pinned else BlockState.READY,
                    size_bytes=self._block_size,
                    payload=stored_payload,
                    checksum=self._checksum(payload),
                    refcount=1,
                    pin_count=1 if pinned else 0,
                    last_accessed=now,
                    access_count=0,
                    created_at=now,
                )
                self._blocks[key] = block
                self._tier_used[candidate] += self._block_size
                self._tenant_used[key.tenant] = self._tenant_used.get(key.tenant, 0) + (
                    self._block_size
                )
                self._sync_gauges()
                return BlockHandle(key=key, generation=generation)
            raise OutOfMemoryError("no tier has evictable capacity for a new block")

    def put_async(
        self,
        key: BlockKey,
        data: bytes | bytearray | memoryview,
        *,
        tier: Tier | None = None,
        pinned: bool = False,
    ) -> Future[BlockHandle]:
        """Submit :meth:`put` to the bounded transfer scheduler."""
        return self._scheduler.submit(
            self.put,
            key,
            data,
            tier=tier,
            pinned=pinned,
            retries=self.config.max_retries,
            retry_delay=self.config.retry_delay_seconds,
        )

    def read(self, ref: BlockKey | BlockHandle, *, promote: bool = False) -> bytes:
        """Return a copy of the block payload; raise if the handle is invalid."""
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            data = self._read_payload(block)
            block.last_accessed = self._clock()
            block.access_count += 1
            self._metrics.hits.inc(tier=block.tier.value)
            if promote and block.tier is not Tier.GPU:
                self._promote_block(block, Tier.GPU)
            return data

    def get(
        self,
        ref: BlockKey | BlockHandle,
        *,
        default: bytes | None = None,
        promote: bool = False,
    ) -> bytes | None:
        """Like :meth:`read` but return ``default`` when the block is absent."""
        with self._lock:
            self._ensure_open()
            try:
                block = self._resolve(ref)
            except InvalidHandleError:
                self._metrics.misses.inc()
                return default
            data = self._read_payload(block)
            block.last_accessed = self._clock()
            block.access_count += 1
            self._metrics.hits.inc(tier=block.tier.value)
            if promote and block.tier is not Tier.GPU:
                self._promote_block(block, Tier.GPU)
            return data

    def get_async(
        self,
        ref: BlockKey | BlockHandle,
        *,
        default: bytes | None = None,
        promote: bool = False,
    ) -> Future[bytes | None]:
        """Submit :meth:`get` to the bounded transfer scheduler."""
        return self._scheduler.submit(
            self.get,
            ref,
            default=default,
            promote=promote,
            retries=self.config.max_retries,
            retry_delay=self.config.retry_delay_seconds,
        )

    def pin(self, ref: BlockKey | BlockHandle) -> BlockHandle:
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            block.pin_count += 1
            block.state = BlockState.PINNED
            self._sync_gauges()
            return BlockHandle(key=block.key, generation=block.generation)

    def unpin(self, ref: BlockKey | BlockHandle) -> BlockHandle:
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            if block.pin_count == 0:
                raise InvalidHandleError(f"block is not pinned: {block.key}")
            block.pin_count -= 1
            if block.pin_count == 0:
                block.state = BlockState.READY
            self._sync_gauges()
            return BlockHandle(key=block.key, generation=block.generation)

    def release(self, ref: BlockKey | BlockHandle) -> None:
        """Drop one reference; remove the block when the count reaches zero."""
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            if block.pinned:
                raise BlockPinnedError(f"cannot release pinned block: {block.key}")
            block.refcount -= 1
            if block.refcount <= 0:
                self._remove_block(block, reason="release")

    def delete(self, ref: BlockKey | BlockHandle) -> None:
        """Remove a block immediately unless it is pinned."""
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            if block.pinned:
                raise BlockPinnedError(f"cannot delete pinned block: {block.key}")
            self._remove_block(block, reason="delete")

    def promote(self, ref: BlockKey | BlockHandle, target: Tier = Tier.GPU) -> BlockHandle:
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            if TIER_ORDER.index(target) >= TIER_ORDER.index(block.tier):
                return BlockHandle(key=block.key, generation=block.generation)
            self._promote_block(block, target)
            return BlockHandle(key=block.key, generation=block.generation)

    def demote(self, ref: BlockKey | BlockHandle, target: Tier) -> BlockHandle:
        with self._lock:
            self._ensure_open()
            block = self._resolve(ref)
            if TIER_ORDER.index(target) <= TIER_ORDER.index(block.tier):
                return BlockHandle(key=block.key, generation=block.generation)
            if not self._make_room(target, allow_drop=False, exclude=block.key):
                raise OutOfMemoryError(f"cannot make room in {target.value} for demotion")
            self._move_block(block, target, reason="demote")
            return BlockHandle(key=block.key, generation=block.generation)

    def tier_of(self, ref: BlockKey | BlockHandle) -> Tier:
        with self._lock:
            return self._resolve(ref).tier

    def __contains__(self, ref: BlockKey | BlockHandle) -> bool:
        with self._lock:
            try:
                self._resolve(ref)
            except InvalidHandleError:
                return False
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._blocks)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            tiers: dict[str, dict[str, int]] = {}
            for tier in TIER_ORDER:
                capacity = self._slots[tier] * self._block_size
                used = self._tier_used[tier]
                tiers[tier.value] = {
                    "capacity_bytes": capacity,
                    "used_bytes": used,
                    "free_bytes": capacity - used,
                    "blocks": sum(1 for block in self._blocks.values() if block.tier is tier),
                }
            return {
                "policy": self.config.policy,
                "zeroize": self._zeroize,
                "block_size_bytes": self._block_size,
                "total_blocks": len(self._blocks),
                "pinned_blocks": sum(1 for block in self._blocks.values() if block.pinned),
                "tiers": tiers,
                "tenants": dict(self._tenant_used),
                "pending_async": self._scheduler.pending,
                "closed": self._closed,
                "cuda_device": self.config.cuda_device,
            }

    def health(self) -> dict[str, Any]:
        with self._lock:
            ready = not self._closed
            full_tiers = [
                tier.value
                for tier in TIER_ORDER
                if self._slots[tier] > 0
                and self._tier_used[tier] >= self._slots[tier] * self._block_size
            ]
            return {
                "ready": ready,
                "status": "ok" if ready else "closed",
                "checks": {
                    "nvme_configured": self._nvme_dir is not None,
                    "pending_async": self._scheduler.pending,
                    "total_blocks": len(self._blocks),
                    "full_tiers": full_tiers,
                },
                "reasons": [] if ready else ["store_closed"],
            }

    def metrics_prometheus(self) -> str:
        with self._lock:
            self._sync_gauges()
            return self._metrics.registry.render_prometheus()

    def metrics_snapshot(self) -> dict[str, float]:
        """Return aggregated counter totals for CLI, benchmarks, and tests."""
        with self._lock:
            metrics = self._metrics
            return {
                "hits_total": sum(metrics.hits.snapshot().values()),
                "misses_total": sum(metrics.misses.snapshot().values()),
                "evictions_total": sum(metrics.evictions.snapshot().values()),
                "transfers_total": sum(metrics.transfers.snapshot().values()),
                "transfer_bytes_total": sum(metrics.transfer_bytes.snapshot().values()),
                "errors_total": sum(metrics.errors.snapshot().values()),
                "backpressure_total": metrics.backpressure.value(),
            }

    def flush(self, timeout: float | None = None) -> bool:
        """Wait for pending async operations."""
        return self._scheduler.flush(timeout=timeout)

    def close(self) -> None:
        """Drain async work, zeroize/remove blocks, and release resources."""
        self._scheduler.shutdown(wait=True)
        with self._lock:
            if self._closed:
                return
            for block in list(self._blocks.values()):
                self._remove_block(block, reason="close")
            self._closed = True
            self._sync_gauges()

    # ── internals ─────────────────────────────────────────────────────────

    def _ensure_open(self) -> None:
        if self._closed:
            raise HybridKVError("store is closed")

    def _tier_available(self, tier: Tier) -> bool:
        if self._slots[tier] <= 0:
            return False
        return tier is not Tier.NVME or self._nvme_dir is not None

    def _resolve(self, ref: BlockKey | BlockHandle) -> StoredBlock:
        if isinstance(ref, BlockHandle):
            key, generation = ref.key, ref.generation
        else:
            key, generation = ref, None
        block = self._blocks.get(key)
        if block is None or (generation is not None and block.generation != generation):
            raise InvalidHandleError(f"unknown or stale block handle: {ref}")
        return block

    def _make_room(
        self,
        tier: Tier,
        *,
        allow_drop: bool,
        exclude: BlockKey | None = None,
    ) -> bool:
        capacity = self._slots[tier] * self._block_size
        while self._tier_used[tier] + self._block_size > capacity:
            candidates = [
                block
                for block in self._blocks.values()
                if block.tier is tier
                and not block.pinned
                and block.key != exclude
                and block.state is not BlockState.POISONED
            ]
            victim = self._policy.select_victim(candidates)
            if victim is None:
                return False
            idx = TIER_ORDER.index(tier)
            colder = next(
                (
                    candidate
                    for candidate in TIER_ORDER[idx + 1 :]
                    if self._tier_available(candidate)
                ),
                None,
            )
            if colder is not None:
                if self._make_room(colder, allow_drop=allow_drop, exclude=victim.key):
                    self._move_block(victim, colder, reason="demote")
                    continue
                if not allow_drop:
                    return False
            if not allow_drop:
                return False
            self._remove_block(victim, reason="evict")
        return True

    def _promote_block(self, block: StoredBlock, target: Tier) -> None:
        if not self._make_room(target, allow_drop=True, exclude=block.key):
            raise OutOfMemoryError(f"cannot make room in {target.value} for promotion")
        self._move_block(block, target, reason="promote")

    def _move_block(self, block: StoredBlock, target: Tier, *, reason: str) -> None:
        if block.tier is target:
            return
        source = block.tier
        started = time.perf_counter_ns()
        try:
            data = self._read_payload(block)
            new_payload = self._write_payload(target, block.key, data)
            old_payload = block.payload
            self._tier_used[source] -= block.size_bytes
            self._tier_used[target] += block.size_bytes
            block.tier = target
            block.payload = new_payload
            block.last_accessed = self._clock()
            self._dispose_payload(source, old_payload)
        except Exception as exc:
            self._record_transfer(source, target, started, result="error", size=0)
            self._metrics.errors.inc(error=type(exc).__name__)
            raise
        self._record_transfer(source, target, started, result="success", size=block.size_bytes)
        self._sync_gauges()
        del reason

    def _record_transfer(
        self,
        source: Tier,
        target: Tier,
        started: int,
        *,
        result: str,
        size: int,
    ) -> None:
        elapsed = (time.perf_counter_ns() - started) / 1e9
        self._metrics.transfers.inc(src=source.value, dst=target.value, result=result)
        if result == "success":
            self._metrics.transfer_bytes.inc(size, src=source.value, dst=target.value)
        self._metrics.transfer_latency.observe(
            elapsed, src=source.value, dst=target.value, result=result
        )

    def _remove_block(self, block: StoredBlock, *, reason: str) -> None:
        self._dispose_payload(block.tier, block.payload)
        self._tier_used[block.tier] -= block.size_bytes
        tenant_used = self._tenant_used.get(block.key.tenant, 0) - block.size_bytes
        if tenant_used <= 0:
            self._tenant_used.pop(block.key.tenant, None)
        else:
            self._tenant_used[block.key.tenant] = tenant_used
        self._blocks.pop(block.key, None)
        block.payload = bytearray()
        self._metrics.evictions.inc(tier=block.tier.value, reason=reason)
        self._sync_gauges()

    def _init_cuda(self, device: str) -> None:
        try:
            import torch
        except ImportError as exc:
            raise ConfigurationError(
                "cuda_device requires PyTorch; install with `pip install 'hybrid-kv[cuda]'`"
            ) from exc
        if not torch.cuda.is_available():
            raise ConfigurationError("cuda_device configured but CUDA is not available")
        self._torch = torch
        self._torch_device = torch.device(device)
        self._copy_stream = torch.cuda.Stream(device=self._torch_device)
        self._copy_event = torch.cuda.Event()

    def _read_payload(self, block: StoredBlock) -> bytes:
        if block.tier is Tier.NVME:
            path = block.payload
            if not isinstance(path, Path):
                raise TransferError(f"invalid NVMe payload for {block.key}")
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise TransferError(f"failed to read block {block.key}: {exc}") from exc
        elif block.tier is Tier.GPU and self._torch is not None:
            tensor = block.payload
            if not isinstance(tensor, self._torch.Tensor):
                raise TransferError(f"invalid GPU payload for {block.key}")
            data = tensor.detach().to("cpu").contiguous().numpy().tobytes()
        else:
            if not isinstance(block.payload, bytearray):
                raise TransferError(f"invalid memory payload for {block.key}")
            data = bytes(block.payload)
        if self._checksum(data) != block.checksum:
            self._metrics.errors.inc(error="CorruptionError")
            self._remove_block(block, reason="corruption")
            raise CorruptionError(f"checksum mismatch for block {block.key}")
        return data

    def _write_payload(
        self,
        tier: Tier,
        key: BlockKey,
        data: bytes,
    ) -> bytearray | Path:
        if tier is Tier.NVME:
            return self._write_nvme(key, data)
        if tier is Tier.GPU and self._torch is not None:
            torch = self._torch
            host = torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()
            with torch.cuda.stream(self._copy_stream):
                device_tensor = host.to(self._torch_device, non_blocking=True)
                self._copy_event.record(self._copy_stream)
            self._copy_event.synchronize()
            return device_tensor
        return bytearray(data)

    def _nvme_path(self, key: BlockKey) -> Path:
        if self._nvme_dir is None:
            raise ConfigurationError("nvme_dir is not configured")
        tenant_dir = hashlib.sha256(key.tenant.encode("utf-8")).hexdigest()[:16]
        return self._nvme_dir / tenant_dir / f"{key.block_id}.kvblock"

    def _write_nvme(self, key: BlockKey, data: bytes) -> Path:
        path = self._nvme_path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                with tmp.open("wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                tmp.replace(path)
                dir_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except Exception:
                with contextlib.suppress(OSError):
                    tmp.unlink()
                raise
        except OSError as exc:
            raise TransferError(f"failed to write NVMe block {key}: {exc}") from exc
        return path

    def _dispose_payload(self, tier: Tier, payload: Any) -> None:
        if tier is Tier.NVME:
            if isinstance(payload, Path):
                self._zeroize_and_remove_file(payload)
            return
        if self._torch is not None and isinstance(payload, self._torch.Tensor):
            if self._zeroize:
                payload.zero_()
            return
        if isinstance(payload, bytearray):
            if self._zeroize:
                payload[:] = (
                    ZERO_CHUNK[: len(payload)]
                    if len(payload) <= len(ZERO_CHUNK)
                    else (b"\x00" * len(payload))
                )
            payload.clear()

    def _zeroize_and_remove_file(self, path: Path) -> None:
        if self._zeroize:
            with contextlib.suppress(OSError):
                size = path.stat().st_size
                with path.open("r+b") as handle:
                    remaining = size
                    while remaining > 0:
                        chunk = ZERO_CHUNK[: min(remaining, len(ZERO_CHUNK))]
                        handle.write(chunk)
                        remaining -= len(chunk)
                    handle.flush()
                    os.fsync(handle.fileno())
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        with contextlib.suppress(OSError):
            path.parent.rmdir()

    def _sync_gauges(self) -> None:
        for tier in TIER_ORDER:
            capacity = self._slots[tier] * self._block_size
            self._metrics.tier_capacity.set(capacity, tier=tier.value)
            self._metrics.tier_used.set(self._tier_used[tier], tier=tier.value)
            count = sum(1 for block in self._blocks.values() if block.tier is tier)
            self._metrics.blocks.set(count, tier=tier.value)
        pinned = sum(1 for block in self._blocks.values() if block.pinned)
        self._metrics.pinned_blocks.set(pinned)

    @staticmethod
    def _checksum(data: bytes) -> int:
        return zlib.crc32(data) & 0xFFFFFFFF
