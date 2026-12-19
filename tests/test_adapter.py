"""Tests for the request-scoped paged-attention adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_kv import (
    BlockPinnedError,
    ConfigurationError,
    KVBlockStore,
    RequestKVAdapter,
    StoreConfig,
    Tier,
)

B = 64


def store(tmp_path: Path, **overrides: object) -> KVBlockStore:
    params: dict[str, object] = {
        "gpu_bytes": 2 * B,
        "cpu_bytes": 2 * B,
        "nvme_bytes": 0,
        "block_size_bytes": B,
        "nvme_dir": None,
    }
    params.update(overrides)
    return KVBlockStore(StoreConfig(**params))  # type: ignore[arg-type]


def test_adapter_write_read_release(tmp_path: Path) -> None:
    s = store(tmp_path)
    adapter = RequestKVAdapter(s, tenant="serve", key_prefix="req")
    try:
        h1 = adapter.write_block("r1", 0, b"a" * B)
        adapter.write_block("r1", 1, b"b" * B)
        assert s.tier_of(h1) is Tier.GPU
        assert adapter.has_block("r1", 0) is True
        assert adapter.read_block("r1", 0) == b"a" * B
        assert adapter.read_block("r1", 1) == b"b" * B
        assert adapter.read_block("r1", 99) is None
        assert adapter.read_block("missing", 0) is None
        assert adapter.block_key("r1", 7).tenant == "serve:req:r1"
        assert adapter.release_request("r1") == 2
        assert s.stats()["total_blocks"] == 0
        assert adapter.release_request("r1") == 0
    finally:
        s.close()
        adapter.release_request("r1", ignore_pinned=True)


def test_adapter_pinned_blocks_surface_error_and_retry(tmp_path: Path) -> None:
    s = store(tmp_path)
    adapter = RequestKVAdapter(s)
    try:
        handle = adapter.write_block("r1", 0, b"a" * B, pinned=True)
        with pytest.raises(BlockPinnedError):
            adapter.release_request("r1")
        assert adapter.has_block("r1", 0) is True
        s.unpin(handle)
        assert adapter.release_request("r1") == 1
        assert s.stats()["total_blocks"] == 0
    finally:
        s.close()


def test_adapter_ignore_pinned_and_stale_handle(tmp_path: Path) -> None:
    s = store(tmp_path)
    adapter = RequestKVAdapter(s)
    try:
        adapter.write_block("r1", 0, b"a" * B, pinned=True)
        adapter.write_block("r1", 1, b"b" * B)
        assert adapter.release_request("r1", ignore_pinned=True) == 1
        assert adapter.has_block("r1", 0) is True
        assert adapter.has_block("r1", 1) is False
        # Delete the last pinned block after unpinning; stale tracked handle is ignored.
        handle = adapter._requests["r1"].handles[0]
        s.unpin(handle)
        s.delete(handle)
        assert adapter.has_block("r1", 0) is False
        assert adapter.read_block("r1", 0) is None
        assert adapter.release_request("r1") == 0
    finally:
        s.close()


def test_cuda_device_without_cuda_is_rejected() -> None:
    with pytest.raises(ConfigurationError):
        KVBlockStore(StoreConfig(gpu_bytes=B, block_size_bytes=B, cuda_device="cuda:0"))
    with pytest.raises(ConfigurationError, match="gpu_bytes"):
        StoreConfig(gpu_bytes=0, cpu_bytes=B, block_size_bytes=B, cuda_device="cuda:0")
