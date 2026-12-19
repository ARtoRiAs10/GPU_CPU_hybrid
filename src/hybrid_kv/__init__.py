"""Hybrid GPU/CPU tiered KV-cache reference and block store."""

from hybrid_kv.adapter import RequestKVAdapter
from hybrid_kv.block_manager import (
    Block,
    BlockHandle,
    BlockKey,
    BlockState,
    Tier,
    TieredBlockManager,
)
from hybrid_kv.config import StoreConfig
from hybrid_kv.errors import (
    BackpressureError,
    BlockPinnedError,
    ConfigurationError,
    CorruptionError,
    DeviceLostError,
    DuplicateBlockError,
    HybridKVError,
    InvalidHandleError,
    OutOfMemoryError,
    QuotaExceededError,
    TransferError,
)
from hybrid_kv.metrics import MetricsRegistry, StoreMetrics
from hybrid_kv.policies import LRUPolicy, SLRUPolicy, make_policy
from hybrid_kv.prefix import PrefixIndex, prefix_block_keys, prefix_hash
from hybrid_kv.store import KVBlockStore
from hybrid_kv.transfer import TransferScheduler

__all__ = [
    "BackpressureError",
    "Block",
    "BlockHandle",
    "BlockKey",
    "BlockPinnedError",
    "BlockState",
    "ConfigurationError",
    "CorruptionError",
    "DeviceLostError",
    "DuplicateBlockError",
    "HybridKVError",
    "InvalidHandleError",
    "KVBlockStore",
    "LRUPolicy",
    "MetricsRegistry",
    "OutOfMemoryError",
    "PrefixIndex",
    "QuotaExceededError",
    "RequestKVAdapter",
    "SLRUPolicy",
    "StoreConfig",
    "StoreMetrics",
    "Tier",
    "TieredBlockManager",
    "TransferError",
    "TransferScheduler",
    "make_policy",
    "prefix_block_keys",
    "prefix_hash",
]

__version__ = "0.2.0"
