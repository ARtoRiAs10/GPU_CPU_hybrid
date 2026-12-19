"""Typed errors for the hybrid KV-cache manager."""


class HybridKVError(Exception):
    """Base class for all manager errors."""


class ConfigurationError(HybridKVError):
    """Invalid capacity, block size, policy, or quota at startup."""


class InvalidHandleError(HybridKVError):
    """Unknown block key, wrong tenant, or stale generation."""


class DuplicateBlockError(HybridKVError):
    """A block with the same key already exists."""


class OutOfMemoryError(HybridKVError):
    """No tier has evictable capacity left."""


class BlockPinnedError(HybridKVError):
    """Operation is incompatible with an active pin."""


class QuotaExceededError(HybridKVError):
    """Tenant quota would be exceeded by this allocation."""


class BackpressureError(HybridKVError):
    """Bounded transfer queue is full; retry later."""


class TransferError(HybridKVError):
    """A data movement operation failed."""


class CorruptionError(HybridKVError):
    """Stored data failed integrity verification."""


class DeviceLostError(HybridKVError):
    """Accelerator context is unusable; reinitialize the store."""
