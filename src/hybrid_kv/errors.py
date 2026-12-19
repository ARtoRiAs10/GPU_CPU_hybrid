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
