"""Validated configuration for the KV block store."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hybrid_kv.block_manager import Tier
from hybrid_kv.errors import ConfigurationError
from hybrid_kv.policies import POLICIES


@dataclass(frozen=True)
class StoreConfig:
    """Configuration for :class:`hybrid_kv.store.KVBlockStore`.

    Capacities are in bytes and rounded down to whole blocks.
    """

    gpu_bytes: int = 0
    cpu_bytes: int = 0
    nvme_bytes: int = 0
    block_size_bytes: int = 1024
    policy: str = "lru"
    quotas: Mapping[str, int] = field(default_factory=dict)
    zeroize: bool = True
    nvme_dir: Path | None = None
    max_workers: int = 4
    max_queue: int = 64
    max_retries: int = 2
    retry_delay_seconds: float = 0.02
    cuda_device: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    @property
    def capacities(self) -> dict[Tier, int]:
        return {
            Tier.GPU: self.gpu_bytes,
            Tier.CPU: self.cpu_bytes,
            Tier.NVME: self.nvme_bytes,
        }

    def validate(self) -> None:
        if self.block_size_bytes <= 0:
            raise ConfigurationError("block_size_bytes must be positive")
        if self.gpu_bytes < 0 or self.cpu_bytes < 0 or self.nvme_bytes < 0:
            raise ConfigurationError("tier capacities must be non-negative")
        if self.gpu_bytes + self.cpu_bytes + self.nvme_bytes <= 0:
            raise ConfigurationError("at least one tier capacity must be positive")
        if self.policy not in POLICIES:
            raise ConfigurationError(f"unsupported policy: {self.policy!r}")
        for tenant, quota in self.quotas.items():
            if quota < 0:
                raise ConfigurationError(f"quota for {tenant!r} must be non-negative")
        if self.max_workers < 1:
            raise ConfigurationError("max_workers must be >= 1")
        if self.max_queue < 1:
            raise ConfigurationError("max_queue must be >= 1")
        if self.max_retries < 0:
            raise ConfigurationError("max_retries must be >= 0")
        if self.retry_delay_seconds < 0:
            raise ConfigurationError("retry_delay_seconds must be >= 0")
        if self.nvme_bytes > 0 and self.nvme_dir is None:
            raise ConfigurationError("nvme_dir is required when nvme_bytes > 0")
        if self.cuda_device is not None and self.gpu_bytes <= 0:
            raise ConfigurationError("cuda_device requires gpu_bytes > 0")
