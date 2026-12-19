"""Dependency-free counters, gauges, histograms, and Prometheus rendering."""

from __future__ import annotations

import threading
from collections.abc import Mapping

LabelKey = tuple[tuple[str, str], ...]

DEFAULT_BUCKETS: tuple[float, ...] = (
    0.0001,
    0.0005,
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.5,
    1.0,
    5.0,
)


def _labels_key(labels: Mapping[str, str] | None) -> LabelKey:
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(key: LabelKey) -> str:
    if not key:
        return ""
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in key)
    return "{" + inner + "}"


class Counter:
    """Monotonically increasing counter with labels."""

    def __init__(self, name: str, documentation: str) -> None:
        self.name = name
        self.documentation = documentation
        self._values: dict[LabelKey, float] = {}
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        if amount < 0:
            raise ValueError("counter increments must be non-negative")
        key = _labels_key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def value(self, **labels: str) -> float:
        with self._lock:
            return self._values.get(_labels_key(labels), 0.0)

    def snapshot(self) -> dict[LabelKey, float]:
        with self._lock:
            return dict(self._values)

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} counter"]
        for key, value in sorted(self.snapshot().items()):
            lines.append(f"{self.name}{_format_labels(key)} {value:g}")
        return lines


class Gauge:
    """Gauge that can be set, incremented, or decremented."""

    def __init__(self, name: str, documentation: str) -> None:
        self.name = name
        self.documentation = documentation
        self._values: dict[LabelKey, float] = {}
        self._lock = threading.Lock()

    def set(self, value: float, **labels: str) -> None:  # noqa: A003
        key = _labels_key(labels)
        with self._lock:
            self._values[key] = float(value)

    def inc(self, amount: float = 1.0, **labels: str) -> None:
        key = _labels_key(labels)
        with self._lock:
            self._values[key] = self._values.get(key, 0.0) + amount

    def dec(self, amount: float = 1.0, **labels: str) -> None:
        self.inc(-amount, **labels)

    def value(self, **labels: str) -> float:
        with self._lock:
            return self._values.get(_labels_key(labels), 0.0)

    def snapshot(self) -> dict[LabelKey, float]:
        with self._lock:
            return dict(self._values)

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} gauge"]
        for key, value in sorted(self.snapshot().items()):
            lines.append(f"{self.name}{_format_labels(key)} {value:g}")
        return lines


class Histogram:
    """Cumulative histogram with configurable buckets."""

    def __init__(
        self,
        name: str,
        documentation: str,
        buckets: tuple[float, ...] = DEFAULT_BUCKETS,
    ) -> None:
        self.name = name
        self.documentation = documentation
        self.buckets = tuple(sorted(buckets))
        self._counts: dict[LabelKey, list[int]] = {}
        self._sums: dict[LabelKey, float] = {}
        self._totals: dict[LabelKey, int] = {}
        self._lock = threading.Lock()

    def observe(self, value: float, **labels: str) -> None:
        key = _labels_key(labels)
        with self._lock:
            counts = self._counts.setdefault(key, [0] * (len(self.buckets) + 1))
            for idx, bound in enumerate(self.buckets):
                if value <= bound:
                    counts[idx] += 1
            counts[-1] += 1
            self._sums[key] = self._sums.get(key, 0.0) + value
            self._totals[key] = self._totals.get(key, 0) + 1

    def count(self, **labels: str) -> int:
        with self._lock:
            return self._totals.get(_labels_key(labels), 0)

    def total(self, **labels: str) -> float:
        with self._lock:
            return self._sums.get(_labels_key(labels), 0.0)

    def snapshot(self) -> dict[LabelKey, tuple[list[int], float, int]]:
        with self._lock:
            return {
                key: (list(self._counts[key]), self._sums.get(key, 0.0), self._totals[key])
                for key in self._counts
            }

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.documentation}", f"# TYPE {self.name} histogram"]
        for key, (counts, total_sum, total_count) in sorted(self.snapshot().items()):
            for bound, count in zip(self.buckets, counts[:-1], strict=True):
                labels = dict(key)
                labels["le"] = f"{bound:g}"
                lines.append(f"{self.name}_bucket{_format_labels(_labels_key(labels))} {count}")
            labels = dict(key)
            labels["le"] = "+Inf"
            lines.append(f"{self.name}_bucket{_format_labels(_labels_key(labels))} {total_count}")
            lines.append(f"{self.name}_sum{_format_labels(key)} {total_sum:g}")
            lines.append(f"{self.name}_count{_format_labels(key)} {total_count}")
        return lines


class MetricsRegistry:
    """Holds all metrics for one store instance."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}

    def counter(self, name: str, documentation: str) -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter(name, documentation)
            return self._counters[name]

    def gauge(self, name: str, documentation: str) -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge(name, documentation)
            return self._gauges[name]

    def histogram(
        self,
        name: str,
        documentation: str,
        buckets: tuple[float, ...] = DEFAULT_BUCKETS,
    ) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram(name, documentation, buckets)
            return self._histograms[name]

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            for metric in self._counters.values():
                lines.extend(metric.render())
            for metric in self._gauges.values():
                lines.extend(metric.render())
            for metric in self._histograms.values():
                lines.extend(metric.render())
        return "\n".join(lines) + "\n"


class StoreMetrics:
    """Metric definitions used by :class:`hybrid_kv.store.KVBlockStore`."""

    def __init__(self) -> None:
        self.registry = MetricsRegistry()
        self.hits = self.registry.counter("hybrid_kv_hits_total", "Successful block reads by tier")
        self.misses = self.registry.counter(
            "hybrid_kv_misses_total", "Block reads for missing keys"
        )
        self.evictions = self.registry.counter(
            "hybrid_kv_evictions_total", "Blocks removed from a tier"
        )
        self.transfers = self.registry.counter(
            "hybrid_kv_transfers_total", "Block transfers by direction and result"
        )
        self.transfer_bytes = self.registry.counter(
            "hybrid_kv_transfer_bytes_total", "Bytes moved between tiers"
        )
        self.transfer_latency = self.registry.histogram(
            "hybrid_kv_transfer_latency_seconds", "Block transfer latency in seconds"
        )
        self.errors = self.registry.counter("hybrid_kv_errors_total", "Errors by type")
        self.tier_used = self.registry.gauge(
            "hybrid_kv_tier_used_bytes", "Bytes currently used per tier"
        )
        self.tier_capacity = self.registry.gauge(
            "hybrid_kv_tier_capacity_bytes", "Configured capacity per tier"
        )
        self.blocks = self.registry.gauge("hybrid_kv_blocks", "Resident blocks per tier")
        self.pinned_blocks = self.registry.gauge(
            "hybrid_kv_pinned_blocks", "Blocks with at least one pin"
        )
        self.queue_depth = self.registry.gauge(
            "hybrid_kv_queue_depth", "Pending async transfer operations"
        )
        self.backpressure = self.registry.counter(
            "hybrid_kv_backpressure_total", "Submissions rejected because the queue was full"
        )
