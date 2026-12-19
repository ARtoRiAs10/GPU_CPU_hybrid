"""Bounded asynchronous transfer scheduler."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from hybrid_kv.errors import BackpressureError, HybridKVError
from hybrid_kv.metrics import Gauge, StoreMetrics


class TransferScheduler:
    """Run data-movement callables on a bounded worker pool.

    The scheduler enforces a hard limit on outstanding operations. When the
    limit is reached, :meth:`submit` raises :class:`BackpressureError` instead
    of queueing unbounded work. Optional retries run inside the worker thread.
    """

    def __init__(
        self,
        max_workers: int = 4,
        max_queue: int = 64,
        *,
        metrics: StoreMetrics | None = None,
        name: str = "hybrid-kv-transfer",
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        if max_queue < 1:
            raise ValueError("max_queue must be >= 1")
        self._max_queue = max_queue
        self._capacity = threading.BoundedSemaphore(max_queue)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=name)
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._pending = 0
        self._closed = False
        self._metrics = metrics
        if metrics is not None:
            queue_gauge: Gauge = metrics.queue_depth
            queue_gauge.set(0, queue="async")
            metrics.registry.gauge(
                "hybrid_kv_queue_capacity", "Configured maximum outstanding async operations"
            ).set(max_queue, queue="async")

    @property
    def pending(self) -> int:
        with self._lock:
            return self._pending

    def submit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        retries: int = 0,
        retry_delay: float = 0.0,
        **kwargs: Any,
    ) -> Future[Any]:
        """Submit ``fn(*args, **kwargs)``; raise BackpressureError if full."""
        with self._lock:
            if self._closed:
                raise HybridKVError("transfer scheduler is closed")
            if not self._capacity.acquire(blocking=False):
                if self._metrics is not None:
                    self._metrics.backpressure.inc(queue="async")
                raise BackpressureError("async transfer queue is full")
            self._pending += 1
            self._update_gauge_locked()
        try:
            future = self._executor.submit(
                self._run_with_retries,
                fn,
                args,
                kwargs,
                retries,
                retry_delay,
            )
        except Exception:
            with self._lock:
                self._pending -= 1
                self._capacity.release()
                self._update_gauge_locked()
            raise
        future.add_done_callback(self._on_done)
        return future

    def flush(self, timeout: float | None = None) -> bool:
        """Wait until no submitted operation is pending; return False on timeout."""
        with self._condition:
            if timeout is None:
                while self._pending > 0:
                    self._condition.wait()
                return True
            deadline = time.monotonic() + timeout
            while self._pending > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
            return True

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=wait)

    def _run_with_retries(
        self,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        retries: int,
        retry_delay: float,
    ) -> Any:
        attempt = 0
        while True:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt >= retries:
                    if self._metrics is not None:
                        self._metrics.errors.inc(error=type(exc).__name__)
                    raise
                attempt += 1
                if retry_delay > 0:
                    time.sleep(retry_delay)
                del exc

    def _on_done(self, _future: Future[Any]) -> None:
        with self._condition:
            self._pending -= 1
            self._capacity.release()
            self._update_gauge_locked()
            self._condition.notify_all()

    def _update_gauge_locked(self) -> None:
        if self._metrics is not None:
            self._metrics.queue_depth.set(self._pending, queue="async")
