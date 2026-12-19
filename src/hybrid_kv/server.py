"""Dependency-free HTTP sidecar for health, stats, and Prometheus metrics."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from hybrid_kv.store import KVBlockStore


class StoreHTTPServer(ThreadingHTTPServer):
    """HTTP server bound to a :class:`KVBlockStore`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], store: KVBlockStore) -> None:
        self.store = store
        super().__init__(server_address, StoreRequestHandler)


class StoreRequestHandler(BaseHTTPRequestHandler):
    """Serve ``/healthz``, ``/stats``, and ``/metrics``."""

    server: StoreHTTPServer

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path = self.path.split("?", 1)[0]
        if path == "/healthz":
            health = self.server.store.health()
            status = 200 if health["ready"] else 503
            self._send_json(health, status)
        elif path == "/stats":
            self._send_json(self.server.store.stats(), 200)
        elif path == "/metrics":
            body = self.server.store.metrics_prometheus().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json({"error": "not found", "path": path}, 404)

    def _send_json(self, payload: dict[str, Any], status: int) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def make_server(
    store: KVBlockStore,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> StoreHTTPServer:
    """Create a server bound to ``store`` (port 0 picks an ephemeral port)."""
    return StoreHTTPServer((host, port), store)
