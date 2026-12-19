"""Tests for the benchmark harness, CLI, and HTTP sidecar."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hybrid_kv.bench import BenchmarkConfig, format_result, run_benchmark
from hybrid_kv.cli import main
from hybrid_kv.config import StoreConfig
from hybrid_kv.server import make_server
from hybrid_kv.store import KVBlockStore


@pytest.mark.parametrize("workload", ["uniform", "zipf", "prefix"])
@pytest.mark.parametrize("policy", ["lru", "slru"])
def test_benchmark_runs_all_workloads(workload: str, policy: str) -> None:
    cfg = BenchmarkConfig(
        gpu_blocks=4,
        cpu_blocks=8,
        block_size_bytes=64,
        keys=32,
        ops=120,
        workload=workload,
        policy=policy,
    )
    result = run_benchmark(cfg)
    assert result["ops"] == 120
    assert result["hits"] + result["misses"] == 120
    assert 0.0 <= result["hit_ratio"] <= 1.0
    assert result["throughput_ops_per_sec"] > 0
    assert result["latency_ms"]["p50"] <= result["latency_ms"]["p99"]
    assert set(result["tiers"]) == {"gpu", "cpu", "nvme"}
    assert result["simulated_gpu"] is True
    text = format_result(result)
    assert "hit_ratio" in text
    assert "throughput" in text


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"gpu_blocks": 0}, "gpu_blocks"),
        ({"cpu_blocks": 0}, "cpu_blocks"),
        ({"block_size_bytes": 0}, "block_size_bytes"),
        ({"keys": 0}, "keys"),
        ({"ops": 0}, "ops"),
        ({"workload": "bad"}, "workload"),
    ],
)
def test_benchmark_config_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        BenchmarkConfig(**kwargs)  # type: ignore[arg-type]


def test_cli_demo_bench_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "--blocks", "6", "--gpu-blocks", "2", "--cpu-blocks", "2"]) == 0
    demo = json.loads(capsys.readouterr().out)
    assert demo["reads"] == 6
    assert demo["stats"]["total_blocks"] <= 6

    assert (
        main(
            [
                "bench",
                "--gpu-blocks",
                "2",
                "--cpu-blocks",
                "4",
                "--block-size",
                "64",
                "--keys",
                "16",
                "--ops",
                "20",
                "--json",
            ]
        )
        == 0
    )
    bench = json.loads(capsys.readouterr().out)
    assert bench["ops"] == 20

    assert main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["version"]
    assert "cuda_available" in info


def _request(url: str) -> tuple[int, str, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return (
                response.status,
                response.headers.get("Content-Type", ""),
                response.read().decode(),
            )
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read().decode()


def test_http_sidecar_endpoints(tmp_path: Path) -> None:
    store = KVBlockStore(
        StoreConfig(
            gpu_bytes=128,
            cpu_bytes=128,
            block_size_bytes=64,
            nvme_bytes=0,
            nvme_dir=None,
        )
    )
    server = make_server(store, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    host, port = server.server_address[:2]
    base = f"http://{host}:{port}"
    thread.start()
    try:
        status, content_type, body = _request(f"{base}/healthz")
        assert status == 200
        assert content_type == "application/json"
        assert json.loads(body)["ready"] is True

        status, _, body = _request(f"{base}/stats")
        assert status == 200
        assert json.loads(body)["total_blocks"] == 0

        status, content_type, body = _request(f"{base}/metrics")
        assert status == 200
        assert content_type.startswith("text/plain")
        assert "hybrid_kv_tier_used_bytes" in body

        status, _, body = _request(f"{base}/missing")
        assert status == 404
        assert json.loads(body)["error"] == "not found"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        store.close()
