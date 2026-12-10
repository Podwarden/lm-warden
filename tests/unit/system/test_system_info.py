"""Unit tests for the /api/system/info route and its 60 s cache (#148).

The payload itself is lmw's (lmw/src/sysinfo.rs, pinned by gpu_golden.rs's
``system/*`` cases); these drive the real FastAPI app with the collector shimmed
via ``SystemInfoCache``'s injectable ``collector`` argument.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.system.system_info import SystemInfoCache
from tests.conftest import jwt_login, seed_admin_user

# ---------------------------------------------------------------------------
# SystemInfoCache tests
# ---------------------------------------------------------------------------


class TestSystemInfoCache:
    def test_collapses_within_ttl(self):
        invocations = {"n": 0}

        def collector():
            invocations["n"] += 1
            return {"n": invocations["n"]}

        # Frozen clock — every call sees t=0, so cache should hold forever
        # within the 60s window.
        cache = SystemInfoCache(ttl=60.0, clock=lambda: 0.0, collector=collector)
        for _ in range(5):
            cache.get()
        assert invocations["n"] == 1
        assert cache.invocations == 1

    def test_re_runs_after_ttl(self):
        invocations = {"n": 0}

        def collector():
            invocations["n"] += 1
            return {"n": invocations["n"]}

        t = {"now": 0.0}
        cache = SystemInfoCache(ttl=60.0, clock=lambda: t["now"], collector=collector)
        cache.get()
        t["now"] = 61.0
        cache.get()
        assert invocations["n"] == 2

    def test_returns_payload_dict(self):
        cache = SystemInfoCache(ttl=60.0, clock=lambda: 0.0, collector=lambda: {"hello": "world"})
        assert cache.get() == {"hello": "world"}


# ---------------------------------------------------------------------------
# Route-level tests — JWT gate + cache wiring + JSON contract.
# ---------------------------------------------------------------------------


def _seed_done(db_path: Path) -> None:
    seed_admin_user(db_path, allowed_gpu_indices=[0])


def _jwt_auth(client) -> dict[str, str]:
    return jwt_login(client)


def test_system_info_requires_jwt(tmp_data_dir: Path, client) -> None:
    client.get("/healthz")
    _seed_done(tmp_data_dir / "vllm-warden.db")

    r = client.get("/api/system/info")
    assert r.status_code == 401


def test_system_info_returns_full_payload(tmp_data_dir: Path, client) -> None:
    """Inject a stub collector via the cache → assert the full contract."""
    client.get("/healthz")
    _seed_done(tmp_data_dir / "vllm-warden.db")

    stub_payload: dict[str, Any] = {
        "cpu": {
            "model": "AMD EPYC 7402P 24-Core Processor",
            "physical_cores": 24,
            "threads": 48,
        },
        "ram": {"total_mb": 257812},
        "gpus": [
            {
                "index": 0,
                "name": "NVIDIA RTX A4000",
                "vram_total_mb": 16376,
                "driver_version": "550.54.15",
                "cuda_version": "12.4",
            },
        ],
        "os": {"name": "Ubuntu", "version": "22.04.4 LTS", "kernel": "6.8.0-49-generic"},
        "docker": {"version": "27.3.1", "runtime": "nvidia", "available": True},
    }
    client.app.state.system_info_cache = SystemInfoCache(
        ttl=60.0, clock=lambda: 0.0, collector=lambda: stub_payload
    )

    auth = _jwt_auth(client)
    r = client.get("/api/system/info", headers=auth)
    assert r.status_code == 200
    assert r.json() == stub_payload


def test_system_info_collapses_via_cache(tmp_data_dir: Path, client) -> None:
    """Two requests within the TTL hit the collector exactly once."""
    client.get("/healthz")
    _seed_done(tmp_data_dir / "vllm-warden.db")

    invocations = {"n": 0}

    def collector():
        invocations["n"] += 1
        return {
            "cpu": {"model": "x", "physical_cores": 1, "threads": 1},
            "ram": {"total_mb": 0},
            "gpus": [],
            "os": {"name": "x", "version": "x", "kernel": "x"},
            "docker": {"version": None, "runtime": None, "available": False},
        }

    client.app.state.system_info_cache = SystemInfoCache(
        ttl=60.0, clock=lambda: 0.0, collector=collector
    )
    auth = _jwt_auth(client)
    for _ in range(3):
        r = client.get("/api/system/info", headers=auth)
        assert r.status_code == 200
    assert invocations["n"] == 1


def test_system_info_no_gpu_returns_empty_list(tmp_data_dir: Path, client) -> None:
    """Dev box without NVIDIA: gpus=[] and docker.available=false; HTTP 200."""
    client.get("/healthz")
    _seed_done(tmp_data_dir / "vllm-warden.db")

    client.app.state.system_info_cache = SystemInfoCache(
        ttl=60.0,
        clock=lambda: 0.0,
        collector=lambda: {
            "cpu": {"model": "Apple M3", "physical_cores": 8, "threads": 8},
            "ram": {"total_mb": 24576},
            "gpus": [],
            "os": {"name": "Darwin", "version": "unknown", "kernel": "23.4.0"},
            "docker": {"version": None, "runtime": None, "available": False},
        },
    )
    auth = _jwt_auth(client)
    r = client.get("/api/system/info", headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert body["gpus"] == []
    assert body["docker"]["available"] is False
