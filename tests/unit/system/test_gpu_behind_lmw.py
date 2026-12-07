"""The GPU and system readers behind ``lmw`` (``VW_BEHIND_LMW=1``).

Each reader asks lmw's internal API instead of probing in-process, rebuilds the
answer into the value it returned before, and degrades (never raises) when the
API does not answer. Without ``VW_BEHIND_LMW`` it runs its own probe, unchanged.
The stub API answers with the golden vectors lmw is held to
(tests/fixtures/gpu_probe/expected/).
"""

from __future__ import annotations

import dataclasses
import json
import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.models.capacity import UnifiedCapacity
from app.system import gpu, gpu_nvml, lmw_internal, system_info
from app.system.apple import memory as apple_memory

SECRET = "cd" * 32
URL = "http://127.0.0.1:9"
EXPECTED = Path(__file__).resolve().parents[2] / "fixtures" / "gpu_probe" / "expected"
HEALTH = {"state": "ok", "error": None, "since": 10.0, "checked_at": 20.0}


def _expected(case: str) -> dict[str, Any]:
    return json.loads((EXPECTED / f"{case}.json").read_text())


# The answer lmw gives for each path, from the golden vectors.
ANSWERS: dict[str, Any] = {
    "gpu/snapshot": _expected("two_cards_nvml")["gpu/snapshot"],
    "gpu/gpus": _expected("two_cards_nvml")["gpu/gpus"],
    "gpu/nvml": _expected("two_cards_nvml")["gpu/nvml"],
    "system/gpus": _expected("two_cards_nvml")["system/gpus"],
    "system/info": _expected("sysinfo_full")["system/info"],
    "apple/capacity": _expected("apple_m1")["apple/capacity"],
    "apple/memory": _expected("apple_memory")["apple/memory"],
}


async def _snapshot() -> Any:
    return await gpu.query_gpu_snapshot()


async def _gpus() -> Any:
    return await gpu.query_gpus()


async def _nvml() -> Any:
    return await gpu_nvml.snapshot()


async def _nvml_blocking() -> Any:
    return gpu_nvml.snapshot_blocking()


async def _info() -> Any:
    return system_info.collect_system_info()


async def _sys_gpus() -> Any:
    return system_info.collect_gpus()


async def _capacity() -> Any:
    return await gpu._apple_capacity()


async def _memory() -> Any:
    return apple_memory.memory_pressure()


# (reader, path, degraded value)
READERS = [
    (_snapshot, "gpu/snapshot", None),  # the degraded snapshot carries the reason
    (_gpus, "gpu/gpus", []),
    (_nvml, "gpu/nvml", None),
    (_nvml_blocking, "gpu/nvml", None),
    (_info, "system/info", system_info.DEGRADED_SYSTEM_INFO),
    (_sys_gpus, "system/gpus", []),
    (_capacity, "apple/capacity", UnifiedCapacity(memsize=None)),
    (_memory, "apple/memory", apple_memory.MemoryPressure()),
]
READER_IDS = [f"{r.__name__}" for r, _, _ in READERS]


def _as_json(value: Any) -> Any:
    if isinstance(value, list):
        return [_as_json(v) for v in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


@pytest.fixture
def behind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    monkeypatch.setenv("LMW_INTERNAL_URL", URL)
    monkeypatch.setenv("LMW_INTERNAL_SECRET", SECRET)
    lmw_internal.take_env()


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """lmw's internal API, answering every path from ANSWERS."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        path = req.url.path.removeprefix("/internal/v1/")
        return httpx.Response(200, json={"result": ANSWERS[path], "gpu_probe_health": HEALTH})

    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(handler))
    return seen


@pytest.fixture
def refused(behind, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("LMW_INTERNAL_URL", f"http://127.0.0.1:{port}")
    lmw_internal.take_env()


async def test_standalone_when_not_behind_lmw(stub):
    """Env unset: today's in-process path (the conftest's absent nvidia-smi)."""
    snap = await gpu.query_gpu_snapshot()
    assert snap.probe_error == "nvidia-smi not found"
    assert await gpu.query_gpus() == []
    assert await gpu_nvml.snapshot() is None
    assert stub == []


@pytest.mark.parametrize(("reader", "path", "_degraded"), READERS, ids=READER_IDS)
async def test_behind_lmw_uses_internal_api(behind, stub, reader, path, _degraded):
    got = await reader()
    assert len(stub) == 1
    assert stub[0].url.path == f"/internal/v1/{path}"
    assert stub[0].headers["authorization"] == f"Bearer {SECRET}"
    assert _as_json(got) == ANSWERS[path]


async def test_behind_lmw_rebuilds_dataclasses(behind, stub):
    snap = await gpu.query_gpu_snapshot()
    assert isinstance(snap, gpu.GpuSnapshot)
    assert all(isinstance(g, gpu.GpuLive) for g in snap.gpus)
    assert all(isinstance(a, gpu.GpuComputeApp) for a in snap.apps)
    assert isinstance(snap.gpus[0].nvlink, gpu.NvlinkStatus)
    assert isinstance(snap.gpus[0].throttle, gpu.ThrottleReasons)
    assert isinstance(snap.topology, gpu.GpuTopology)
    infos = await gpu.query_gpus()
    assert infos and all(isinstance(g, gpu.GpuInfo) for g in infos)
    assert isinstance(await gpu._apple_capacity(), UnifiedCapacity)
    assert isinstance(apple_memory.memory_pressure(), apple_memory.MemoryPressure)


async def test_apple_budget_behind_lmw(behind, stub):
    cap = UnifiedCapacity(**ANSWERS["apple/capacity"])
    assert await gpu._apple_budget_mib() == cap.device_budget // 2**20


def test_health_mirror_updated_from_envelope(behind, stub):
    system_info.collect_gpus()
    assert gpu.gpu_probe_health().as_dict() == HEALTH


@pytest.mark.parametrize(("reader", "_path", "_degraded"), READERS, ids=READER_IDS)
async def test_behind_lmw_never_imports_lmw_gpu(
    behind, stub, monkeypatch, reader, _path, _degraded
):
    gpu_nvml.reset()  # not pinned: the first NVML use would import the extension

    def boom() -> Any:
        pytest.fail("lmw_gpu imported behind lmw")

    async def no_smi(*_a: Any, **_k: Any) -> Any:
        pytest.fail("nvidia-smi run behind lmw")

    monkeypatch.setattr(gpu_nvml, "_load_extension", boom)
    monkeypatch.setattr(gpu, "_run_nvidia_smi", no_smi)
    monkeypatch.setattr(gpu, "_run_ioreg", no_smi)
    monkeypatch.setattr(
        system_info, "_run_subprocess", lambda *_a: pytest.fail("subprocess behind lmw")
    )
    await reader()


@pytest.mark.parametrize(("reader", "_path", "degraded"), READERS, ids=READER_IDS)
async def test_connection_refused_degrades(refused, reader, _path, degraded):
    gpu._record_primary_probe("ok", None)
    before = gpu.gpu_probe_health().as_dict()
    got = await reader()
    if reader is _snapshot:
        assert got == gpu.GpuSnapshot(
            gpus=[], apps=[], probe_error="GPU probe unavailable: connection refused", topology=None
        )
    else:
        assert got == degraded
    assert gpu.gpu_probe_health().as_dict() == before


async def test_url_missing_degrades_with_one_warning(monkeypatch, caplog):
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    with caplog.at_level("WARNING", logger="app.system.lmw_internal"):
        snap = await gpu.query_gpu_snapshot()
        assert await gpu.query_gpus() == []
    assert snap.probe_error == "GPU probe unavailable: LMW_INTERNAL_URL not set"
    assert len(caplog.records) == 1


async def test_unexpected_shape_is_a_bad_response(behind, monkeypatch):
    monkeypatch.setattr(
        lmw_internal,
        "_transport",
        httpx.MockTransport(
            lambda req: httpx.Response(
                200, json={"result": {"gpus": [{"nope": 1}]}, "gpu_probe_health": HEALTH}
            )
        ),
    )
    snap = await gpu.query_gpu_snapshot()
    assert snap.probe_error == "GPU probe unavailable: bad response"


def test_healthz_survives_internal_api_down(refused, client):
    """Review Focus 5: /healthz stays 200 with the last-known GPU state, and
    /api/system/gpus stays 200 with no cards."""
    from tests.conftest import jwt_login, seed_admin_user

    gpu._record_primary_probe("failing", "nvidia-smi exit 9: driver gone")
    last = gpu.gpu_probe_health().as_dict()
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["gpu"] == last

    seed_admin_user(Path(client.app.state.settings.db_path), allowed_gpu_indices=[0])
    res = client.get("/api/system/gpus", headers=jwt_login(client))
    assert res.status_code == 200
    assert res.json()["gpus"] == []
    assert gpu.gpu_probe_health().as_dict() == last


def test_one_probe_cache_for_every_reader():
    """models, header, stress and system all read the same _ProbeCache."""
    from app.header import routes_api as header_routes
    from app.stress import routes_api as stress_routes
    from app.system import routes_gpus
    from app.system.routes_gpus import _ProbeCache, probe_cache

    state = SimpleNamespace()
    first = probe_cache(state)
    assert isinstance(first, _ProbeCache)
    assert probe_cache(state) is first
    request = SimpleNamespace(app=SimpleNamespace(state=state))
    assert routes_gpus._get_cache(request) is first
    assert header_routes._get_cache(request) is first
    assert stress_routes._probe_cache(state) is first


def test_no_lazy_probe_cache_left():
    """Every reader goes through probe_cache: no other module builds one."""
    root = Path(__file__).resolve().parents[3] / "app"
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if "_ProbeCache()" in p.read_text() and p.name != "routes_gpus.py"
    ]
    assert offenders == []


def _model(**extra_env: str) -> SimpleNamespace:
    return SimpleNamespace(
        gpu_indices=[0],
        tensor_parallel_size=1,
        data_parallel_size=1,
        extra_env=extra_env,
        kv_store=False,
    )


def test_engine_env_excludes_internal_secret(monkeypatch):
    from app.runtime.backends.llamacpp.env import build_llamacpp_env
    from app.runtime.backends.vllm.env import build_subprocess_env

    # Left in os.environ on purpose: the engine env is built verbatim, so even a
    # secret still in the environment never reaches it.
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    monkeypatch.setenv("LMW_INTERNAL_URL", URL)
    monkeypatch.setenv("LMW_INTERNAL_SECRET", SECRET)
    envs = [
        build_subprocess_env(_model(), hf_token="hf_x", hf_cache_dir="/hf"),
        build_llamacpp_env(_model()),
        build_llamacpp_env(_model(), profile="apple"),
    ]
    for env in envs:
        assert "LMW_INTERNAL_SECRET" not in env
        assert "LMW_INTERNAL_URL" not in env
        assert SECRET not in env.values()


async def test_missing_field_is_a_bad_response(behind, monkeypatch, caplog):
    row = dict(ANSWERS["gpu/gpus"][0])
    del row["power_w"]
    monkeypatch.setattr(
        lmw_internal,
        "_transport",
        httpx.MockTransport(
            lambda req: httpx.Response(200, json={"result": [row], "gpu_probe_health": HEALTH})
        ),
    )
    with caplog.at_level("WARNING", logger="app.system.lmw_internal"):
        assert await gpu.query_gpus() == []
    assert caplog.records[0].getMessage() == "lmw internal API unavailable: bad response"


def test_degraded_system_info_is_not_cached(refused):
    """lmw down: the placeholders are served but not kept for the 60 s TTL."""
    cache = system_info.SystemInfoCache(ttl=60.0, clock=lambda: 0.0)
    first = cache.get()
    assert first == system_info.DEGRADED_SYSTEM_INFO
    assert isinstance(first, system_info.DegradedSystemInfo)
    assert cache.get() == system_info.DEGRADED_SYSTEM_INFO
    assert cache.invocations == 2


def test_genuine_answer_matching_the_placeholders_is_cached(behind, monkeypatch):
    """lmw answered, and its answer happens to be every placeholder (a host
    whose probes all fail): it is cached like any answer, not taken for lmw
    being down."""
    import copy

    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        result = copy.deepcopy(system_info.DEGRADED_SYSTEM_INFO)
        return httpx.Response(200, json={"result": result, "gpu_probe_health": HEALTH})

    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(handler))
    cache = system_info.SystemInfoCache(ttl=60.0, clock=lambda: 0.0)
    first = cache.get()
    assert first == system_info.DEGRADED_SYSTEM_INFO
    assert not isinstance(first, system_info.DegradedSystemInfo)
    assert cache.get() == system_info.DEGRADED_SYSTEM_INFO
    assert cache.invocations == 1
    assert len(seen) == 1


def test_standalone_answer_matching_the_placeholders_is_cached():
    """Not behind lmw: an all-placeholder answer is cached, as before this MR."""
    import copy

    cache = system_info.SystemInfoCache(
        ttl=60.0,
        clock=lambda: 0.0,
        collector=lambda: copy.deepcopy(system_info.DEGRADED_SYSTEM_INFO),
    )
    cache.get()
    cache.get()
    assert cache.invocations == 1


def test_real_system_info_is_still_cached(behind, stub):
    cache = system_info.SystemInfoCache(ttl=60.0, clock=lambda: 0.0)
    assert cache.get() == ANSWERS["system/info"]
    assert cache.get() == ANSWERS["system/info"]
    assert cache.invocations == 1
    assert len(stub) == 1


def test_stalled_internal_api_does_not_block_healthz(behind, monkeypatch, client):
    """/api/system/info waits on lmw off the event loop: /healthz answers meanwhile."""
    import threading
    import time

    from tests.conftest import jwt_login, seed_admin_user

    received = threading.Event()
    release = threading.Event()
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)

    def stall() -> None:
        # Stalls the system/info call only. Other internal calls the app makes meanwhile
        # (behind lmw the watchdog's boot tick POSTs engines/sweep-logs) get an answer, so
        # they neither take the stall nor leave system/info queued behind them.
        while not release.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            with conn:
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                if b"/internal/v1/system/info" in data.split(b"\r\n", 1)[0]:
                    received.set()
                    release.wait(10)  # then close without answering
                    return
                body = b'{"rotated": 0}'
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n"
                    b"content-length: %d\r\nconnection: close\r\n\r\n%s" % (len(body), body)
                )

    server = threading.Thread(target=stall, daemon=True)
    server.start()
    monkeypatch.setenv("LMW_INTERNAL_URL", f"http://127.0.0.1:{srv.getsockname()[1]}")
    lmw_internal.take_env()
    seed_admin_user(Path(client.app.state.settings.db_path), allowed_gpu_indices=[0])
    headers = jwt_login(client)
    client.app.state.system_info_cache = system_info.SystemInfoCache(ttl=0.0)

    info: dict[str, Any] = {}

    def ask_info() -> None:
        info["res"] = client.get("/api/system/info", headers=headers)

    asker = threading.Thread(target=ask_info, daemon=True)
    asker.start()
    try:
        assert received.wait(10), "the internal API never saw the system/info call"
        started = time.monotonic()
        res = client.get("/healthz")
        elapsed = time.monotonic() - started
        assert res.status_code == 200
        assert asker.is_alive(), "system/info should still be waiting on lmw"
        assert elapsed < 2.0
    finally:
        release.set()
        asker.join(10)
        server.join(10)
        srv.close()
    assert info["res"].status_code == 200
    assert info["res"].json() == system_info.DEGRADED_SYSTEM_INFO


def test_health_mirror_is_swapped_not_mutated(behind, stub):
    before = gpu.gpu_probe_health()
    snapshot_before = before.as_dict()
    system_info.collect_gpus()
    after = gpu.gpu_probe_health()
    assert after is not before
    assert before.as_dict() == snapshot_before  # a reader holding the old one sees no mix
    assert after.as_dict() == HEALTH
