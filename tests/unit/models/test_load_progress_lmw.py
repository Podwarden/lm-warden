"""The load-progress routes behind lmw (MR4b-2): the snapshots come from lmw
(``GET /internal/v1/load-progress[/<id>]``, the stand-in in
tests/unit/runtime/fake_lmw.py); the route adds ``layout`` from the model row
and ``vitals.gpu_mem_total_mib`` from the GPU probe once per load, and
serialises through ``LoadProgressOut``.
"""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from app.models.schemas import LoadProgressOut
from app.runtime.engine.lmw_driver import LmwSubprocessDriver
from app.runtime.lmw_supervisor import LmwSupervisor
from app.system import lmw_internal
from tests.conftest import csrf_header, jwt_login, seed_admin_user
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "ef" * 32


@pytest.fixture(autouse=True)
def _no_real_gpu_probe_in_lifespan(monkeypatch):
    monkeypatch.setattr("app.runtime.stats_sampler.query_gpus", AsyncMock(return_value=[]))


class _FakeGpu:
    def __init__(self, index: int, memory_total_mib: int) -> None:
        self.index = index
        self.memory_total_mib = memory_total_mib


class _FakeSnap:
    def __init__(self, gpus: list[_FakeGpu]) -> None:
        self.gpus = gpus


class _FakeProbe:
    def __init__(self, gpus: list[_FakeGpu], *, error: bool = False) -> None:
        self._gpus = gpus
        self._error = error
        self.calls = 0

    async def get(self) -> _FakeSnap:
        self.calls += 1
        if self._error:
            raise RuntimeError("nvidia-smi exploded")
        return _FakeSnap(self._gpus)


@pytest.fixture
def lmw(client, monkeypatch) -> Any:
    """The app behind lmw: an ``LmwSupervisor`` over the fake lmw."""
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    settings = client.app.state.settings
    before = client.app.state.supervisor
    client.app.state.supervisor = LmwSupervisor(
        settings, driver=LmwSubprocessDriver(log_dir=str(settings.logs_dir))
    )
    yield fake
    client.app.state.supervisor = before


def _model(client, tmp_data_dir, probe: _FakeProbe) -> tuple[dict[str, str], str]:
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0, 1, 2, 3])
    auth = jwt_login(client)
    client.app.state.gpu_probe_cache = probe
    r = client.post(
        "/api/models",
        json={
            "served_model_name": "tp2dp2",
            "hf_repo": "Qwen/Qwen3-8B",
            "gpu_indices": [0, 1, 2, 3],
            "tensor_parallel_size": 2,
            "data_parallel_size": 2,
        },
        headers={**auth, **csrf_header(client)},
    )
    assert r.status_code == 201, r.text
    return auth, r.json()["id"]


def _step(key: str, label: str, **kw: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "key": key,
        "label": label,
        "status": "pending",
        "count": None,
        "total": None,
        "detail": None,
        "duration_s": None,
        "elapsed_s": None,
        "usual_s": None,
    }
    out.update(kw)
    return out


# What lmw answers for a stalled vLLM load (the MR4b-1 raw snapshot: datetimes
# as ``isoformat``, ``layout`` and the GPU total null), recorded from the Python
# ``build_snapshot`` it was ported from: started 10:00:00 at monotonic 100.0,
# polled at 430.5 (10:05:30), stalled 310 s, usual 600 s (WEIGHTS 120 s), two
# vitals samples.
_RAW_SNAPSHOT: dict[str, Any] = {
    "model_id": "MODEL",
    "backend": "vllm",
    "state": "stalled",
    "current_step": "Start engine",
    "elapsed_s": 330.5,
    "stalled_for_s": 310.0,
    "reason": "no progress for 5 min",
    "hint": "still capturing",
    "give_up_at": "2026-12-08T10:20:00+00:00",
    "ready_eta": "2026-12-08T10:09:59.500000+00:00",
    "usual_total_s": 600.0,
    "layout": None,
    "steps": [
        _step("START", "Start engine", status="stalled", elapsed_s=330.5),
        _step("WEIGHTS", "Load weights", usual_s=120.0),
        _step("COMPILE", "Compile kernels"),
        _step("KV", "Size KV cache"),
        _step("TUNE", "Tune kernels"),
        _step("GRAPHS", "Capture CUDA graphs"),
        _step("WARMUP", "Warm-up request"),
    ],
    "vitals": {
        "gpu_mem_supported": True,
        "gpu_mem_total_mib": None,
        "last_log_age_s": None,
        "last_log_line": None,
        "log_quiet_normal": False,
        "series": [
            {"t_s": 1.0, "cpu_cores": None, "gpu_mem_mib": 100},
            {"t_s": 6.0, "cpu_cores": 1.0, "gpu_mem_mib": 900},
        ],
    },
}


def _raw(model_id: str, generation: int, *, dp_size: int = 2) -> dict[str, Any]:
    """What lmw answers: the raw snapshot plus the generation and the DP size."""
    raw = copy.deepcopy(_RAW_SNAPSHOT)
    raw["model_id"] = model_id
    raw["generation"] = generation
    raw["dp_size"] = dp_size
    return raw


def _expected(raw: dict[str, Any], *, layout: str | None, total: int | None) -> dict[str, Any]:
    snap = {k: v for k, v in raw.items() if k not in ("generation", "dp_size")}
    snap["layout"] = layout
    snap["vitals"] = {**snap["vitals"], "gpu_mem_total_mib": total}
    return LoadProgressOut(**snap).model_dump(mode="json")


def test_routes_read_lmw_and_add_layout_and_gpu_total_once(tmp_data_dir, client, lmw):
    probe = _FakeProbe([_FakeGpu(i, 24000) for i in range(4)])
    auth, model_id = _model(client, tmp_data_dir, probe)
    raw = _raw(model_id, 3)
    lmw.progress[model_id] = raw
    want = _expected(raw, layout="2 replicas × TP2", total=96000)

    r = client.get("/api/models/load-progress", headers=auth)
    assert r.status_code == 200, r.text
    assert r.json() == [want]
    for _ in range(2):
        r = client.get(f"/api/models/{model_id}/load-progress", headers=auth)
        assert r.status_code == 200, r.text
        assert r.json() == want
    assert probe.calls == 1, "the GPU probe runs once per load, not per poll"

    # A new load (generation) probes again.
    lmw.progress[model_id] = _raw(model_id, 4, dp_size=1)
    r = client.get(f"/api/models/{model_id}/load-progress", headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["layout"] == "TP2"
    assert r.json()["vitals"]["gpu_mem_total_mib"] == 96000
    assert probe.calls == 2


def test_failed_gpu_probe_gives_none_and_is_not_retried(tmp_data_dir, client, lmw):
    # Ported from test_load_progress_api.py: a failed probe is remembered for
    # the load, not retried each poll.
    probe = _FakeProbe([], error=True)
    auth, model_id = _model(client, tmp_data_dir, probe)
    lmw.progress[model_id] = _raw(model_id, 1)
    for _ in range(3):
        r = client.get(f"/api/models/{model_id}/load-progress", headers=auth)
        assert r.status_code == 200, r.text
        assert r.json()["vitals"]["gpu_mem_total_mib"] is None
    assert probe.calls == 1, "a failed probe must be remembered, not retried each poll"


def test_partial_gpu_probe_gives_none_not_a_short_sum(tmp_data_dir, client, lmw):
    # Ported from test_load_progress_api.py: the model is on GPUs 0-3, but the
    # probe only reports GPU 0.
    probe = _FakeProbe([_FakeGpu(0, 192000)])
    auth, model_id = _model(client, tmp_data_dir, probe)
    lmw.progress[model_id] = _raw(model_id, 1)
    r = client.get(f"/api/models/{model_id}/load-progress", headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["vitals"]["gpu_mem_total_mib"] is None


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("timed out"),
        httpx.Response(500, json={"detail": "boom"}),
        httpx.Response(200, json={"not": "a list"}),
    ],
    ids=["refused", "timeout", "500", "bad-body"],
)
def test_progress_routes_degrade_when_lmw_down(tmp_data_dir, client, lmw, answer):
    probe = _FakeProbe([_FakeGpu(i, 24000) for i in range(4)])
    auth, model_id = _model(client, tmp_data_dir, probe)
    lmw.progress[model_id] = _raw(model_id, 1)
    lmw.progress_answer = answer
    r = client.get("/api/models/load-progress", headers=auth)
    assert (r.status_code, r.json()) == (200, [])
    r = client.get(f"/api/models/{model_id}/load-progress", headers=auth)
    assert (r.status_code, r.json()) == (404, {"detail": "no active load"})


def test_a_malformed_snapshot_is_skipped_not_a_500(tmp_data_dir, client, lmw):
    probe = _FakeProbe([_FakeGpu(i, 24000) for i in range(4)])
    auth, model_id = _model(client, tmp_data_dir, probe)
    good = _raw(model_id, 1)
    lmw.progress[model_id] = good
    lmw.progress["zz-broken"] = {"model_id": "zz-broken", "state": "???"}
    r = client.get("/api/models/load-progress", headers=auth)
    assert r.status_code == 200, r.text
    assert [s["model_id"] for s in r.json()] == [model_id]
    r = client.get("/api/models/zz-broken/load-progress", headers=auth)
    assert (r.status_code, r.json()) == (404, {"detail": "no active load"})


def test_progress_reads_use_a_short_timeout():
    assert lmw_internal.PROGRESS_TIMEOUT_S <= 2.0
