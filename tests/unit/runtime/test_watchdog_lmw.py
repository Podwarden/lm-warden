"""Behind ``lmw`` the watchdog restart's orphan reap and the engine-log sweep run in
``lmw`` (slice 1 MR5a).

``_restart`` still samples ``doomed_pids`` before its force-unload, then asks
``POST models/<id>/reap-orphans`` instead of building ``engine_ownership`` and
calling ``reap_orphan_gpu_holders`` and ``wait_for_gpu_release`` itself; the
watchdog loop stops calling ``_sweep_engine_logs`` (lmw has its own tick). The
rollback path (the Python ``Supervisor``) is pinned by test_engine_watchdog.py
and test_supervisor_sweep.py, unchanged.

A stand-in for the route is served through ``lmw_internal._transport``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.runtime import watchdog as wd
from app.runtime.lmw_supervisor import LmwSupervisor
from app.system import lmw_internal

SECRET = "cd" * 32
URL = "http://127.0.0.1:9"
STILL_HELD = "watchdog: VRAM still held after killing %s; reloading anyway"


class _Handle:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode = None


class _FakeLmwSup(LmwSupervisor):
    """An ``LmwSupervisor`` (so ``behind_lmw`` holds) with only the roles ``_restart``
    uses, in memory: no model table in lmw is asked."""

    def __init__(self, pid: int | None = None) -> None:  # no super().__init__: no lmw
        self._handles: dict[str, _Handle] = {}
        self._gen: dict[str, int] = {}
        self._runners: dict[str, Any] = {}
        self._held: dict[str, str] = {}
        self.unloads: list[tuple[str, bool]] = []
        if pid is not None:
            self._handles["m1"] = _Handle(pid)

    def claim(self, model_id: str, holder: str) -> str | None:  # type: ignore[override]
        current = self._held.get(model_id)
        if current is None or current == holder:
            self._held[model_id] = holder
            return None
        return current

    def release_claim(self, model_id: str, holder: str) -> None:  # type: ignore[override]
        if self._held.get(model_id) == holder:
            del self._held[model_id]

    def get_pid(self, model_id: str) -> int | None:  # type: ignore[override]
        h = self._handles.get(model_id)
        return h.pid if h else None

    def get_generation(self, model_id: str) -> int:  # type: ignore[override]
        return self._gen.get(model_id, 0)

    def is_running(self, model_id: str) -> bool:  # type: ignore[override]
        return model_id in self._handles

    def register_load_runner(self, model_id: str, task: Any) -> None:  # type: ignore[override]
        self._runners[model_id] = task

    async def unload(self, model_id: str, *, force: bool = False) -> None:  # type: ignore[override]
        self.unloads.append((model_id, force))
        self._handles.pop(model_id, None)


class _NullDB:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *a: Any) -> bool:
        return False


class _Route:
    """``POST models/<id>/reap-orphans``: records each request, answers ``answer``
    (a dict for 200 JSON, an int for that status, an exception to raise)."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.requests: list[httpx.Request] = []

    def transport(self) -> httpx.MockTransport:
        def handle(req: httpx.Request) -> httpx.Response:
            self.requests.append(req)
            if isinstance(self.answer, BaseException):
                raise self.answer
            if isinstance(self.answer, int):
                return httpx.Response(self.answer, json={"detail": "reap failed"})
            return httpx.Response(200, json=self.answer)

        return httpx.MockTransport(handle)

    def bodies(self) -> list[Any]:
        return [json.loads(r.content) for r in self.requests]


@pytest.fixture
def lmw(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.reset()

    def serve(answer: Any) -> _Route:
        route = _Route(answer)
        monkeypatch.setattr(lmw_internal, "_transport", route.transport())
        return route

    yield serve
    lmw_internal.reset()


def _wire(monkeypatch: pytest.MonkeyPatch, sup: Any) -> tuple[list[Any], Any, Any]:
    """Every ``_restart`` collaborator but the reap faked; the Python reaper's three
    steps fail the test if they run. Returns (start_engine calls, app_state, settings)."""
    starts: list[Any] = []

    class FakeRepo:
        def __init__(self, db: Any) -> None:
            pass

        async def get(self, mid: str) -> Any:
            return SimpleNamespace(id=mid, prior_status="loaded", status="loaded")

        async def update_status(self, mid: str, status: str, last_error: Any = None) -> None:
            pass

        async def set_prior_status(self, mid: str, prior: Any) -> None:
            pass

    async def fake_start_engine(*a: Any, **k: Any) -> None:
        starts.append(a)

    def python_reaper(*a: Any, **k: Any) -> Any:
        raise AssertionError("behind lmw the Python reaper must not run")

    monkeypatch.setattr(wd, "open_db", lambda *a, **k: _NullDB())
    monkeypatch.setattr(wd, "ModelRepo", FakeRepo)
    monkeypatch.setattr(wd, "engine_ownership", python_reaper)
    monkeypatch.setattr(wd, "reap_orphan_gpu_holders", python_reaper)
    monkeypatch.setattr(wd, "wait_for_gpu_release", python_reaper)
    monkeypatch.setattr("app.models.routes_api.start_engine", fake_start_engine)
    app_state = SimpleNamespace(
        supervisor=sup,
        port_allocator=SimpleNamespace(allocate=lambda: 10000, release=lambda p: None),
    )
    return starts, app_state, SimpleNamespace(db_path="x.db")


@pytest.fixture(autouse=True)
def _clean_ledger():
    wd._WRAPPER_PIDS.clear()
    yield
    wd._WRAPPER_PIDS.clear()


# ---- _restart behind lmw ------------------------------------------------------------


async def test_restart_asks_lmw_to_reap_with_the_pids_sampled_before_the_unload(monkeypatch, lmw):
    route = lmw({"killed": [], "declined": [], "released": True})
    wd.record_wrapper_pid("m1", 1001)  # a ledger entry still counts, as today
    sup = _FakeLmwSup(pid=800137)
    starts, app_state, settings = _wire(monkeypatch, sup)

    out = await wd._restart(settings, app_state, "m1", None)

    assert sup.unloads == [("m1", True)]
    assert len(route.requests) == 1
    req = route.requests[0]
    assert req.method == "POST"
    assert req.url.path == "/internal/v1/models/m1/reap-orphans"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    doomed = route.bodies()[0]["doomed_pids"]
    assert 800137 in doomed, "the wrapper pid read before the unload must reach lmw"
    assert 1001 in doomed
    assert len(starts) == 1, "the reload still runs"
    assert out == "loaded"


async def test_restart_quotes_the_model_id_in_the_path(monkeypatch, lmw):
    route = lmw({"killed": [], "declined": [], "released": True})
    sup = _FakeLmwSup()
    _, app_state, settings = _wire(monkeypatch, sup)

    await wd._restart(settings, app_state, "org/m 1", None)

    assert route.requests[0].url.raw_path == b"/internal/v1/models/org%2Fm%201/reap-orphans"


async def test_vram_still_held_is_logged_from_lmws_answer(monkeypatch, lmw, caplog):
    lmw({"killed": [4143676, 4143677], "declined": [], "released": False})
    sup = _FakeLmwSup(pid=800137)
    starts, app_state, settings = _wire(monkeypatch, sup)

    with caplog.at_level(logging.ERROR, logger=wd.logger.name):
        await wd._restart(settings, app_state, "m1", None)

    held = [r for r in caplog.records if r.msg == STILL_HELD]
    assert len(held) == 1, [r.getMessage() for r in caplog.records]
    assert held[0].levelno == logging.ERROR
    assert held[0].getMessage() == (
        "watchdog: VRAM still held after killing [4143676, 4143677]; reloading anyway"
    )
    assert len(starts) == 1, "reloading anyway"


@pytest.mark.parametrize(
    "answer",
    [
        {"killed": [4143676], "declined": [], "released": True},
        {
            "killed": [],
            "declined": ["pid 9: session=9 not one of ours; 1 MiB; x"],
            "released": True,
        },
        # released false with nothing killed cannot come from lmw; it is not "still held"
        {"killed": [], "declined": [], "released": False},
    ],
)
async def test_no_vram_line_unless_killed_and_not_released(monkeypatch, lmw, caplog, answer):
    lmw(answer)
    _, app_state, settings = _wire(monkeypatch, _FakeLmwSup(pid=800137))

    with caplog.at_level(logging.DEBUG):
        out = await wd._restart(settings, app_state, "m1", None)

    assert not [r for r in caplog.records if r.msg == STILL_HELD]
    assert out == "loaded"


@pytest.mark.parametrize(
    "answer",
    [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        500,
        401,
        {"killed": "x", "declined": [], "released": True},
        {"declined": [], "released": True},
        {"killed": [], "declined": [], "released": "yes"},
    ],
    ids=["refused", "timeout", "500", "401", "bad-killed", "no-killed", "bad-released"],
)
async def test_lmw_unavailable_proceeds_as_with_no_apps(monkeypatch, lmw, caplog, answer):
    lmw(answer)
    starts, app_state, settings = _wire(monkeypatch, _FakeLmwSup(pid=800137))

    with caplog.at_level(logging.WARNING, logger=wd.logger.name):
        out = await wd._restart(settings, app_state, "m1", None)

    assert out == "loaded" and len(starts) == 1, "the reload proceeds, as with no apps"
    mine = [r for r in caplog.records if r.name == wd.logger.name and r.levelno >= logging.WARNING]
    assert len(mine) == 1, [r.getMessage() for r in mine]
    assert "m1" in mine[0].getMessage() and "reap" in mine[0].getMessage()
    assert not [r for r in caplog.records if r.msg == STILL_HELD]


async def test_not_behind_lmw_the_internal_api_down_is_unavailable(monkeypatch):
    """No ``LMW_INTERNAL_URL``: the helper raises ``Unavailable`` (the caller's
    'no apps'), it never reaches the network."""
    monkeypatch.delenv(lmw_internal.ENV_URL, raising=False)
    lmw_internal.reset()
    with pytest.raises(lmw_internal.Unavailable):
        await lmw_internal.reap_orphans("m1", [1234])


def test_reap_timeout_exceeds_lmws_bound():
    """lmw answers within 45 s (the wait for release included); a client that gave
    up first would reload while lmw is still killing."""
    assert lmw_internal.REAP_TIMEOUT_S > 45.0


async def test_reap_answer_parses(monkeypatch, lmw):
    route = lmw({"killed": [7, 8], "declined": ["pid 9: x"], "released": False})
    got = await lmw_internal.reap_orphans("m1", [None, 800137, 1001])
    assert got == lmw_internal.ReapAnswer(killed=[7, 8], declined=["pid 9: x"], released=False)
    assert route.bodies() == [{"doomed_pids": [800137, 1001]}]


# ---- the watchdog loop behind lmw -----------------------------------------------------


async def test_behind_lmw_the_loop_does_not_sweep_engine_logs(monkeypatch):
    """lmw sweeps the engine logs on its own tick; the Python loop must not."""
    calls = {"sweep": 0, "check": 0}
    ticked = asyncio.Event()

    async def fake_live_config(settings: Any) -> dict[str, Any]:
        return {
            "enabled": True,
            "restore_on_boot": False,
            "interval_s": 3600.0,
            "failure_threshold": 3,
            "max_restarts": 3,
        }

    async def fake_sweep(app_state: Any) -> None:
        calls["sweep"] += 1

    async def fake_check(*a: Any) -> None:
        calls["check"] += 1

    async def fake_restart_crashed(*a: Any) -> list[str]:
        ticked.set()
        return []

    monkeypatch.setattr(wd, "live_config", fake_live_config)
    monkeypatch.setattr(wd, "_sweep_engine_logs", fake_sweep)
    monkeypatch.setattr(wd, "check_once", fake_check)
    monkeypatch.setattr(wd, "restart_crashed_models", fake_restart_crashed)

    settings = SimpleNamespace(watchdog_restart_window_s=3600.0)
    app_state = SimpleNamespace(supervisor=_FakeLmwSup())
    task = asyncio.create_task(wd.run_watchdog_forever(settings, app_state))
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(ticked.wait(), timeout=5)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert calls["check"] == 1, "the tick ran"
    assert calls["sweep"] == 0, "behind lmw the Python watchdog must not sweep engine logs"


# ---- the health watch and the restart budget behind lmw (slice 1 MR5b) -----------------

from pathlib import Path  # noqa: E402

from tests.unit.runtime.fake_lmw import FakeLmw  # noqa: E402


def _row(mid: str, status: str = "loaded", prior: str | None = None, backend: str = "vllm") -> Any:
    return SimpleNamespace(
        id=mid,
        status=status,
        prior_status=prior,
        backend=backend,
        served_model_name=f"{mid}-served",
        hf_repo="org/repo",
        gpu_indices=[0],
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        extra_args=[],
        last_error=None,
    )


class _WatchSup(_FakeLmwSup):
    def get_overrides(self, model_id: str) -> dict[str, Any]:  # type: ignore[override]
        return {"max_model_len": 2048}


class _Rig:
    def __init__(self) -> None:
        self.rows: list[Any] = []
        self.writes: list[tuple[Any, ...]] = []
        self.restarts: list[tuple[Any, ...]] = []
        self.evidence: list[tuple[str, dict[str, Any]]] = []
        self.fake = FakeLmw(secret=SECRET)
        self.settings = SimpleNamespace(
            db_path="x.db",
            watchdog_failure_threshold=3,
            watchdog_max_restarts=3,
            watchdog_restart_window_s=3600.0,
            crashes_dir=Path("/crashes"),
        )
        self.app_state = SimpleNamespace(supervisor=_WatchSup(), stress_leases=None)

    def watch_requests(self) -> list[tuple[str, str, Any]]:
        return [r for r in self.fake.requests if r[1].endswith(("health-watch", "restart-budget"))]


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> _Rig:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.reset()
    r = _Rig()
    monkeypatch.setattr(lmw_internal, "_transport", r.fake.transport())

    class Repo:
        def __init__(self, db: Any) -> None:
            pass

        async def list_all(self) -> list[Any]:
            return r.rows

        async def update_status(self, mid: str, status: str, last_error: Any = None) -> None:
            r.writes.append(("update_status", mid, status, last_error))

        async def set_prior_status(self, mid: str, prior: Any) -> None:
            r.writes.append(("set_prior_status", mid, prior))

    async def fake_restart(settings: Any, app_state: Any, mid: str, overrides: Any, **kw: Any):
        r.restarts.append((mid, overrides, kw))
        return "loaded"

    def fake_evidence(settings: Any, mid: str, *, report: dict[str, Any]) -> Path | None:
        r.evidence.append((mid, report))
        return None

    monkeypatch.setattr(wd, "open_db", lambda *a, **k: _NullDB())
    monkeypatch.setattr(wd, "ModelRepo", Repo)
    monkeypatch.setattr(wd, "_restart", fake_restart)
    monkeypatch.setattr(wd, "capture_evidence", fake_evidence)
    monkeypatch.setattr(wd, "prune_crash_dirs", lambda *a, **k: None)

    async def no_probe(*a: Any, **k: Any) -> Any:
        raise AssertionError("behind lmw the Python probe must not run")

    monkeypatch.setattr(wd, "probe_health", no_probe)
    yield r
    lmw_internal.reset()


def _cfg(threshold: int = 3, max_restarts: int = 3) -> dict[str, Any]:
    return {"failure_threshold": threshold, "max_restarts": max_restarts}


def _hw(
    fails: int,
    *,
    healthy: bool = False,
    due: bool = False,
    recovered: bool = False,
    detail: str = "HTTP 500: dead",
) -> dict[str, Any]:
    return {"probed": True, "healthy": healthy, "detail": detail, "fails": fails,
            "due": due, "recovered": recovered}  # fmt: skip


async def _check(rig: _Rig, cfg: dict[str, Any] | None = None) -> tuple[dict, wd.RestartBudget]:
    state: dict[str, int] = {}
    budget = wd.RestartBudget(3, 3600.0)
    await wd.check_once(rig.settings, rig.app_state, state, budget, cfg or _cfg())
    return state, budget


async def test_lmw_probe_logs_todays_lines(rig, caplog):
    rig.rows = [_row("m1")]
    rig.fake.health_watch_answers["m1"] = [_hw(1), _hw(2), _hw(3, due=True)]
    with caplog.at_level(logging.INFO, logger=wd.logger.name):
        for _ in range(3):
            await _check(rig)
    msgs = [r.getMessage() for r in caplog.records if r.name == wd.logger.name]
    assert "watchdog: m1 health probe failed (1/3): HTTP 500: dead" in msgs
    assert "watchdog: m1 health probe failed (2/3): HTTP 500: dead" in msgs
    assert any(
        m.startswith("watchdog: m1 engine is dead (HTTP 500: dead); evidence in ") for m in msgs
    )
    assert len(rig.restarts) == 1
    mid, overrides, kw = rig.restarts[0]
    assert mid == "m1" and overrides == {"max_model_len": 2048} and "recheck" in kw
    report = rig.evidence[0][1]
    assert report["consecutive_failures"] == 3
    assert report["health_probe"] == "HTTP 500: dead"


async def test_lmw_recovered_line(rig, caplog):
    rig.rows = [_row("m1")]
    rig.fake.health_watch_answers["m1"] = [
        _hw(0, healthy=True, recovered=True, detail="HTTP 200: ok")
    ]
    with caplog.at_level(logging.INFO, logger=wd.logger.name):
        await _check(rig)
    assert "watchdog: m1 recovered on its own" in [r.getMessage() for r in caplog.records]
    assert not rig.restarts


async def test_lmw_not_probed_skips(rig, caplog):
    rig.rows = [_row("m1")]
    rig.fake.health_watch_answers["m1"] = [{"probed": False}]
    with caplog.at_level(logging.DEBUG, logger=wd.logger.name):
        await _check(rig)
    assert not [r for r in caplog.records if r.name == wd.logger.name and "m1" in r.getMessage()]
    assert not rig.restarts and not rig.evidence and not rig.writes


async def test_lmw_refused_charge_writes_todays_text(rig):
    rig.rows = [_row("m1")]
    rig.fake.health_watch_answers["m1"] = [_hw(3, due=True)]
    rig.fake.restart_budget_answers["m1"] = [{"allowed": False}]
    await _check(rig, _cfg(max_restarts=2))
    assert rig.writes == [
        (
            "update_status",
            "m1",
            "failed",
            "engine died 2+ times within 3600s — automatic restart disabled; see /crashes/m1",
        )
    ]
    assert rig.evidence[0][1]["restart"] == "refused: crash-loop guard"
    assert not rig.restarts


async def test_lmw_sweep_charges_lmw_budget(rig):
    rig.rows = [_row("m1", "failed", prior="loaded")]
    rig.fake.restart_budget_answers["m1"] = [{"allowed": False}]
    budget = wd.RestartBudget(3, 3600.0)
    out = await wd.restart_crashed_models(rig.settings, rig.app_state, budget)
    assert rig.writes == [("set_prior_status", "m1", None)]
    assert out == ["m1:budget-exhausted"]
    assert not rig.restarts and not rig.evidence

    rig.writes.clear()
    rig.fake.restart_budget_answers["m1"] = [{"allowed": True}]
    out = await wd.restart_crashed_models(rig.settings, rig.app_state, budget)
    assert len(rig.evidence) == 1 and len(rig.restarts) == 1
    assert out == ["m1:loaded"] and not rig.writes


async def test_lmw_calls_carry_live_config(rig, monkeypatch):
    rig.rows = [_row("m1"), _row("m2", backend="other")]
    rig.fake.health_watch_answers["m1"] = [_hw(2, due=True)]
    rig.fake.health_watch_answers["m2"] = [_hw(0, healthy=True)]
    rig.fake.restart_budget_answers["m1"] = [{"allowed": True}]
    real_get = wd.registry.get

    def get(name: str) -> Any:
        if name == "other":
            return SimpleNamespace(capabilities=SimpleNamespace(health_path="/v1/ready"))
        return real_get(name)

    monkeypatch.setattr(wd.registry, "get", get)
    await _check(rig, {"failure_threshold": 2, "max_restarts": 1})
    reqs = rig.watch_requests()
    assert (
        "POST",
        "models/m1/health-watch",
        {"health_path": "/health", "failure_threshold": 2},
    ) in reqs
    assert (
        "POST",
        "models/m2/health-watch",
        {"health_path": "/v1/ready", "failure_threshold": 2},
    ) in reqs
    assert ("POST", "models/m1/restart-budget", {"max_restarts": 1, "window_s": 3600.0}) in reqs


async def test_lmw_unavailable_skips_without_writes(rig, caplog):
    rig.rows = [_row("m1"), _row("m2")]
    rig.fake.health_watch_answers["m1"] = [httpx.ConnectError("refused")]
    rig.fake.health_watch_answers["m2"] = [_hw(0, healthy=True)]
    with caplog.at_level(logging.DEBUG, logger=wd.logger.name):
        await _check(rig)
    assert not rig.writes and not rig.restarts and not rig.evidence
    assert [p for _, p, _ in rig.watch_requests()] == [
        "models/m1/health-watch",
        "models/m2/health-watch",
    ]

    # the budget charge failing after `due`: no evidence, no write, no restart
    rig.fake.requests.clear()
    rig.rows = [_row("m1")]
    rig.fake.health_watch_answers["m1"] = [_hw(3, due=True)]
    rig.fake.restart_budget_answers["m1"] = [500]
    await _check(rig)
    assert not rig.writes and not rig.restarts and not rig.evidence

    # the sweep likewise
    rig.rows = [_row("m1", "failed", prior="loaded")]
    out = await wd.restart_crashed_models(rig.settings, rig.app_state, wd.RestartBudget(3, 3600.0))
    assert not rig.writes and not rig.restarts and not rig.evidence
    assert out == []


async def test_leased_and_loading_rows_never_reach_lmw(rig):
    rig.rows = [_row("m1"), _row("m2", "loading"), _row("m3")]
    rig.app_state.stress_leases = SimpleNamespace(is_held=lambda mid: mid == "m1")
    rig.fake.health_watch_answers["m3"] = [_hw(0, healthy=True)]
    await _check(rig)
    hw = [p for _, p, _ in rig.watch_requests() if p.endswith("health-watch")]
    assert hw == ["models/m3/health-watch"]
    assert rig.fake.bodies("watchdog/retain") == [{"model_ids": ["m1", "m3"]}]


async def test_lmw_path_leaves_python_state_untouched(rig):
    rig.rows = [_row("m1")]
    rig.fake.health_watch_answers["m1"] = [_hw(3, due=True)]
    state, budget = await _check(rig)
    assert state == {}
    assert budget._events == {}  # noqa: SLF001


async def test_lmw_health_watch_answer_parses(rig):
    rig.fake.health_watch_answers["m 1"] = [_hw(2, detail="x")]
    got = await lmw_internal.health_watch("m 1", "/health", 3)
    assert got == lmw_internal.HealthWatch(True, False, "x", 2, False, False)
    assert lmw_internal.HEALTH_WATCH_TIMEOUT_S == 10.0
    assert rig.fake.bodies("models/m 1/health-watch") == [
        {"health_path": "/health", "failure_threshold": 3}
    ]
