"""The watchdog's health probe, failure streak and crash-loop budget, on both targets
(LMW_CONTRACT_TARGET=python|lmw).

Behind lmw the probe, the streak and the restart budget live in lmw (``POST
/internal/v1/models/<id>/health-watch``, ``.../restart-budget``, ``watchdog/retain``,
slice 1 MR5b); standalone they are the Python watchdog's own. Either way the same log
lines, the same ``last_error`` text and the same crash reports come out: a loaded engine
whose ``/health`` answers 500 is restarted after the failure threshold, and an engine
that keeps dying is left ``failed`` once the budget is spent.

The fake engine's ``/health`` is switched at run time through ``/_fake/knobs``; a
restarted engine starts healthy again (the knob file is read at every start).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import EngineServer, contract_target, start_engine_server
from tests.contract.fake_engine_shim import set_knobs
from tests.contract.test_engine_spawn import (
    Engines,
    FakeModel,
    _cmdline,
    _pids_running,
    _wait,
)
from tests.contract.test_load_runner import internal_get

#: One probe-path restart end to end: two ticks to reach the threshold, then the reload.
RESTART_TIMEOUT_S = 45.0

#: The tick is 5 s so that what a test does right after a reload (kill the engine's health,
#: read lmw's books, PATCH a setting) lands before the next tick probes the restarted engine
#: healthy, which resets the crash-loop budget.

WATCHDOG_ENV = {
    "VW_WATCHDOG_ENABLED": "1",
    "VW_WATCHDOG_INTERVAL_S": "5",
    "VW_WATCHDOG_FAILURE_THRESHOLD": "2",
}


@pytest.fixture(scope="module")
def watch_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[EngineServer]:
    """An engine server with the watchdog ticking every 5 s: threshold 2, one restart."""
    env = {**WATCHDOG_ENV, "VW_WATCHDOG_MAX_RESTARTS": "1"}
    with start_engine_server(contract_target(), tmp_path_factory, env) as es:
        yield es


@pytest.fixture
def watch(watch_server: EngineServer) -> Iterator[Engines]:
    e = Engines(watch_server)
    try:
        yield e
    finally:
        e.cleanup()


@pytest.fixture
def watch3(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Engines]:
    """Its own server with room for three restarts (a live change lowers it)."""
    env = {**WATCHDOG_ENV, "VW_WATCHDOG_MAX_RESTARTS": "3"}
    with ExitStack() as stack:
        es = stack.enter_context(start_engine_server(contract_target(), tmp_path_factory, env))
        e = Engines(es)
        try:
            yield e
        finally:
            e.cleanup()


@pytest.fixture
def own_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Callable[..., Engines]]:
    """``own_server(**extra_env)``: a fresh engine server of the test's own."""
    with ExitStack() as stack:
        made: list[Engines] = []

        def start(**extra_env: str) -> Engines:
            es = stack.enter_context(
                start_engine_server(contract_target(), tmp_path_factory, extra_env)
            )
            made.append(Engines(es))
            return made[-1]

        try:
            yield start
        finally:
            for e in made:
                e.cleanup()


def _log(e: Engines) -> str:
    return e.es.server.log.read_text()


def _data_dir(e: Engines) -> Path:
    d = e.es.server.data_dir
    assert d is not None
    return d


def _port_of(pid: int) -> int:
    argv = _cmdline(pid)
    return int(argv[argv.index("--port") + 1])


def _kill_health(e: Engines, m: FakeModel) -> int:
    """The running engine's ``/health`` answers 500 ``dead`` from now on. Returns its pid."""
    pid = e.engine_pid(m)
    r = httpx.post(
        f"http://127.0.0.1:{_port_of(pid)}/_fake/knobs",
        json={"health_status": 500, "health_body": "dead"},
        timeout=5.0,
    )
    assert r.status_code == 200, r.text
    return pid


def _wait_restarted(e: Engines, m: FakeModel, dead_pid: int) -> int:
    """Waits for the watchdog's restart to have reloaded ``m`` as a new engine; its pid."""

    def reloaded() -> int | None:
        if e.row(m)["status"] != "loaded":
            return None
        assert m.shim is not None
        pids = [p for p in _pids_running(str(m.shim)) if p != dead_pid]
        return pids[0] if pids else None

    try:
        got: int = _wait(reloaded, f"the watchdog to restart {m.name}", RESTART_TIMEOUT_S)
    except AssertionError as err:
        raise AssertionError(f"{err}; row={e.row(m)}\n{_log(e)[-4000:]}") from None
    return got


def _wait_log(e: Engines, needle: str, timeout_s: float = RESTART_TIMEOUT_S) -> None:
    try:
        _wait(lambda: needle in _log(e), f"log line {needle!r}", timeout_s)
    except AssertionError as err:
        raise AssertionError(f"{err}\n{_log(e)[-4000:]}") from None


def _refusal(e: Engines, m: FakeModel, max_restarts: int) -> str:
    return (
        f"engine died {max_restarts}+ times within 3600s — automatic restart disabled; "
        f"see {_data_dir(e) / 'crashes' / m.id}"
    )


def _reports(e: Engines, m: FakeModel) -> list[dict[str, Any]]:
    root = _data_dir(e) / "crashes" / m.id
    return [json.loads(p.read_text()) for p in sorted(root.glob("*/report.json"))]


def _prior_status(e: Engines, m: FakeModel) -> str | None:
    db = sqlite3.connect(f"file:{_data_dir(e) / 'vllm-warden.db'}?mode=ro", uri=True, timeout=5.0)
    try:
        row = db.execute("SELECT prior_status FROM models WHERE id = ?", (m.id,)).fetchone()
    finally:
        db.close()
    assert row is not None
    got: str | None = row[0]
    return got


def _lmw_watch(e: Engines) -> dict[str, Any]:
    r = internal_get(e.es.server, "watchdog")
    assert r.status_code == 200, (r.status_code, r.text)
    got: dict[str, Any] = r.json()
    return got


def test_dead_engine_restarted_after_threshold(watch: Engines) -> None:
    m = watch.model()
    watch.load(m)
    dead = _kill_health(watch, m)

    if contract_target() == "lmw":
        # Mid-streak: one failure counted, the threshold (2) not yet reached.
        seen = _wait(
            lambda: (w := _lmw_watch(watch))["streaks"].get(m.id) == 1 and w,
            "lmw's streak of 1",
            RESTART_TIMEOUT_S,
        )
        assert seen["streaks"] == {m.id: 1}, seen

    new = _wait_restarted(watch, m, dead)
    assert new != dead
    log = _log(watch)
    first = f"watchdog: {m.id} health probe failed (1/2): HTTP 500: dead"
    second = f"watchdog: {m.id} health probe failed (2/2): HTTP 500: dead"
    assert first in log and second in log, log[-4000:]
    assert log.index(first) < log.index(second)
    assert f"watchdog: {m.id} engine is dead (" in log, log[-4000:]
    if contract_target() == "lmw":
        # Read at once, inside the tick after the reload: the restart reset the streak and
        # is on the books (a healthy probe of the new engine would clear it a tick later).
        after = _lmw_watch(watch)
        assert after["streaks"] == {} and after["restarts"].get(m.id) == 1, after


def test_crash_loop_guard_text(watch: Engines) -> None:
    m = watch.model()
    watch.load(m)
    dead = _kill_health(watch, m)
    again = _wait_restarted(watch, m, dead)
    _kill_health(watch, m)
    assert again != dead

    row = watch.wait_status(m, "failed", timeout_s=RESTART_TIMEOUT_S)
    assert row["last_error"] == _refusal(watch, m, 1), row["last_error"]
    reports = _reports(watch, m)
    assert [r.get("restart") for r in reports].count("refused: crash-loop guard") == 1, reports
    assert any(r.get("restart") != "refused: crash-loop guard" for r in reports), reports


def test_exit_path_shares_the_budget(own_server: Callable[..., Engines]) -> None:
    # A healthy probe resets the budget, so the engine the probe path restarts must die
    # before the next tick can see it healthy: a slow tick (6 s), an engine that exits 4 s
    # after its start, and a threshold of 1 so the first failed probe restarts it.
    e = own_server(
        VW_WATCHDOG_ENABLED="1",
        VW_WATCHDOG_INTERVAL_S="6",
        VW_WATCHDOG_FAILURE_THRESHOLD="1",
        VW_WATCHDOG_MAX_RESTARTS="1",
    )
    m = e.model()
    e.load(m)
    assert m.knobs is not None
    set_knobs(m.knobs, exit_after_s=4, exit_code=1)  # read by the restart's spawn
    dead = _kill_health(e, m)

    _wait_log(e, f"watchdog: {m.id} health probe failed (1/1): HTTP 500: dead", 30.0)
    _wait_restarted(e, m, dead)
    # The restarted engine exits by itself; the exit-path sweep finds the budget spent.
    _wait_log(e, f"watchdog: {m.id} exceeded the restart budget — leaving it failed", 45.0)
    assert e.wait_status(m, "failed")["status"] == "failed"
    _wait(lambda: _prior_status(e, m) is None, "prior_status cleared", 10.0)
    assert e.row(m)["status"] == "failed"
    log = _log(e)
    assert log.count(f"watchdog: {m.id} died while serving — restarting") == 0, log[-4000:]


def test_live_max_restarts_change_applies(watch3: Engines) -> None:
    m = watch3.model()
    watch3.load(m)
    dead = _kill_health(watch3, m)
    again = _wait_restarted(watch3, m, dead)  # one restart of the three

    # The engine dies first (two ticks to the threshold), the PATCH follows at once: it is
    # stored before the second tick charges the budget, which reads the live value.
    _kill_health(watch3, m)
    assert again != dead
    r = httpx.patch(
        f"{watch3.base}/api/settings/runtime",
        json={"watchdog_max_restarts": "1"},
        headers=watch3.es.headers,
        timeout=10.0,
    )
    assert r.status_code == 200, (r.status_code, r.text)

    row = watch3.wait_status(m, "failed", timeout_s=RESTART_TIMEOUT_S)
    assert row["last_error"] == _refusal(watch3, m, 1), row["last_error"]


def test_rollback_python_watch(own_server: Callable[..., Engines]) -> None:
    if contract_target() != "lmw":
        pytest.skip("no lmw")
    e = own_server(**WATCHDOG_ENV, VW_WATCHDOG_MAX_RESTARTS="1", VW_ENGINE_SPAWN="python")
    m = e.model()
    e.load(m)
    dead = _kill_health(e, m)
    _wait_restarted(e, m, dead)

    log = _log(e)
    assert f"watchdog: {m.id} health probe failed (1/2): HTTP 500: dead" in log, log[-4000:]
    assert f"watchdog: {m.id} health probe failed (2/2): HTTP 500: dead" in log, log[-4000:]
    assert _lmw_watch(e) == {"streaks": {}, "restarts": {}}
