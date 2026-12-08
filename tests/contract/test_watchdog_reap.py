"""The watchdog restart's orphan reap, on both targets (LMW_CONTRACT_TARGET=python|lmw).

Behind lmw the reap runs in lmw (``POST /internal/v1/models/<id>/reap-orphans``, slice 1
MR5a); standalone it is the Python watchdog's own. Either way, a fake engine that dies
and leaves a "vllm" worker of its session holding a GPU gets restarted by the watchdog
(the exit path: ``on_exit`` marks the row failed, the next tick restores it), the worker
is SIGKILLed before the reload, and a GPU process of another session is left alone with
today's reason in the log.

A GPU compute app is faked: the server's fake nvidia-smi (tests/contract/bin) lists the
running pids of ``LMW_FAKE_GPU_APPS`` as compute apps (lmw reads the apps through
nvidia-smi in the ``nvidia-smi`` probe mode, as the Python reaper does with no NVML), and
the engine shim's ``orphan_worker`` knob appends its worker there.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from tests.contract.conftest import EngineServer, contract_target, start_engine_server
from tests.contract.fake_engine_shim import set_knobs
from tests.contract.test_engine_spawn import (
    Engines,
    FakeModel,
    _alive,
    _pids_running,
    _stat,
    _wait,
)

#: One restart, kill and reload end to end; the watchdog ticks every second here.
RESTART_TIMEOUT_S = 30.0


class ReapServer:
    def __init__(self, es: EngineServer, apps_file: Path) -> None:
        self.es = es
        self.apps_file = apps_file


@pytest.fixture(scope="module")
def reap_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ReapServer]:
    """An engine server with the watchdog on, ticking every second, and the fake
    nvidia-smi listing the pids of ``apps_file`` as GPU compute apps."""
    apps_file = tmp_path_factory.mktemp("gpu-apps") / "pids"
    apps_file.write_text("")
    env = {
        "VW_WATCHDOG_ENABLED": "1",
        "VW_WATCHDOG_INTERVAL_S": "1",
        "LMW_FAKE_GPU_APPS": str(apps_file),
    }
    with start_engine_server(contract_target(), tmp_path_factory, env) as es:
        yield ReapServer(es, apps_file)


@pytest.fixture
def reap(reap_server: ReapServer) -> Iterator[tuple[Engines, ReapServer]]:
    reap_server.apps_file.write_text("")
    e = Engines(reap_server.es)
    try:
        yield e, reap_server
    finally:
        e.cleanup()
        for raw in reap_server.apps_file.read_text().split():
            try:
                os.kill(int(raw), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass
        reap_server.apps_file.write_text("")


def _reaper() -> str:
    """How the reaper's log lines start: behind lmw lmw prints them (``lmw: `` on its
    stderr); standalone the Python watchdog logs them."""
    return "lmw: " if contract_target() == "lmw" else ""


def _listed(apps_file: Path) -> list[int]:
    return [int(p) for p in apps_file.read_text().split()]


def _crash_with_orphan(engines: Engines, rs: ReapServer) -> tuple[FakeModel, int, int]:
    """Loads a model whose engine forks a "vllm" worker in its session, then makes the
    engine exit on its own. Returns (model, the dead engine's pid, the orphaned worker)."""
    before = set(_listed(rs.apps_file))
    m = engines.model(orphan_worker={"apps_file": str(rs.apps_file), "tag": "orphan"})
    port = engines.load(m)
    engine = engines.engine_pid(m)

    def new_worker() -> list[int]:
        return [p for p in _listed(rs.apps_file) if p not in before]

    worker = _wait(new_worker, "the engine's worker", 10.0)[0]
    st = _stat(worker)
    assert st is not None and st.session == engine and st.pgrp == worker, st
    # The restart's spawn starts a plain engine.
    assert m.knobs is not None
    set_knobs(m.knobs)
    try:
        httpx.post(
            f"http://127.0.0.1:{port}/v1/completions",
            params={"mode": "exit"},
            json={"model": m.name, "prompt": "bye"},
            timeout=5.0,
        )
    except httpx.HTTPError:
        pass  # it exits mid-request
    _wait(lambda: not _alive(engine), f"engine {engine} to exit", 10.0)
    assert _alive(worker), "the worker outlives its engine: an orphan holding the GPU"
    return m, engine, worker


def _restarted(engines: Engines, m: FakeModel, dead_engine: int) -> None:
    """Waits for the watchdog's restart to have reloaded ``m`` as a new engine."""

    def reloaded() -> bool:
        if engines.row(m)["status"] != "loaded":
            return False
        assert m.shim is not None
        pids = _pids_running(str(m.shim))
        return bool(pids) and dead_engine not in pids

    try:
        _wait(reloaded, f"the watchdog to restart {m.name}", RESTART_TIMEOUT_S)
    except AssertionError as e:
        raise AssertionError(
            f"{e}; row={engines.row(m)}\n{engines.es.server.log.read_text()[-4000:]}"
        ) from None


def test_restart_reaps_orphaned_worker(reap: tuple[Engines, ReapServer]) -> None:
    # Review Focus 1: the wrapper died on its own; its worker still holds VRAM. The
    # restart kills exactly that worker, then reloads.
    engines, rs = reap
    started = time.monotonic()
    m, engine, worker = _crash_with_orphan(engines, rs)

    _restarted(engines, m, engine)

    assert not _alive(worker), "the orphaned worker must be killed before the reload"
    log = engines.es.server.log.read_text()
    assert f"{_reaper()}watchdog: killed orphaned GPU holder {worker} (" in log, log[-4000:]
    assert "VRAM still held after killing" not in log
    assert "could not reap orphaned GPU processes" not in log, "lmw answered the reap"
    engines.unload(m)
    engines.wait_status(m, "pulled")
    assert time.monotonic() - started < 30.0


def test_foreign_gpu_process_survives_restart(reap: tuple[Engines, ReapServer]) -> None:
    # Review Focus 2: a "vllm" GPU process of another session (another warden, another
    # team) is declined with today's reason and never killed, while our orphan is.
    engines, rs = reap
    foreign = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", "import time; time.sleep(3600)", "VLLM::Worker_TP0", "foreign"],
        start_new_session=True,
    )
    try:
        with rs.apps_file.open("a") as f:
            f.write(f"{foreign.pid}\n")
        m, engine, worker = _crash_with_orphan(engines, rs)

        _restarted(engines, m, engine)

        assert not _alive(worker), "our orphan is still reaped"
        assert _alive(foreign.pid), "a GPU process of another session must survive"
        log = engines.es.server.log.read_text()
        assert f"{_reaper()}watchdog: leaving " in log, log[-4000:]
        assert "not provably ours (#218)" in log, log[-4000:]
        assert f"pid {foreign.pid}: session={foreign.pid} not one of ours;" in log, log[-4000:]
        engines.unload(m)
        engines.wait_status(m, "pulled")
    finally:
        foreign.kill()
        foreign.wait()
