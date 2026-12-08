"""Engine spawn, exit and stop, on both targets (LMW_CONTRACT_TARGET=python|lmw).

A real model load and unload through the HTTP API, against the fake engine
(tests/contract/fake_engine_shim.py). Behind lmw the engine is lmw's child; standalone it is
the Python app's. Everything observable must be the same either way: status, ``last_error``
(``(rc=<n>)``, negative for a signal), the engine log and its sentinel, the engine's own
session and process group, the whole group stopped on unload, a curated environment. Every
check goes through HTTP or /proc (the deps image has no procps), never Python internals.

Model rows are created through the API: ``POST /api/models`` pinned to a per-test bundled
engine install (the shim), then a pull of a snapshot faked into the server's model cache
(offline), which leaves the row ``pulled``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import (
    EngineServer,
    Server,
    contract_target,
    start_engine_server,
)
from tests.contract.fake_engine_shim import set_knobs, write_shim

TIMEOUT_S = 60.0
#: app/runtime/supervisor.py's UNLOAD_GRACE_SECONDS.
UNLOAD_GRACE_S = 30.0
#: The engine env's PATH (app/runtime/backends/vllm/env.py build_subprocess_env).
ENGINE_PATH = "/usr/local/bin:/usr/bin:/bin"
SENTINEL = re.compile(
    r"^===== vllm-warden run ([0-9a-f]{32}) started "
    r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{6})?\+00:00 =====$"
)


# --- /proc ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Stat:
    state: str
    ppid: int
    pgrp: int
    session: int


def _stat(pid: int) -> Stat | None:
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # pid (comm) state ppid pgrp session ...: comm may hold spaces and parentheses.
    fields = text[text.rindex(")") + 2 :].split()
    return Stat(fields[0], int(fields[1]), int(fields[2]), int(fields[3]))


def _alive(pid: int) -> bool:
    """Running, not a zombie: the contract container has no init, so a killed engine's
    worker (reparented to PID 1) can stay a zombie that nothing reaps."""
    st = _stat(pid)
    return st is not None and st.state != "Z"


def _cmdline(pid: int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [a.decode(errors="replace") for a in raw.split(b"\0") if a]


def _live_pids() -> list[int]:
    return [int(p.name) for p in Path("/proc").glob("[0-9]*") if _alive(int(p.name))]


def _pids_running(fragment: str) -> list[int]:
    """Live pids with an argv entry containing ``fragment``."""
    return [p for p in _live_pids() if any(fragment in a for a in _cmdline(p))]


def _group(pgrp: int) -> list[int]:
    found = []
    for pid in _live_pids():
        st = _stat(pid)
        if st is not None and st.pgrp == pgrp and st.state != "Z":
            found.append(pid)
    return found


def _wait(cond: Callable[[], Any], what: str, timeout_s: float) -> Any:
    deadline = time.monotonic() + timeout_s
    while True:
        got = cond()
        if got:
            return got
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout_s}s waiting for {what}")
        time.sleep(0.2)


# --- models through the API -------------------------------------------------------------


@dataclass(frozen=True)
class FakeModel:
    id: str
    name: str
    #: The shim the row is pinned to (None: an unpinned row, argv[0] is plain ``vllm``).
    shim: Path | None
    knobs: Path | None


def _fake_snapshot(hf_cache: Path, repo: str) -> None:
    """A complete-looking HF cache snapshot of ``repo`` at ``main``: what an offline
    ``snapshot_download`` returns without the network."""
    root = hf_cache / ("models--" + repo.replace("/", "--"))
    commit = hashlib.sha1(repo.encode()).hexdigest()  # noqa: S324 - a fake commit id
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text(commit)
    snap = root / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")


class Engines:
    """Fake-engine models on one engine server; force-unloads what a test left loaded."""

    def __init__(self, es: EngineServer) -> None:
        self.es = es
        self.base = es.server.base_url
        self.models: list[FakeModel] = []

    def _req(self, method: str, path: str, **kw: Any) -> httpx.Response:
        return httpx.request(
            method, f"{self.base}{path}", headers=self.es.headers, timeout=TIMEOUT_S, **kw
        )

    def model(self, *, shim: bool = True, gpus: tuple[int, ...] = (0,), **knobs: Any) -> FakeModel:
        """A ``pulled`` row on ``gpus`` (GPU 0 by default), pinned to a fresh shim with
        ``knobs`` unless ``shim=False``."""
        name = f"fake-{uuid.uuid4().hex[:10]}"
        shim_path = knob_file = None
        body: dict[str, Any] = {
            "served_model_name": name,
            "hf_repo": f"contract/{name}",
            "gpu_indices": list(gpus),
            "backend": "vllm",
        }
        if shim:
            shim_path, knob_file = write_shim(self.es.engines_root, name)
            set_knobs(knob_file, **knobs)
            body["engine_vllm_version"] = name
        _fake_snapshot(self.es.hf_cache, body["hf_repo"])
        r = self._req("POST", "/api/models", json=body)
        assert r.status_code == 201, (r.status_code, r.text)
        m = FakeModel(r.json()["id"], name, shim_path, knob_file)
        self.models.append(m)
        r = self._req("POST", f"/api/models/{m.id}/pull", params={"force": "true"})
        assert r.status_code == 202, (r.status_code, r.text)
        self.wait_status(m, "pulled")
        return m

    def row(self, m: FakeModel) -> dict[str, Any]:
        r = self._req("GET", f"/api/models/{m.id}")
        assert r.status_code == 200, (r.status_code, r.text)
        row: dict[str, Any] = r.json()
        return row

    def wait_status(self, m: FakeModel, *want: str, timeout_s: float = TIMEOUT_S) -> dict[str, Any]:
        seen: dict[str, Any] = {}

        def reached() -> dict[str, Any] | None:
            seen.update(self.row(m))
            return dict(seen) if seen["status"] in want else None

        try:
            got: dict[str, Any] = _wait(reached, f"{m.name} {want}", timeout_s)
        except AssertionError as e:
            raise AssertionError(
                f"{e}; last: status={seen.get('status')!r} last_error={seen.get('last_error')!r}"
                f"\n{self.es.server.log.read_text()[-3000:]}"
            ) from None
        return got

    def start_load(self, m: FakeModel) -> int:
        """``POST load``; the engine's port."""
        r = self._req("POST", f"/api/models/{m.id}/load")
        assert r.status_code == 202, (r.status_code, r.text)
        port: int = r.json()["port"]
        return port

    def load(self, m: FakeModel) -> int:
        """Load and wait for ``loaded``; the engine's port."""
        port = self.start_load(m)
        row = self.wait_status(m, "loaded", "failed")
        assert row["status"] == "loaded", row.get("last_error")
        return port

    def unload(self, m: FakeModel, *, force: bool = False) -> None:
        r = self._req("POST", f"/api/models/{m.id}/unload", params={"force": str(force).lower()})
        assert r.status_code == 202, (r.status_code, r.text)

    def engine_pid(self, m: FakeModel) -> int:
        assert m.shim is not None
        pids: list[int] = _wait(lambda: _pids_running(str(m.shim)), f"the engine of {m.name}", 10.0)
        assert len(pids) == 1, pids
        return pids[0]

    def log_path(self, m: FakeModel) -> Path:
        assert self.es.server.data_dir is not None
        return self.es.server.data_dir / "logs" / f"{m.id}.log"

    def backlog(self, m: FakeModel, until: Callable[[list[str]], bool]) -> list[str]:
        """The Live Logs stream's lines, read until ``until(lines)``."""
        path = f"/api/models/{m.id}/logs/stream"
        r = self._req("POST", "/api/auth/sse-ticket", json={"path": path})
        assert r.status_code == 200, (r.status_code, r.text)
        lines: list[str] = []
        with httpx.stream(
            "GET", f"{self.base}{path}", params={"ticket": r.json()["ticket"]}, timeout=20.0
        ) as resp:
            assert resp.status_code == 200, resp.status_code
            for raw in resp.iter_lines():
                if raw.startswith("data: "):
                    lines.append(json.loads(raw[len("data: ") :])["line"])
                    if until(lines):
                        break
        return lines

    def cleanup(self) -> None:
        if self.es.server.proc.poll() is None:
            for m in self.models:
                try:
                    status = self.row(m)["status"]
                    if status in ("loaded", "loading", "failed", "unloading"):
                        self.unload(m, force=True)
                        self.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 15)
                except (AssertionError, httpx.HTTPError):
                    pass
        # Whatever is still running (a failed test, a dead server): never leak an engine.
        for m in self.models:
            for frag in ([str(m.shim)] if m.shim else []) + [f"fake-engine-worker {m.name}"]:
                for pid in _pids_running(frag):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


@pytest.fixture
def engines(engine_server: EngineServer) -> Iterator[Engines]:
    e = Engines(engine_server)
    try:
        yield e
    finally:
        e.cleanup()


@pytest.fixture
def own_engine_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Callable[..., Engines]]:
    """``own_engine_server(**extra_env)``: a fresh engine server of the test's own."""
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


# --- tests -------------------------------------------------------------------------------


def test_load_and_unload_fake_engine(engines: Engines) -> None:
    server = engines.es.server
    m = engines.model()
    engines.load(m)
    pid = engines.engine_pid(m)

    st = _stat(pid)
    assert st is not None
    # Its own session and process group (setsid), so a group kill reaches its workers.
    assert st.pgrp == pid and st.session == pid, st
    # The engine's parent is the server process: lmw on the lmw target, the uvicorn
    # process on the python target (never lmw's Python child).
    assert st.ppid == server.proc.pid, (st, _cmdline(st.ppid))
    parent = " ".join(_cmdline(st.ppid))
    if server.which == "lmw":
        assert _cmdline(st.ppid)[0].endswith("lmw"), parent
    else:
        assert "uvicorn" in parent, parent

    start_line = f"fake engine {m.name}: listening on"
    lines = engines.backlog(m, lambda ls: any(start_line in line for line in ls))
    assert SENTINEL.match(lines[0]), lines[:3]
    assert any(start_line in line for line in lines[1:]), lines

    engines.unload(m)
    engines.wait_status(m, "pulled")
    _wait(lambda: not _alive(pid), f"engine {pid} to be gone", 5.0)

    # Port and GPU claim released: the same row loads again, as a new engine.
    engines.load(m)
    assert engines.engine_pid(m) != pid
    engines.unload(m)
    engines.wait_status(m, "pulled")


def test_engine_killed_reports_negative_rc(engines: Engines) -> None:
    # Review Focus 1: death by signal n reads (rc=-n), as asyncio reports it.
    m = engines.model()
    engines.load(m)
    os.kill(engines.engine_pid(m), signal.SIGKILL)
    row = engines.wait_status(m, "failed", timeout_s=10.0)
    assert row["last_error"].endswith("(rc=-9)"), row["last_error"]


def test_engine_exit_code_reported(engines: Engines) -> None:
    # A normal exit reads its own code.
    m = engines.model(exit_code=3)
    port = engines.load(m)
    try:
        httpx.post(
            f"http://127.0.0.1:{port}/v1/completions",
            params={"mode": "exit"},
            json={"model": m.name, "prompt": "bye"},
            timeout=5.0,
        )
    except httpx.HTTPError:
        pass  # it exits mid-request
    row = engines.wait_status(m, "failed", timeout_s=10.0)
    assert row["last_error"].endswith("(rc=3)"), row["last_error"]


def test_unload_stops_the_whole_group(engines: Engines) -> None:
    # Review Focus 2. Waits the full grace (no `slow` marker is registered).
    m = engines.model(ignore_term=True, spawn_worker=True)
    engines.load(m)
    pid = engines.engine_pid(m)
    group = _wait(lambda: len(_group(pid)) == 2 and _group(pid), "the engine's worker", 10.0)
    assert pid in group

    started = time.monotonic()
    engines.unload(m)
    engines.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 10)
    took = time.monotonic() - started
    # SIGTERM ignored by both: the grace runs out, then SIGKILL to the group.
    assert UNLOAD_GRACE_S - 1 <= took <= UNLOAD_GRACE_S + 5, took
    assert _group(pid) == [], [(p, _cmdline(p)) for p in _group(pid)]


def test_spawn_missing_binary(engines: Engines) -> None:
    # Review Focus 3. An unpinned row launches plain `vllm` on the engine's fixed PATH,
    # which in the contract image has none (the shim is only reachable by its pin).
    present = [d for d in ENGINE_PATH.split(":") if Path(d, "vllm").exists()]
    if present:
        pytest.skip(f"this image has a vllm on the engine PATH: {present}")
    m = engines.model(shim=False)
    engines.start_load(m)
    first = engines.wait_status(m, "failed")["last_error"]
    assert "No such file or directory" in first, first
    # Again, binary still missing: the same error, so the first attempt leaked no GPU
    # claim and no port (else: "GPU 0 is already serving ...").
    engines.start_load(m)
    second = engines.wait_status(m, "failed")["last_error"]
    assert second == first, (first, second)


def test_engine_env_and_session(engines: Engines, tmp_path: Path) -> None:
    # Review Focus 5: the engine env is the curated one, never the server's.
    dump = tmp_path / "engine.json"
    m = engines.model(env_dump=str(dump))
    engines.load(m)
    pid = engines.engine_pid(m)
    got = json.loads(_wait(lambda: dump.exists() and dump.read_text(), "the env dump", 10.0))
    assert got["pid"] == pid
    env: dict[str, str] = got["env"]

    for name in ("LMW_INTERNAL_SECRET", "LMW_INTERNAL_URL", "VW_ADMIN_PASSWORD"):
        assert name not in env, name
    assert not [k for k in env if k.startswith(("VW_", "LMW_"))], sorted(env)
    assert not [k for k, v in env.items() if engines.es.canary in v]
    assert env["PATH"] == ENGINE_PATH
    assert env["CUDA_VISIBLE_DEVICES"] == "0"

    # stdin /dev/null, stdout and stderr the engine log, and no other file inherited (no
    # socket, no database). Standalone, uvicorn's uvloop leaves duplicates of the three
    # stdio fds above 2 in the engine (12, 13 and 15 today); lmw passes only 0-2. Both
    # are today's behaviour for their target, so only what the fds point at is pinned.
    fds: dict[str, str] = got["fds"]
    log = str(engines.log_path(m))
    assert fds["0"] == "/dev/null", json.dumps(fds)
    assert fds["1"] == fds["2"] == log, json.dumps(fds)
    assert set(fds.values()) == {"/dev/null", log}, json.dumps(fds)
    if engines.es.server.which == "lmw":
        assert sorted(fds) == ["0", "1", "2"], json.dumps(fds)

    st = _stat(pid)
    assert st is not None and st.session == pid and st.pgrp == pid, st


def _app_pid(lmw_pid: int) -> int:
    """The Python app behind ``lmw``: its uvicorn child."""
    apps = [
        p
        for p in _live_pids()
        if (st := _stat(p)) is not None
        and st.ppid == lmw_pid
        and any("uvicorn" in a for a in _cmdline(p))
    ]
    assert len(apps) == 1, apps
    return apps[0]


#: lmw's exit-time stop line, whatever the count.
STOPPING = re.compile(rb"lmw: stopping \d+ engine\(s\)")


def test_engines_stopped_when_the_app_dies(own_engine_server: Callable[..., Engines]) -> None:
    # Review Focus 4: the app dies, lmw stops the engine instead of leaving an orphan.
    if contract_target() != "lmw":
        pytest.skip("lmw target only: standalone, the app is the engine's owner")
    engines = own_engine_server()
    lmw = engines.es.server
    m = engines.model()
    engines.load(m)
    pid = engines.engine_pid(m)

    os.kill(_app_pid(lmw.proc.pid), signal.SIGKILL)
    code = lmw.proc.wait(timeout=40)
    assert code == 128 + signal.SIGKILL, lmw.log.read_text()[-2000:]
    assert not _alive(pid)
    assert b"lmw: stopping 1 engine(s) still running" in lmw.log.read_bytes()


def test_engines_stopped_on_normal_stop(own_engine_server: Callable[..., Engines]) -> None:
    # Review Focus 4 (final review, 2026-12-07): the app's clean shutdown does not unload
    # its engines, so every clean stop of lmw goes through lmw's own engine stop.
    if contract_target() != "lmw":
        pytest.skip("lmw target only: standalone there is no lmw to stop the engines")
    engines = own_engine_server()
    lmw = engines.es.server
    m = engines.model()
    engines.load(m)
    pid = engines.engine_pid(m)

    lmw.proc.send_signal(signal.SIGTERM)
    code = lmw.proc.wait(timeout=45)
    log = lmw.log.read_bytes()
    assert code == 0, log[-2000:].decode(errors="replace")
    assert not _alive(pid)
    assert b"lmw: stopping 1 engine(s) still running" in log


def test_rollback_spawn_python_behind_lmw(own_engine_server: Callable[..., Engines]) -> None:
    # The rollback lever: VW_ENGINE_SPAWN=python behind lmw, the app spawns its engines
    # itself (as standalone), and lmw's engine table stays empty.
    if contract_target() != "lmw":
        pytest.skip("lmw target only: VW_ENGINE_SPAWN is read only behind lmw")
    engines = own_engine_server(VW_ENGINE_SPAWN="python")
    lmw = engines.es.server
    app = _app_pid(lmw.proc.pid)
    m = engines.model()

    engines.load(m)
    pid = engines.engine_pid(m)
    st = _stat(pid)
    assert st is not None
    assert st.ppid == app and st.ppid != lmw.proc.pid, (st, _cmdline(st.ppid))
    assert st.pgrp == pid and st.session == pid, st
    engines.unload(m)
    engines.wait_status(m, "pulled")
    _wait(lambda: not _alive(pid), f"engine {pid} to be gone", 5.0)

    # Loaded again, then the app dies: lmw has nothing to stop, so the engine is left
    # an orphan (today's standalone behaviour), and lmw says no stopping line.
    engines.load(m)
    pid = engines.engine_pid(m)
    try:
        os.kill(app, signal.SIGKILL)
        code = lmw.proc.wait(timeout=40)
        log = lmw.log.read_bytes()
        assert code == 128 + signal.SIGKILL, log[-2000:].decode(errors="replace")
        assert STOPPING.search(log) is None, log[-2000:].decode(errors="replace")
        assert _alive(pid), "the orphaned engine was stopped by someone"
    finally:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _wait(lambda: not _alive(pid), f"orphaned engine {pid} to be gone", 5.0)


def test_log_rotated_at_spawn(own_engine_server: Callable[..., Engines]) -> None:
    engines = own_engine_server(VW_ENGINE_LOG_MAX_BYTES="64")
    m = engines.model()
    engines.load(m)
    engines.unload(m)
    engines.wait_status(m, "pulled")
    log = engines.log_path(m)
    first = SENTINEL.match(log.read_text().splitlines()[0])
    assert first is not None

    engines.load(m)
    rotated = log.with_name(log.name + ".1")
    assert rotated.exists()
    assert rotated.read_text().splitlines()[0] == first.group(0)
    fresh = SENTINEL.match(log.read_text().splitlines()[0])
    assert fresh is not None and fresh.group(1) != first.group(1)
    engines.unload(m)
    engines.wait_status(m, "pulled")


# --- GPU, port and unload behaviour (slice 1 MR4: lmw owns the table, ports and GPUs) ---

#: app/runtime/gpu_ownership.py conflict_message's tail.
GPU_CONFLICT_TAIL = (
    " — unload it first, or load this model on a free GPU. LM Warden runs one loaded model per GPU."
)


def test_gpu_conflict_message(engines: Engines) -> None:
    # Review Focus 3: a second model on a GPU another model holds fails with today's
    # GpuConflict text, single and plural, and the loser leaks nothing.
    a = engines.model()
    b = engines.model()
    engines.load(a)
    engines.start_load(b)
    row = engines.wait_status(b, "failed")
    assert row["last_error"] == f"GPU 0 is already serving '{a.name}'{GPU_CONFLICT_TAIL}", row
    assert engines.row(a)["status"] == "loaded"
    engines.unload(a)
    engines.wait_status(a, "pulled")

    both = engines.model(gpus=(0, 1))
    other = engines.model(gpus=(0, 1))
    engines.load(both)
    engines.start_load(other)
    row = engines.wait_status(other, "failed")
    want = (
        f"GPUs 0 ('{both.name}'), 1 ('{both.name}') are already serving other models"
        f"{GPU_CONFLICT_TAIL}"
    )
    assert row["last_error"] == want, row
    engines.unload(both)
    engines.wait_status(both, "pulled")

    # The refused loads claimed nothing: with the GPUs free, both load.
    engines.load(b)
    engines.unload(b)
    engines.wait_status(b, "pulled")
    engines.load(other)
    engines.unload(other)
    engines.wait_status(other, "pulled")


def test_unload_refused_text(engines: Engines) -> None:
    # Review Focus 4: an unload without force while the model loads is refused with
    # today's 409 detail, and the load goes on undisturbed.
    m = engines.model(start_delay_s=3)
    engines.start_load(m)
    pid = engines.engine_pid(m)
    assert engines.row(m)["status"] == "loading"
    r = engines._req("POST", f"/api/models/{m.id}/unload", params={"force": "false"})
    assert r.status_code == 409, (r.status_code, r.text)
    assert r.json() == {"detail": "cannot unload from status 'loading'"}, r.text
    engines.wait_status(m, "loaded")
    assert engines.engine_pid(m) == pid
    engines.unload(m)
    engines.wait_status(m, "pulled")


def test_exit_frees_gpu_for_reload(engines: Engines) -> None:
    # Review Focus 1: an engine that exits by itself frees its GPU and port at once; another
    # model loads on the same GPU (and port), and the first loads again as a new engine.
    a = engines.model()
    port = engines.load(a)
    pid = engines.engine_pid(a)
    os.kill(pid, signal.SIGKILL)
    engines.wait_status(a, "failed", timeout_s=10.0)

    b = engines.model()
    assert engines.load(b) == port
    engines.unload(b)
    engines.wait_status(b, "pulled")
    engines.load(a)
    assert engines.engine_pid(a) != pid
    engines.unload(a)
    engines.wait_status(a, "pulled")


def test_port_reused_lifo(engines: Engines) -> None:
    # The pool hands out the most recently released port first (LIFO), not the lowest.
    a = engines.model(gpus=(0,))
    b = engines.model(gpus=(1,))
    pa = engines.load(a)
    pb = engines.load(b)
    assert pa != pb
    engines.unload(a)
    engines.wait_status(a, "pulled")
    engines.unload(b)
    engines.wait_status(b, "pulled")

    c = engines.model(gpus=(0,))
    d = engines.model(gpus=(1,))
    assert engines.load(c) == pb
    assert engines.load(d) == pa
    for m in (c, d):
        engines.unload(m)
        engines.wait_status(m, "pulled")


def test_force_unload_while_loading_leaves_no_engine(engines: Engines) -> None:
    # A load cancelled by a force unload while its engine is still coming up: the engine
    # is stopped, and its port and GPU are free for the next load.
    m = engines.model(start_delay_s=60)
    port = engines.start_load(m)
    pid = engines.engine_pid(m)
    assert engines.row(m)["status"] == "loading"
    engines.unload(m, force=True)
    engines.wait_status(m, "pulled")
    _wait(lambda: not _alive(pid), f"engine {pid} to be gone", 10.0)

    n = engines.model()
    assert engines.load(n) == port
    engines.unload(n)
    engines.wait_status(n, "pulled")
    # Nothing came back for the cancelled load meanwhile.
    assert engines.row(m)["status"] == "pulled"
    assert m.shim is not None and _pids_running(str(m.shim)) == []


def _internal_models(lmw: Server) -> dict[str, Any]:
    """``GET /internal/v1/models`` of a running lmw, with the per-boot secret its app
    child was given (read from the child's /proc environ, as the same user)."""
    raw = Path(f"/proc/{_app_pid(lmw.proc.pid)}/environ").read_bytes()
    env = dict(e.split("=", 1) for e in raw.decode().split("\0") if "=" in e)
    r = httpx.get(
        f"{env['LMW_INTERNAL_URL']}/internal/v1/models",
        headers={"Authorization": f"Bearer {env['LMW_INTERNAL_SECRET']}"},
        timeout=10.0,
    )
    assert r.status_code == 200, (r.status_code, r.text)
    got: dict[str, Any] = r.json()
    return got


def test_rollback_uses_python_supervisor(
    engines: Engines, own_engine_server: Callable[..., Engines]
) -> None:
    # The rollback lever also selects the Python supervisor: with VW_ENGINE_SPAWN=python,
    # lmw's model table stays empty while the API reports the model loaded. By default the
    # same load is in lmw's table (the control).
    if contract_target() != "lmw":
        pytest.skip("lmw target only: VW_ENGINE_SPAWN is read only behind lmw")
    m = engines.model()
    engines.load(m)
    table = _internal_models(engines.es.server)
    assert list(table["models"]) == [m.id], table
    assert table["models"][m.id]["state"] == "ready", table
    assert table["gpus"] == {"0": m.id}, table
    engines.unload(m)
    engines.wait_status(m, "pulled")

    rollback = own_engine_server(VW_ENGINE_SPAWN="python")
    r = rollback.model()
    rollback.load(r)
    assert rollback.row(r)["status"] == "loaded"
    table = _internal_models(rollback.es.server)
    assert table["models"] == {} and table["gpus"] == {} and table["generations"] == {}, table
    rollback.unload(r)
    rollback.wait_status(r, "pulled")
