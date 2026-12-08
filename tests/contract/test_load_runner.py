"""Load progress, give-up and timeouts, on both targets (LMW_CONTRACT_TARGET=python|lmw).

Slice 1 MR4b-2 moved the load runner after the spawn (health wait, log follower, vitals,
stall policy) and the progress registry into lmw; Python keeps every database write. What
a client sees must not move: the progress routes' shape and step statuses, every
``last_error`` text (#274's log-tail block, the give-up text and its suffix, the exit
text), and the 503 "ready in ..." estimate. Each case runs with the same expectations on
both targets, except ``test_rollback_python_runner`` (lmw only).

The fake engine (tests/contract/fake_engine_shim.py) writes real vLLM line shapes on a
schedule, answers ``/health`` with 503 until told otherwise, or exits on its own. The
stall and deadline cases run on servers of their own with small ``VW_LOAD_*`` settings, so
every other contract test keeps the defaults. The watcher ticks every 5 s on both targets
(the first tick at the start of the load), so each scheduled log line lands midway between
two ticks, about 2 s from either, and each phase stays visible across a whole tick; every
check polls with a deadline.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import EngineServer, Server, contract_target, start_engine_server
from tests.contract.fake_engine_shim import set_knobs
from tests.contract.test_engine_spawn import (
    SENTINEL,
    UNLOAD_GRACE_S,
    Engines,
    FakeModel,
    _alive,
    _app_pid,
    _wait,
)

#: STEP_LABELS for a vLLM row, in order (app/runtime/load_progress/parse.py).
VLLM_STEPS = [
    ("START", "Start engine"),
    ("WEIGHTS", "Load weights"),
    ("COMPILE", "Compile kernels"),
    ("KV", "Size KV cache"),
    ("TUNE", "Tune kernels"),
    ("GRAPHS", "Capture CUDA graphs"),
    ("WARMUP", "Warm-up request"),
]
#: Real line shapes (tests/fixtures/engine_logs/vllm-0.32.0-dp3-tp2-fp8.log).
SHARDS_HALF = "Loading safetensors checkpoint shards:  50% Completed | 1/2 [00:01<00:01,  1.00it/s]"
WEIGHTS_TOOK = (
    "(Worker_TP0 pid=2047784) INFO 10-18 17:43:10 [default_loader.py:501] "
    "Loading weights took 8.72 seconds"
)
SNAPSHOT_KEYS = {
    "model_id",
    "backend",
    "layout",
    "elapsed_s",
    "state",
    "stalled_for_s",
    "give_up_at",
    "reason",
    "hint",
    "usual_total_s",
    "ready_eta",
    "current_step",
    "steps",
    "vitals",
}
STEP_KEYS = {
    "key",
    "label",
    "status",
    "duration_s",
    "elapsed_s",
    "count",
    "total",
    "usual_s",
    "detail",
}
VITALS_KEYS = {
    "series",
    "last_log_age_s",
    "last_log_line",
    "log_quiet_normal",
    "gpu_mem_total_mib",
    "gpu_mem_supported",
}
NO_ACTIVE_LOAD = {"detail": "no active load"}
#: The #274 health-timeout text (app/models/routes_api.py start_engine).
HEALTH_TIMEOUT = "health timeout; subprocess still holding GPUs — force-unload to release"
NO_PATTERN = "--- engine log tail (no recognised failure pattern) ---"
GAVE_UP = "gave up; engine stopped and GPUs released"
#: _HEALTH_TIMEOUT_TAIL_CHARS and _read_engine_log_tail's max_lines.
TAIL_CHARS = 1500
TAIL_LINES = 200


# --- helpers -----------------------------------------------------------------------------


def run_tail(log: Path) -> str:
    """The engine log of the current run (after the last sentinel), as ``last_error``
    quotes it: at most 200 lines, stripped, the last 1500 chars behind an ellipsis."""
    lines = log.read_text(errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if SENTINEL.match(line)]
    assert starts, lines[:3]
    tail = "\n".join(lines[starts[-1] + 1 :][-TAIL_LINES:]).strip()
    return tail if len(tail) <= TAIL_CHARS else "…" + tail[-TAIL_CHARS:]


def progress(engines: Engines, m: FakeModel) -> dict[str, Any] | None:
    """``GET /api/models/{id}/load-progress``: the snapshot, or None on its 404."""
    r = engines._req("GET", f"/api/models/{m.id}/load-progress")
    if r.status_code == 404:
        assert r.json() == NO_ACTIVE_LOAD, r.text
        return None
    assert r.status_code == 200, (r.status_code, r.text)
    snap: dict[str, Any] = r.json()
    return snap


def progress_list(engines: Engines) -> list[dict[str, Any]]:
    r = engines._req("GET", "/api/models/load-progress")
    assert r.status_code == 200, (r.status_code, r.text)
    got: list[dict[str, Any]] = r.json()
    return got


def statuses(snap: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [(s["key"], s["label"], s["status"]) for s in snap["steps"]]


def expect_steps(**status: str) -> list[tuple[str, str, str]]:
    """The vLLM checklist with ``status`` per step key, ``pending`` for the rest."""
    return [(k, label, status.get(k, "pending")) for k, label in VLLM_STEPS]


def check_shape(snap: dict[str, Any], m: FakeModel) -> None:
    assert set(snap) == SNAPSHOT_KEYS, sorted(snap)
    assert snap["model_id"] == m.id and snap["backend"] == "vllm", snap
    assert snap["layout"] is None, snap  # no non-default-args line: dp unknown, TP 1
    assert all(set(s) == STEP_KEYS for s in snap["steps"]), snap["steps"]
    assert set(snap["vitals"]) == VITALS_KEYS, sorted(snap["vitals"])
    assert isinstance(snap["elapsed_s"], int | float) and snap["elapsed_s"] >= 0, snap


def wait_progress(
    engines: Engines,
    m: FakeModel,
    want: list[tuple[str, str, str]],
    timeout_s: float,
) -> dict[str, Any]:
    """Polls the per-model route until its step statuses are ``want``."""
    seen: list[Any] = []

    def reached() -> dict[str, Any] | None:
        snap = progress(engines, m)
        got = statuses(snap) if snap is not None else None
        if not seen or seen[-1] != got:
            seen.append(got)
        return snap if got == want else None

    try:
        snap: dict[str, Any] = _wait(reached, f"steps {want}", timeout_s)
    except AssertionError as e:
        raise AssertionError(f"{e}; seen: {seen}") from None
    return snap


# Read from the clock on every request, so two reads never match exactly.
LIVE_KEYS = ("elapsed_s", "stalled_for_s", "steps", "vitals")


def settled(snap: dict[str, Any]) -> dict[str, Any]:
    """``snap`` without the fields that change from one read to the next."""
    return {k: v for k, v in snap.items() if k not in LIVE_KEYS}


def list_and_one_agree(engines: Engines, m: FakeModel) -> None:
    """The list route's entry for ``m`` and the per-model route answer the same snapshot
    (statuses and shape), read between two list reads that agree with each other."""

    def agreed() -> bool:
        before = [s for s in progress_list(engines) if s["model_id"] == m.id]
        one = progress(engines, m)
        after = [s for s in progress_list(engines) if s["model_id"] == m.id]
        if len(before) != 1 or len(after) != 1 or one is None:
            return False
        if statuses(before[0]) != statuses(after[0]) or settled(before[0]) != settled(after[0]):
            return False  # a watcher tick landed in between (it can move give_up_at): read again
        check_shape(before[0], m)
        check_shape(one, m)
        assert statuses(one) == statuses(before[0]), (one, before[0])
        assert settled(one) == settled(before[0]), (one, before[0])
        return True

    _wait(agreed, "the list and per-model progress routes to agree", 15.0)


def gone(engines: Engines, m: FakeModel) -> None:
    """No active load for ``m`` on either route."""
    _wait(
        lambda: progress(engines, m) is None
        and not [s for s in progress_list(engines) if s["model_id"] == m.id],
        f"{m.name}'s load progress to be gone",
        10.0,
    )


def stays(cond: Callable[[], bool], what: str, for_s: float) -> None:
    """``cond`` holds at every check for ``for_s`` seconds (spanning a watcher tick)."""
    deadline = time.monotonic() + for_s
    while time.monotonic() < deadline:
        assert cond(), what
        time.sleep(0.25)


def internal_get(lmw: Server, path: str) -> httpx.Response:
    """``GET /internal/v1/<path>`` of a running lmw, with the per-boot secret its app child
    was given (read from the child's /proc environ, as the same user)."""
    raw = Path(f"/proc/{_app_pid(lmw.proc.pid)}/environ").read_bytes()
    env = dict(e.split("=", 1) for e in raw.decode().split("\0") if "=" in e)
    return httpx.get(
        f"{env['LMW_INTERNAL_URL']}/internal/v1/{path}",
        headers={"Authorization": f"Bearer {env['LMW_INTERNAL_SECRET']}"},
        timeout=10.0,
    )


# --- fixtures ----------------------------------------------------------------------------


@pytest.fixture
def engines(engine_server: EngineServer) -> Iterator[Engines]:
    e = Engines(engine_server)
    try:
        yield e
    finally:
        e.cleanup()


@pytest.fixture(scope="module")
def engine_servers(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Callable[..., EngineServer]]:
    """``engine_servers(**env)``: one engine server per distinct ``env`` for the module."""
    with ExitStack() as stack:
        made: dict[tuple[tuple[str, str], ...], EngineServer] = {}

        def start(**env: str) -> EngineServer:
            key = tuple(sorted(env.items()))
            if key not in made:
                made[key] = stack.enter_context(
                    start_engine_server(contract_target(), tmp_path_factory, env)
                )
            return made[key]

        yield start


@pytest.fixture
def stall_engines(engine_servers: Callable[..., EngineServer]) -> Iterator[Engines]:
    """Engines on a server that warns after 1 s and gives up after 3 s without progress."""
    e = Engines(engine_servers(VW_LOAD_STALL_WARN_S="1", VW_LOAD_STALL_TIMEOUT_S="3"))
    try:
        yield e
    finally:
        e.cleanup()


@pytest.fixture
def deadline_engines(engine_servers: Callable[..., EngineServer]) -> Iterator[Engines]:
    """Engines on a server whose health wait (VW_LOAD_MAX_S) ends after 1.5 s: polls at 0
    and 2 s, so it ends at about 2 s, a whole tick before the watcher's 5 s tick could see
    the same cap and give up instead."""
    e = Engines(engine_servers(VW_LOAD_MAX_S="1.5"))
    try:
        yield e
    finally:
        e.cleanup()


# --- tests -------------------------------------------------------------------------------


def test_progress_steps_during_load(engines: Engines) -> None:
    # The engine says nothing for 2.5 s, then loads half its shards; the weights are done at
    # 7.5 s and it is healthy at 16 s. Each line lands midway between watcher ticks (0, 5,
    # 10, 15 s), so the 5 s tick sees the shards and the 10 s tick sees the weights end.
    m = engines.model(
        log_lines=[[2.5, SHARDS_HALF], [7.5, WEIGHTS_TOOK]],
        healthy_after_s=16,
    )
    engines.start_load(m)

    first = wait_progress(engines, m, expect_steps(START="running"), 4.0)
    check_shape(first, m)
    assert first["state"] == "progressing" and first["current_step"] == "Start engine", first
    list_and_one_agree(engines, m)

    weights = wait_progress(engines, m, expect_steps(START="done", WEIGHTS="running"), 12.0)
    check_shape(weights, m)
    step = {s["key"]: s for s in weights["steps"]}
    assert (step["WEIGHTS"]["count"], step["WEIGHTS"]["total"]) == (1, 2), step["WEIGHTS"]
    assert step["START"]["duration_s"] is not None, step["START"]
    assert weights["current_step"] == "Load weights", weights
    list_and_one_agree(engines, m)

    compile_ = wait_progress(
        engines, m, expect_steps(START="done", WEIGHTS="done", COMPILE="running"), 15.0
    )
    check_shape(compile_, m)
    # The current step is the latest *started* step not done; COMPILE runs only as the
    # first step not done, and none started is not done, so it falls back to START's label.
    assert compile_["current_step"] == "Start engine", compile_
    assert compile_["vitals"]["last_log_line"] == WEIGHTS_TOOK, compile_["vitals"]

    engines.wait_status(m, "loaded")
    gone(engines, m)
    engines.unload(m)
    engines.wait_status(m, "pulled")


def test_give_up_text_and_unload(stall_engines: Engines) -> None:
    # No progress for VW_LOAD_STALL_TIMEOUT_S: the load gives up with today's text and
    # suffix, written before the engine is stopped; the engine goes and its port is free.
    engines = stall_engines
    m = engines.model(health_status=503)
    port = engines.start_load(m)
    pid = engines.engine_pid(m)

    row = engines.wait_status(m, "failed", timeout_s=30.0)
    tail = run_tail(engines.log_path(m))
    assert f"fake engine {m.name}: listening on" in tail, tail
    want = f"no progress for 0 min — {GAVE_UP}\n{NO_PATTERN}\n{tail}"
    assert row["last_error"] == want, row["last_error"]

    _wait(lambda: not _alive(pid), f"engine {pid} to be gone", 15.0)
    gone(engines, m)
    row = engines.row(m)
    assert (row["status"], row["last_error"]) == ("failed", want), row

    # Port and GPU released: a healthy engine on the same GPU gets the same port.
    n = engines.model()
    assert engines.load(n) == port
    engines.unload(n)
    engines.wait_status(n, "pulled")


def test_health_timeout_text(deadline_engines: Engines) -> None:
    # VW_LOAD_MAX_S passes with the engine still running and never healthy: #274's text
    # with the run's log tail; the engine is left running for a force-unload.
    engines = deadline_engines
    m = engines.model(health_status=503, log_lines=[[0.5, SHARDS_HALF]])
    engines.start_load(m)
    pid = engines.engine_pid(m)

    row = engines.wait_status(m, "failed", timeout_s=20.0)
    tail = run_tail(engines.log_path(m))
    assert SHARDS_HALF in tail, tail
    want = f"{HEALTH_TIMEOUT}\n{NO_PATTERN}\n{tail}"
    assert row["last_error"] == want, row["last_error"]
    gone(engines, m)
    # Left running, as today: the text says so, and a watcher tick later it still holds.
    stays(lambda: _alive(pid) and engines.row(m)["last_error"] == want, "engine left", 6.0)

    engines.unload(m, force=True)
    engines.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 15)
    _wait(lambda: not _alive(pid), f"engine {pid} to be gone", 10.0)


def test_engine_dies_while_loading_keeps_exit_text(engines: Engines) -> None:
    # Review Focus 1: the engine exits before it is healthy; the exit path's text is the
    # one written, and nothing overwrites it once the runner sees the engine gone.
    m = engines.model(health_status=503, exit_after_s=3, exit_code=7)
    engines.start_load(m)
    pid = engines.engine_pid(m)

    row = engines.wait_status(m, "failed", timeout_s=20.0)
    want = "vllm subprocess exited unexpectedly (rc=7)"
    assert row["last_error"] == want, row["last_error"]
    assert not _alive(pid)
    gone(engines, m)
    stays(
        lambda: (engines.row(m)["status"], engines.row(m)["last_error"]) == ("failed", want),
        "the exit text to stay",
        6.0,
    )


def test_reload_during_load_progress(engines: Engines) -> None:
    # Review Focus 3: a force-unload mid-load, then a new load of the same row: the new
    # load's progress is its own (fresh steps) and the old runner never ends it.
    m = engines.model(log_lines=[[1, SHARDS_HALF]], health_status=503)
    engines.start_load(m)
    old = wait_progress(engines, m, expect_steps(START="done", WEIGHTS="running"), 12.0)

    engines.unload(m, force=True)
    engines.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 15)
    gone(engines, m)

    assert m.knobs is not None
    set_knobs(m.knobs, healthy_after_s=12)
    engines.start_load(m)
    fresh = wait_progress(engines, m, expect_steps(START="running"), 4.0)
    assert fresh["elapsed_s"] < old["elapsed_s"], (fresh["elapsed_s"], old["elapsed_s"])
    # Across a watcher tick the new load stays listed, still at its own first step.
    stays(
        lambda: (s := progress(engines, m)) is not None
        and statuses(s) == expect_steps(START="running"),
        "the new load's progress to stay",
        7.0,
    )
    row = engines.wait_status(m, "loaded")
    assert row["last_error"] is None, row
    gone(engines, m)
    engines.unload(m)
    engines.wait_status(m, "pulled")


def test_unavailable_eta_text(engines: Engines) -> None:
    # The 503 for a loading model says when it will be ready, from the usual time of this
    # very config: the first load records it, the second is held not healthy.
    m = engines.model(healthy_after_s=8)
    engines.load(m)
    engines.unload(m)
    engines.wait_status(m, "pulled")

    r = engines._req("POST", "/api/tokens", json={"name": f"eta-{uuid.uuid4().hex[:8]}"})
    assert r.status_code == 201, (r.status_code, r.text)
    key = {"Authorization": f"Bearer {r.json()['plaintext']}"}

    assert m.knobs is not None
    set_knobs(m.knobs, health_status=503)
    engines.start_load(m)
    want = f"Model '{m.name}' is loading; ready in under a minute."
    seen: list[str] = []

    def eta_answer() -> dict[str, Any] | None:
        resp = httpx.post(
            f"{engines.base}/v1/chat/completions",
            headers=key,
            json={"model": m.name, "messages": [{"role": "user", "content": "hi"}]},
            timeout=10.0,
        )
        body: dict[str, Any] = resp.json()
        message = body.get("error", {}).get("message", "")
        seen.append(f"{resp.status_code} {message}")
        return body if resp.status_code == 503 and message.startswith(want) else None

    try:
        body = _wait(eta_answer, "the 503 with an ETA", 6.0)
    except AssertionError as e:
        raise AssertionError(f"{e}; seen: {seen[-3:]}") from None
    assert body["error"]["code"] == "model_loading", body
    lmw = body["lmw"]
    assert lmw["model_status"] == "loading", lmw
    assert isinstance(lmw["eta_s"], int) and 0 <= lmw["eta_s"] < 45, lmw

    engines.unload(m, force=True)
    engines.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 15)


def test_rollback_python_runner(
    engines: Engines, own_engine_server: Callable[..., Engines]
) -> None:
    # VW_ENGINE_SPAWN=python behind lmw: the Python runner and registry serve the progress
    # routes, and lmw's own registry stays empty during the load. By default the same load
    # is in lmw's registry (the control).
    if contract_target() != "lmw":
        pytest.skip("lmw target only: VW_ENGINE_SPAWN is read only behind lmw")
    c = engines.model(health_status=503)
    engines.start_load(c)
    _wait(
        lambda: [s["model_id"] for s in internal_get(engines.es.server, "load-progress").json()]
        == [c.id],
        "the load in lmw's registry",
        10.0,
    )
    engines.unload(c, force=True)
    engines.wait_status(c, "pulled", timeout_s=UNLOAD_GRACE_S + 15)

    engines = own_engine_server(VW_ENGINE_SPAWN="python")
    lmw = engines.es.server
    m = engines.model(log_lines=[[1, SHARDS_HALF]], healthy_after_s=10)
    engines.start_load(m)

    wait_progress(engines, m, expect_steps(START="done", WEIGHTS="running"), 12.0)
    assert [s["model_id"] for s in progress_list(engines)] == [m.id]
    r = internal_get(lmw, "load-progress")
    assert (r.status_code, r.json()) == (200, []), r.text
    r = internal_get(lmw, f"load-progress/{m.id}")
    assert (r.status_code, r.json()) == (404, NO_ACTIVE_LOAD), r.text

    engines.wait_status(m, "loaded")
    gone(engines, m)
    engines.unload(m)
    engines.wait_status(m, "pulled")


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
