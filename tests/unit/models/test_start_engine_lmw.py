"""``start_engine`` behind lmw (MR4b-2): lmw runs the load after the spawn and
records its outcome; Python long-polls it and makes every database write with
today's texts (tests/unit/models/test_load_endpoint.py is the Python branch).

The supervisor is a real ``LmwSupervisor`` over the stand-in for lmw's model
table routes (tests/unit/runtime/fake_lmw.py), and ``start_engine`` runs on the
test's own loop against a migrated database.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from app.config import load_settings
from app.db.database import open_db
from app.db.repos.load_history import LoadHistoryRepo, load_fingerprint
from app.db.repos.models import ModelRepo
from app.models import routes_api
from app.models.routes_api import start_engine
from app.runtime import lmw_supervisor
from app.runtime.engine.lmw_driver import LmwSubprocessDriver
from app.runtime.lmw_supervisor import LmwSupervisor
from app.runtime.load_progress.parse import Step
from app.runtime.warmup_probe import ProbeResult
from app.system import lmw_internal
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "cd" * 32
URL = "http://127.0.0.1:9"
GENERIC_TIMEOUT = "health timeout; subprocess still holding GPUs — force-unload to release"
GAVE_UP = " — gave up; engine stopped and GPUs released"


class _Ports:
    def __init__(self) -> None:
        self.released: list[int] = []

    def release(self, port: int) -> None:
        self.released.append(port)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLmw:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    f = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", f.transport())
    monkeypatch.setattr(lmw_supervisor, "RETRY_S", 0.0)
    return f


@pytest.fixture
def settings(tmp_data_dir, migrated_db_template):
    shutil.copyfile(migrated_db_template, tmp_data_dir / "vllm-warden.db")
    return load_settings()


_sups: list[LmwSupervisor] = []


@pytest.fixture(autouse=True)
async def _stop_watchers() -> Any:
    yield
    tasks = [t for sup in _sups for t in sup._watchers.values() if not t.done()]
    _sups.clear()
    for t in tasks:
        t.cancel()
    if tasks:
        await asyncio.wait(tasks)
    await routes_api._drain_lmw_background()


def _sup(settings) -> LmwSupervisor:
    sup = LmwSupervisor(settings, driver=LmwSubprocessDriver(log_dir=str(settings.logs_dir)))
    _sups.append(sup)
    return sup


async def _model(settings, model_id: str = "m1", *, backend: str | None = None):
    with sqlite3.connect(settings.db_path) as db:
        db.execute(
            "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, "
            "gpu_indices, tensor_parallel_size, dtype, max_model_len, "
            "gpu_memory_utilization, trust_remote_code, extra_args, status, "
            "pulled_bytes, pulled_total, last_error, backend) "
            "VALUES (?, ?, 'o/r', 'main', ?, 2, NULL, NULL, 0.9, 0, '[]', 'loading', "
            "0, NULL, NULL, ?)",
            (model_id, f"{model_id}-served", json.dumps([0, 1]), backend),
        )
        db.commit()
    async with open_db(settings.db_path) as db:
        row = await ModelRepo(db).get(model_id)
    assert row is not None
    return row


def _row(settings, model_id: str = "m1") -> tuple[str, str | None]:
    with sqlite3.connect(settings.db_path) as db:
        return db.execute(
            "SELECT status, last_error FROM models WHERE id = ?", (model_id,)
        ).fetchone()


def _log(settings, model_id: str, text: str) -> None:
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    (settings.logs_dir / f"{model_id}.log").write_text(text)


async def _until(what: str, cond: Any, limit_s: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + limit_s
    while not cond():
        assert loop.time() < end, f"timed out: {what}"
        await asyncio.sleep(0.005)


def _ok_probe() -> Any:
    async def probe(**_: Any) -> ProbeResult:
        return ProbeResult(ok=True, detail="ok")

    return probe


async def _start(settings, sup, model, *, port: int = 10001, **kw: Any) -> asyncio.Task[None]:
    task = asyncio.create_task(
        start_engine(settings, sup, _Ports(), model, port, None, **kw)  # type: ignore[arg-type]
    )
    sup.register_load_runner(model.id, task)
    return task


async def _loaded(fake: FakeLmw, model_id: str = "m1") -> int:
    await _until("the load registered", lambda: model_id in fake.outcomes)
    return int(fake.outcomes[model_id][0])


def _verbs(fake: FakeLmw, model_id: str = "m1") -> list[tuple[str, Any]]:
    out = []
    for method, path, body in fake.requests:
        parts = path.split("/")
        if len(parts) == 3 and parts[0] == "models" and parts[1] == model_id:
            if parts[2] in ("load", "state", "unload", "load-end"):
                out.append((parts[2], body if parts[2] != "load" else None))
            elif parts[2] == "load-outcome" and method == "GET":
                continue
    return out


# ---- the load body -------------------------------------------------------------


async def test_load_sends_meta_runner_with_usual_times(fake, settings):
    model = await _model(settings)
    from app.runtime.supervisor import _resolve_engine_image
    from app.runtime.variants import baked_engine_version

    image = _resolve_engine_image(model)
    baked = baked_engine_version(model.backend) if image is None else None
    fp = load_fingerprint(model, image, baked_engine_version=baked)
    async with open_db(settings.db_path) as db:
        for total in (100.0, 120.0, 140.0):
            await LoadHistoryRepo(db).record("m1", fp, total, {Step.WEIGHTS: total / 2})
    sup = _sup(settings)
    with patch("app.models.routes_api.warmup_probe", new=_ok_probe()):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(task, 5)

    [body] = fake.bodies("models/m1/load")
    runner = body["meta"]["runner"]
    assert runner == {
        "health_path": "/health",
        "backend": "vllm",
        "policy": {
            "warn_s": settings.load_stall_warn_s,
            "give_up_s": settings.load_stall_timeout_s,
            "max_s": settings.load_max_s,
        },
        "usual_total_s": 120.0,
        "usual_steps": {"WEIGHTS": 60.0},
        "log_path": str(settings.logs_dir / "m1.log"),
        "gpu_indices": [0, 1],
    }


async def test_load_without_history_sends_null_usual(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    with (
        patch("app.models.routes_api.warmup_probe", new=_ok_probe()),
        patch("app.models.routes_api._read_usual_sync", side_effect=OSError("locked")),
    ):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(task, 5)
    runner = fake.bodies("models/m1/load")[0]["meta"]["runner"]
    assert runner["usual_total_s"] is None
    assert runner["usual_steps"] == {}


# ---- healthy ---------------------------------------------------------------------


async def test_healthy_warms_up_marks_ready_and_writes_as_today(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    spawned: list[int] = []
    probe_calls: list[dict[str, Any]] = []

    async def probe(**kw: Any) -> ProbeResult:
        probe_calls.append(kw)
        # The warm-up runs between the two marks.
        assert sup.get_state("m1").value == "warming"
        return ProbeResult(ok=True, detail="ok")

    with patch("app.models.routes_api.warmup_probe", new=probe):
        task = await _start(settings, sup, model, on_spawn=spawned.append)
        gen = await _loaded(fake)
        assert _row(settings)[0] == "loading"
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(task, 5)

    assert spawned == [gen]
    assert probe_calls[0]["port"] == 10001
    assert probe_calls[0]["host"] == "127.0.0.1"
    assert probe_calls[0]["model_id"] == sup.get_engine_model_id("m1")
    assert _row(settings) == ("loaded", None)
    with sqlite3.connect(settings.db_path) as db:
        rt = db.execute(
            "SELECT pid, port, health_ok FROM model_runtime WHERE model_id = 'm1'"
        ).fetchone()
        hist = db.execute(
            "SELECT total_s, steps_json FROM model_load_history WHERE model_id = 'm1'"
        ).fetchall()
    assert rt == (fake.pid, 10001, 1)
    # lmw's `ready` answer is the load history.
    assert hist == [(12.5, '{"WARMUP":1.5,"WEIGHTS":4.0}')]
    await routes_api._drain_lmw_background()
    assert _verbs(fake) == [
        ("load", None),
        ("state", {"to": "warming"}),
        ("state", {"to": "ready"}),
        ("load-end", {"generation": gen}),
    ]


async def test_probe_failure_text_and_engine_left_running(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)

    async def probe(**_: Any) -> ProbeResult:
        return ProbeResult(ok=False, detail="HTTP 503")

    with patch("app.models.routes_api.warmup_probe", new=probe):
        task = await _start(settings, sup, model)
        gen = await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(task, 5)
    assert _row(settings) == (
        "failed",
        "HTTP 503; subprocess still holding GPUs — force-unload to release",
    )
    await routes_api._drain_lmw_background()
    # No unload; the load is ended in lmw (its runner stops, the progress entry goes).
    assert _verbs(fake) == [
        ("load", None),
        ("state", {"to": "warming"}),
        ("load-end", {"generation": gen}),
    ]
    assert fake.outcomes["m1"][2] is True
    assert "m1" in fake.entries


async def test_superseded_during_warmup_writes_nothing(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)

    async def probe(**_: Any) -> ProbeResult:
        sup._generation["m1"] += 1  # a newer load took the model meanwhile (#275)
        return ProbeResult(ok=True, detail="ok")

    with patch("app.models.routes_api.warmup_probe", new=probe):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(task, 5)
    assert _row(settings) == ("loading", None)
    assert ("state", {"to": "ready"}) not in _verbs(fake)


# ---- health timeout (#274) -------------------------------------------------------


async def _timeout_error(fake, settings, model_id: str, log: str | None) -> str | None:
    if log is not None:
        _log(settings, model_id, log)
    model = await _model(settings, model_id)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    await _loaded(fake, model_id)
    fake.set_outcome(model_id, "health_timeout", elapsed_s=7200.0)
    await asyncio.wait_for(task, 5)
    status, last_error = _row(settings, model_id)
    assert status == "failed"
    await routes_api._drain_lmw_background()
    assert not any(v == "unload" for v, _ in _verbs(fake, model_id))
    assert model_id in fake.entries  # left running, as today
    return last_error


async def test_health_timeout_without_log_is_the_generic_text(fake, settings):
    assert await _timeout_error(fake, settings, "t1", None) == GENERIC_TIMEOUT


async def test_health_timeout_unrecognised_log_appends_bounded_raw_tail(fake, settings):
    early = "EARLY-MARKER-XYZ-000"
    filler = "\n".join(
        f"INFO loading weights shard {i:03d} of 200 padding-padding-padding" for i in range(120)
    )
    distinct = "Capturing CUDA graph shapes:  45%|####---- | 450/1000 [00:42<00:51, 10.7it/s]"
    log = early + "\n" + filler + "\n" + distinct + "\n"
    last_error = await _timeout_error(fake, settings, "t2", log)
    tail = routes_api._bounded_log_tail(routes_api._read_engine_log_tail(settings, "t2"))
    assert last_error == (
        f"{GENERIC_TIMEOUT}\n--- engine log tail (no recognised failure pattern) ---\n{tail}"
    )
    assert distinct in last_error
    assert early not in last_error


async def test_health_timeout_recognised_log_keeps_pattern_diagnosis_only(fake, settings):
    log = (
        "RAW-TAIL-SENTINEL-999 must never appear in a pattern-matched diagnosis\n"
        "ValueError: To serve at least one request with the models's max seq "
        "len (262144), (16.0 GiB KV cache is needed, which is larger than the "
        "available KV cache memory (9.6 GiB). Based on the available memory, "
        "the estimated maximum model length is 157216. Try increasing "
        "`gpu_memory_utilization` or decreasing `max_model_len`.\n"
    )
    last_error = await _timeout_error(fake, settings, "t3", log)
    assert last_error is not None
    assert "health timeout" not in last_error
    assert "157216" in last_error
    assert last_error.endswith("(subprocess still holding GPUs — force-unload to release)")
    assert "RAW-TAIL-SENTINEL-999" not in last_error


# ---- give-up ---------------------------------------------------------------------


async def _give_up_error(
    fake, settings, model_id: str, *, reason: str, fatal: bool, log: str | None
) -> str | None:
    if log is not None:
        _log(settings, model_id, log)
    model = await _model(settings, model_id)
    sup = _sup(settings)
    status_at_unload: list[Any] = []

    def watch(method: str, path: str, body: Any) -> None:
        if path == f"models/{model_id}/unload":
            status_at_unload.append((_row(settings, model_id), body))

    fake.on_request = watch
    task = await _start(settings, sup, model)
    await _loaded(fake, model_id)
    fake.set_outcome(model_id, "gave_up", reason=reason, fatal=fatal)
    await _until("the force-unload", lambda: bool(status_at_unload))
    await asyncio.wait({task}, timeout=5)
    # Exactly one `failed` write, BEFORE the force-unload (today's order).
    [(row, body)] = status_at_unload
    assert row[0] == "failed"
    assert body == {"force": True}
    await _until("unloaded", lambda: model_id not in fake.entries)
    assert _row(settings, model_id) == row
    return row[1]


async def test_give_up_without_log_keeps_exact_string(fake, settings):
    last_error = await _give_up_error(
        fake, settings, "g1", reason="no progress for 20 min", fatal=False, log=None
    )
    assert last_error == "no progress for 20 min" + GAVE_UP


async def test_give_up_appends_the_unrecognised_tail(fake, settings):
    log = "INFO step 1\nINFO step 2 still going\n"
    last_error = await _give_up_error(
        fake, settings, "g2", reason="no progress for 20 min", fatal=False, log=log
    )
    assert last_error == (
        "no progress for 20 min" + GAVE_UP + "\n--- engine log tail (no recognised failure "
        "pattern) ---\nINFO step 1\nINFO step 2 still going"
    )


async def test_fatal_give_up_appends_the_tail(fake, settings):
    reason = "engine load failed and the engine will not recover (x)"
    assert (
        await _give_up_error(fake, settings, "g3", reason=reason, fatal=True, log=None)
        == reason + GAVE_UP
    )
    last_error = await _give_up_error(
        fake, settings, "g4", reason=reason, fatal=True, log="boom line\n"
    )
    assert last_error == reason + GAVE_UP + "\n--- engine log tail ---\nboom line"


async def test_give_up_during_warmup_writes_failed_and_unloads(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    probe_started = asyncio.Event()
    release = asyncio.Event()

    async def probe(**_: Any) -> ProbeResult:
        probe_started.set()
        await release.wait()
        return ProbeResult(ok=True, detail="ok")

    with patch("app.models.routes_api.warmup_probe", new=probe):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(probe_started.wait(), 5)
        fake.set_outcome("m1", "gave_up", reason="no progress for 20 min")
        # Written while the probe still runs (today's timing), then force-unloaded.
        await _until("failed", lambda: _row(settings)[0] == "failed")
        assert _row(settings) == ("failed", "no progress for 20 min" + GAVE_UP)
        await _until("unloaded", lambda: "m1" not in fake.entries)
        release.set()
        await asyncio.wait({task}, timeout=5)
    assert task.done()
    assert _row(settings) == ("failed", "no progress for 20 min" + GAVE_UP)
    verbs = _verbs(fake)
    assert ("state", {"to": "ready"}) not in verbs
    assert [v for v, _ in verbs].count("unload") == 1


async def test_give_up_of_a_superseded_load_writes_nothing(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    await _loaded(fake)
    # The fake registers the load before its answer reaches the supervisor's mirror.
    await _until("the mirror has the load", lambda: "m1" in sup._generation)
    sup._generation["m1"] += 1
    fake.set_outcome("m1", "gave_up", reason="no progress for 20 min")
    await asyncio.wait_for(task, 5)
    assert _row(settings) == ("loading", None)
    assert not any(v == "unload" for v, _ in _verbs(fake))


# ---- stopped, spawn failure, cancellation ------------------------------------------


async def test_engine_dies_while_loading_keeps_the_exit_text(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    await _loaded(fake)
    fake.exit_engine("m1", 3)
    await asyncio.wait_for(task, 5)
    await _until("on_exit wrote", lambda: _row(settings)[0] == "failed")
    assert _row(settings) == ("failed", "vllm subprocess exited unexpectedly (rc=3)")


async def test_spawn_failure_writes_failed_and_releases_the_port(fake, settings):
    import httpx

    model = await _model(settings)
    sup = _sup(settings)
    ports = _Ports()
    fake.load_answer = httpx.Response(
        409, json={"detail": "exec failed: no such file", "kind": "spawn_failed"}
    )
    await start_engine(settings, sup, ports, model, 10001)  # type: ignore[arg-type]
    status, last_error = _row(settings)
    assert status == "failed"
    assert last_error
    assert ports.released == [10001]
    assert "load-outcome" not in " ".join(fake.paths())


async def test_cancelled_load_ends_the_runner_in_lmw(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    gen = await _loaded(fake)
    await asyncio.sleep(0.05)  # waiting on the outcome
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await routes_api._drain_lmw_background()
    assert ("load-end", {"generation": gen}) in _verbs(fake)
    assert fake.outcomes["m1"][2] is True
    assert _row(settings) == ("loading", None)


async def test_outcome_poll_rides_out_lmw_errors(fake, settings):
    import httpx

    model = await _model(settings)
    sup = _sup(settings)
    failures = {"n": 0}
    real = fake.handle

    def flaky(req: httpx.Request) -> Any:
        if "load-outcome" in req.url.path and failures["n"] < 3:
            failures["n"] += 1
            if failures["n"] == 2:
                return httpx.Response(500, json={"detail": "boom"})
            raise httpx.ConnectError("refused")
        return real(req)

    import app.system.lmw_internal as li

    with (
        patch.object(li, "_transport", httpx.MockTransport(flaky)),
        patch("app.models.routes_api.warmup_probe", new=_ok_probe()),
    ):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await asyncio.wait_for(task, 5)
    assert failures["n"] == 3
    assert _row(settings) == ("loaded", None)


async def test_force_unload_cancels_the_runner_as_the_watchdog_expects(fake, settings):
    # watchdog._restart awaits the runner task and reads ``cancelled()`` to tell a
    # superseded restart from a failed one; behind lmw the outcome wait is where an
    # unload finds it.
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    gen = await _loaded(fake)
    await asyncio.sleep(0.05)
    await sup.unload("m1", force=True)
    await asyncio.wait({task}, timeout=5)
    assert task.cancelled()
    await routes_api._drain_lmw_background()
    assert ("load-end", {"generation": gen}) in _verbs(fake)
    assert _row(settings) == ("loading", None)


# ---- review fixes ------------------------------------------------------------------


def _failing_failed_write() -> Any:
    real = ModelRepo.update_status

    async def update_status(self: Any, model_id: str, status: str, **kw: Any) -> Any:
        if status == "failed":
            raise RuntimeError("database is locked (test)")
        return await real(self, model_id, status, **kw)

    return update_status


async def test_give_up_write_failure_is_contained(fake, settings, caplog):
    model = await _model(settings)
    sup = _sup(settings)
    with patch.object(ModelRepo, "update_status", _failing_failed_write()):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "gave_up", reason="no progress for 20 min")
        await asyncio.wait_for(task, 5)  # returns: nothing escapes start_engine
    assert task.exception() is None
    assert "give-up handling failed for m1" in caplog.text
    assert _row(settings) == ("loading", None)


async def test_give_up_write_failure_during_warmup_is_contained(fake, settings, caplog):
    model = await _model(settings)
    sup = _sup(settings)
    gave_up = asyncio.Event()

    async def probe(**_: Any) -> ProbeResult:
        fake.set_outcome("m1", "gave_up", reason="no progress for 20 min")
        await gave_up.wait()
        return ProbeResult(ok=True, detail="ok")

    with (
        patch("app.models.routes_api.warmup_probe", new=probe),
        patch.object(ModelRepo, "update_status", _failing_failed_write()),
    ):
        task = await _start(settings, sup, model)
        await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await _until("give-up handled", lambda: "give-up handling failed for m1" in caplog.text)
        gave_up.set()
        await asyncio.wait_for(task, 5)
    assert task.exception() is None
    assert ("state", {"to": "ready"}) not in _verbs(fake)


async def test_stopped_while_the_engine_still_runs_marks_failed(fake, settings, caplog):
    # lmw's runner ended without a decision (a panic in lmw): the engine still runs
    # and nothing else would move the row out of 'loading'.
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    await _loaded(fake)
    fake.set_outcome("m1", "stopped")
    await asyncio.wait_for(task, 5)
    assert _row(settings) == (
        "failed",
        "lmw stopped watching the load; engine still running — force-unload to release",
    )
    assert "lmw stopped watching the load of m1" in caplog.text
    assert "m1" in fake.entries  # left running, as a health timeout leaves it


async def test_stopped_then_exit_in_the_window_keeps_the_exit_text(fake, settings):
    # lmw's runner records ``stopped`` (it saw the run dead) a moment before the exit is
    # recorded: the still-running check waits for it, so the exit text (#282) wins.
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    await _loaded(fake)
    fake.set_outcome("m1", "stopped")
    # The exit lands 0.3 s later, inside the check's wait (with no wait, the check
    # answered "still running" at once and "lmw stopped watching" was written).
    await asyncio.sleep(0.3)
    assert not task.done()
    fake.exit_engine("m1", 3)
    await asyncio.wait_for(task, 5)
    await _until("on_exit wrote", lambda: _row(settings)[0] == "failed")
    assert _row(settings) == ("failed", "vllm subprocess exited unexpectedly (rc=3)")


async def test_stopped_by_an_unload_from_lmw_writes_nothing(fake, settings):
    model = await _model(settings)
    sup = _sup(settings)
    task = await _start(settings, sup, model)
    await _loaded(fake)
    fake._do_unload("m1", True)  # the engine is gone in lmw
    await asyncio.wait_for(task, 5)
    assert _row(settings)[1] != (
        "lmw stopped watching the load; engine still running — force-unload to release"
    )


async def test_warmup_watch_ends_when_the_load_closes(fake, settings):
    # A closed healthy load answers the warm-up watch as ``stopped`` (no endless poll).
    model = await _model(settings)
    sup = _sup(settings)
    hold = asyncio.Event()

    async def probe(**_: Any) -> ProbeResult:
        await hold.wait()
        return ProbeResult(ok=True, detail="ok")

    with patch("app.models.routes_api.warmup_probe", new=probe):
        task = await _start(settings, sup, model)
        gen = await _loaded(fake)
        fake.set_outcome("m1", "healthy")
        await _until("warming", lambda: ("state", {"to": "warming"}) in _verbs(fake))
        watch = asyncio.create_task(sup.wait_load_outcome("m1", gen, skip="healthy"))
        await asyncio.sleep(0.05)
        assert not watch.done()
        fake._close("m1", gen)
        got = await asyncio.wait_for(watch, 2)
        assert got.kind == "stopped"
        hold.set()
        await asyncio.wait_for(task, 5)
    # The load's own watch ended the same way; the load went on to ready.
    assert _row(settings) == ("loaded", None)


async def test_outcome_poll_does_not_spin_on_early_not_done(fake, settings):
    import httpx

    import app.system.lmw_internal as li

    polls = {"n": 0}

    def quick(req: httpx.Request) -> Any:
        polls["n"] += 1
        return httpx.Response(200, json={"done": False})

    sup = _sup(settings)
    with patch.object(li, "_transport", httpx.MockTransport(quick)):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(sup.wait_load_outcome("m1", 1), 1.2)
    assert 2 <= polls["n"] <= 4, polls
