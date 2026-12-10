"""#278 — ``_restart`` claims the model, never clobbers a load it did not start, and
repairs the row when its own spawn fails.

The orphan reap itself runs in ``lmw`` (``POST models/<id>/reap-orphans``, slice 1);
these tests answer it from ``FakeLmw``. The reaper's own cases are ``reaper.rs``'s.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from app.runtime import watchdog as wd
from tests.conftest import wait_until_async
from tests.unit.runtime.lmw_sup import fake_lmw


class _Handle:
    def __init__(self, pid, returncode=None):
        self.pid = pid
        self.returncode = returncode


# --- #278 slice 2: a restart never clobbers a load it did not start ----------
#
# _restart must (a) run its spawn as a REGISTERED load runner, so an operator's
# force-unload can cancel it the way it cancels a /load, and (b) drop its
# terminal 'failed' write whenever a newer load has since owned the model (the
# generation moved, or an engine this attempt did not spawn is running). The
# _LoadSup stub plays the real Supervisor's relevant roles: it tracks the
# generation, the running handle, and the registered runner — whose cancel() is
# exactly what Supervisor.unload does to a force-unloaded load's runner.


class _LoadSup:
    def __init__(self, pid=None):
        self._handles = {}
        self._generation = {}
        self._load_runners = {}
        self._claims = {}
        self.unloads = []
        if pid is not None:
            self._handles["m1"] = _Handle(pid)

    def claim(self, model_id, holder):
        current = self._claims.get(model_id)
        if current is None or current == holder:
            self._claims[model_id] = holder
            return None
        return current

    def release_claim(self, model_id, holder):
        if self._claims.get(model_id) == holder:
            del self._claims[model_id]

    def get_pid(self, model_id):
        h = self._handles.get(model_id)
        return h.pid if h else None

    def get_generation(self, model_id):
        return self._generation.get(model_id, 0)

    def is_running(self, model_id):
        h = self._handles.get(model_id)
        return h is not None and h.returncode is None

    def register_load_runner(self, model_id, task):
        self._load_runners[model_id] = task

    async def unload(self, model_id, *, force=False):
        self.unloads.append((model_id, force))
        self._handles.pop(model_id, None)
        runner = self._load_runners.pop(model_id, None)
        if runner is not None and not runner.done():
            runner.cancel()


class _RestartNullDB:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return False


class _RestartAlloc:
    def __init__(self):
        self.released = []

    def allocate(self):
        return 10000

    def release(self, p):
        self.released.append(p)


def _wire_restart(monkeypatch, *, sup, start_engine, row=None):
    """Point every _restart collaborator at fakes so the ONLY real code running
    is _restart itself. Returns (writes, app_state, settings) where writes
    records every (kind, value, last_error) update_status/set_prior_status call.

    ``row`` overrides what the (single) FakeRepo read returns — the default is
    a loaded row with prior_status='loaded'; pass e.g. {'status': 'loading',
    'prior_status': None} to model a row that moved under _restart's feet."""
    from app.runtime import watchdog

    writes = []

    class FakeRepo:
        def __init__(self, db):
            pass

        async def get(self, mid):
            if row is not None:
                return SimpleNamespace(id=mid, **row)
            return SimpleNamespace(id=mid, prior_status="loaded", status="loaded")

        async def update_status(self, mid, status, last_error=None):
            writes.append(("status", status, last_error))

        async def set_prior_status(self, mid, prior):
            writes.append(("prior", prior, None))

    monkeypatch.setattr(watchdog, "open_db", lambda *a, **k: _RestartNullDB())
    monkeypatch.setattr(watchdog, "ModelRepo", FakeRepo)
    fake_lmw(monkeypatch)  # answers reap-orphans: nothing to kill
    monkeypatch.setattr("app.models.routes_api.start_engine", start_engine)
    app_state = SimpleNamespace(supervisor=sup, port_allocator=_RestartAlloc())
    settings = SimpleNamespace(db_path="x.db")
    return writes, app_state, settings


@pytest.mark.asyncio
async def test_restart_does_not_write_failed_when_a_newer_load_supersedes_the_spawn(monkeypatch):
    """#278 — a concurrent operator load wins: it bumps the generation and
    starts the engine while our respawn is still running. The mark_warming
    RuntimeError our attempt then hits must not write 'failed' over a load we
    did not start (the exact 2026-09-30 production row)."""

    async def superseded_start_engine(*a, **k):
        # The newer load owns the model by the time our spawn errors out:
        # generation moved, and an engine we did not spawn is running.
        sup._generation["m1"] = sup.get_generation("m1") + 1
        sup._handles["m1"] = _Handle(999999)
        raise RuntimeError("cannot mark warming from state ModelState.WARMING: expected LOADING")

    sup = _LoadSup(pid=800137)
    writes, app_state, settings = _wire_restart(
        monkeypatch, sup=sup, start_engine=superseded_start_engine
    )

    out = await wd._restart(settings, app_state, "m1", None)

    assert out == "superseded", "a superseded restart must say so, not pretend it loaded"
    assert ("status", "loading", None) in writes, "it still marks 'loading' before spawning"
    failed = [w for w in writes if w[:2] == ("status", "failed")]
    assert not failed, (
        f"a restart that did not start the winning load must not write 'failed' over it "
        f"(writes={writes})"
    )
    # Only the pre-spawn set_prior_status (the 'loading' write's flag restore)
    # may happen; the failure path's restore must be dropped too.
    assert [w for w in writes if w[0] == "prior"] == [("prior", "loaded", None)]


@pytest.mark.asyncio
async def test_restart_still_repairs_state_when_the_spawn_fails_on_its_own(monkeypatch):
    """Control — the SAME mark_warming RuntimeError with NO concurrent load
    (generation unchanged, nothing running) still writes 'failed' and restores
    prior_status. This pins the 2026-08-18 11.5-hour fix: the generation guard
    must not swallow a respawn that genuinely failed on its own merits."""

    async def failing_start_engine(*a, **k):
        # No concurrent load: generation unchanged, no engine running.
        raise RuntimeError("cannot mark warming from state ModelState.WARMING: expected LOADING")

    sup = _LoadSup(pid=800137)
    writes, app_state, settings = _wire_restart(
        monkeypatch, sup=sup, start_engine=failing_start_engine
    )

    with pytest.raises(RuntimeError, match="cannot mark warming"):
        await wd._restart(settings, app_state, "m1", None)

    failed = [w for w in writes if w[:2] == ("status", "failed")]
    assert failed, "a respawn that failed on its own must still repair the row back to 'failed'"
    assert "cannot mark warming" in (failed[-1][2] or ""), "the spawn error must survive"
    assert ("prior", "loaded", None) in writes, "the restart flag must be restored"


@pytest.mark.asyncio
async def test_restart_returns_superseded_when_a_force_unload_cancels_the_restart(monkeypatch):
    """#278 — an operator force-unload during an in-flight restart must cancel
    the restart's spawn (as it does to a /load's runner) and leave the model
    alone: no 'failed' write, no exception, just 'superseded'."""
    release = asyncio.Event()

    async def blocking_start_engine(*a, **k):
        await release.wait()  # the spawn is in flight when the operator unloads

    sup = _LoadSup(pid=800137)
    writes, app_state, settings = _wire_restart(
        monkeypatch, sup=sup, start_engine=blocking_start_engine
    )

    restart_task = asyncio.create_task(wd._restart(settings, app_state, "m1", None))
    await wait_until_async(
        lambda: "m1" in sup._load_runners,
        what="the restart to register its load runner",
    )
    # The operator's force-unload cancels the registered spawn, exactly as
    # Supervisor.unload does to a force-unloaded load's runner.
    await sup.unload("m1", force=True)
    await wait_until_async(lambda: restart_task.done(), what="the restart to settle")

    assert not restart_task.cancelled(), "a superseded restart must not look cancelled"
    assert restart_task.exception() is None, "a superseded restart must not raise"
    assert restart_task.result() == "superseded"
    assert not [
        w for w in writes if w[:2] == ("status", "failed")
    ], f"a force-unloaded restart must not write 'failed' (writes={writes})"


@pytest.mark.asyncio
async def test_restart_reraises_its_own_cancellation(monkeypatch):
    """Guard — cancelling _restart ITSELF (a warden shutdown) must still raise
    CancelledError. Swallowing it would let it escape into
    restore_after_warden_restart/restart_crashed_models' `except Exception` and
    run_watchdog_forever would then re-raise, killing the watchdog loop. It must
    also not leave the half-started spawn running."""
    release = asyncio.Event()

    async def blocking_start_engine(*a, **k):
        await release.wait()

    sup = _LoadSup(pid=800137)
    _writes, app_state, settings = _wire_restart(
        monkeypatch, sup=sup, start_engine=blocking_start_engine
    )

    restart_task = asyncio.create_task(wd._restart(settings, app_state, "m1", None))
    await wait_until_async(
        lambda: "m1" in sup._load_runners,
        what="the restart to register its load runner",
    )
    # The watchdog cancels _restart itself, not the load runner.
    restart_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await restart_task

    runner = sup._load_runners.get("m1")
    assert runner is not None, "the restart must have registered its spawn before being cancelled"
    await wait_until_async(lambda: runner.done(), what="the abandoned spawn to be cancelled")
    assert runner.cancelled(), "a cancelled restart must not leave its spawn running"


# --- #278 slice 1: a restart claims the model and re-checks the fresh row ----
#
# The claim stops a concurrent /load or a second restart cold. The fresh-row
# recheck is the second line of defence for movement the claim cannot cover
# (an operator force-unload can still rewrite the row under a restart that
# already holds the claim) — restore/sweep/check_once hand in their own
# predicate so a stale trigger snapshot can never drive a respawn that is no
# longer warranted.


@pytest.mark.asyncio
async def test_restart_backs_off_when_another_writer_already_holds_the_claim(monkeypatch):
    """#278 slice 1 — an operator /load already holds the claim. _restart must
    not unload a load it did not start: it backs off with 'skipped: load in
    flight' and touches neither the engine nor the row."""

    async def no_start_engine(*a, **k):
        raise AssertionError("the refused restart must never reach the spawn")

    sup = _LoadSup(pid=None)
    sup.claim("m1", "load")  # an operator load is in flight
    writes, app_state, settings = _wire_restart(monkeypatch, sup=sup, start_engine=no_start_engine)

    out = await wd._restart(settings, app_state, "m1", None)

    assert out == "skipped: load in flight"
    assert not sup.unloads, "a refused restart must not unload the load it did not start"
    assert not writes, "a refused restart must not write to the row"
    assert "m1" not in sup._load_runners, "a refused restart must not register a runner"


@pytest.mark.asyncio
async def test_restart_skips_when_the_fresh_row_is_no_longer_restartable(monkeypatch):
    """#278 slice 1 — by the time _restart acts, the row is 'loading' with no
    prior_status: a /load is in flight that the trigger's snapshot could not
    see. The fresh-row recheck must veto the unload — no engine touch, no
    write."""

    async def no_start_engine(*a, **k):
        raise AssertionError("a recheck-vetoed restart must never reach the spawn")

    def recheck(row):
        return row.status == "loaded"

    sup = _LoadSup(pid=800137)
    writes, app_state, settings = _wire_restart(
        monkeypatch,
        sup=sup,
        start_engine=no_start_engine,
        row={"prior_status": None, "status": "loading"},
    )

    out = await wd._restart(settings, app_state, "m1", None, recheck=recheck)

    assert out == "skipped: row changed"
    assert not sup.unloads
    assert not writes


@pytest.mark.asyncio
async def test_restart_recheck_uses_the_callers_wants_restart_predicate(monkeypatch):
    """#278 slice 1 — the recheck is the caller's own wants_restart predicate,
    run against a FRESH read. A fresh 'loaded' row with no prior_status is not
    restartable (there is no crash to repair), so the restart skips it: the
    predicate is the authority, not the stale snapshot that triggered the
    restart."""

    async def no_start_engine(*a, **k):
        raise AssertionError("a recheck-vetoed restart must never reach the spawn")

    sup = _LoadSup(pid=800137)
    writes, app_state, settings = _wire_restart(
        monkeypatch,
        sup=sup,
        start_engine=no_start_engine,
        row={"prior_status": None, "status": "loaded"},
    )

    out = await wd._restart(settings, app_state, "m1", None, recheck=wd.wants_restart)

    assert out == "skipped: row changed"
    assert not sup.unloads
    assert not writes
