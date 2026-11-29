"""The llama.cpp slot disk tier (app/proxy/slot_tier.py) against a fake llama-server.

The fake mimics the upstream behaviour measured on b12644: ``--kv-unified`` with
``--cache-idle-slots`` clears every idle slot when a new completion task starts; saving a
cleared slot "succeeds" with zero tokens; a restore needs free room in the shared pool; a
request pinned with ``id_slot`` to a busy slot waits.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.tiering import ledger as lg
from app.tiering import llamacpp as lc
from app.tiering.adapter import CachePolicy
from app.tiering.gate import Gate
from app.tiering.llamacpp import EngineError, LlamaCppAdapter


class SlotTier(LlamaCppAdapter):
    """The adapter with the engine passed in (a fake llama-server) instead of an HTTP client."""

    async def plan(self, model, *, epoch, directory, engine, session, prompt_tokens):  # type: ignore[override]
        return await self.plan_with(
            model.id,
            CachePolicy.from_model(model),
            epoch,
            directory,
            engine,
            session,
            prompt_tokens,
        )


MIN = 1000


class FakeEngine:
    def __init__(self, tmp: Path, n_slots: int = 4, pool: int = 10**9, bytes_per_token: int = 10):
        self.dir = tmp
        self.tokens = {i: 0 for i in range(n_slots)}  # tokens held per slot
        self.who: dict[int, str | None] = {i: None for i in range(n_slots)}
        self.processing: set[int] = set()
        self.pool = pool
        self.bpt = bytes_per_token
        self.calls: list[tuple] = []
        self.fail_save = False
        self.fail_restore_with: int | None = None
        # what each saved file holds, so restore can rebuild it
        self._size: dict[str, int] = {}
        self._who: dict[str, str] = {}

    # llama-server behaviour -------------------------------------------------------
    def launch(self, slot: int | None, session: str, tokens: int, *, pinned_prefix: bool = True):
        """A completion task starts: idle slots are cleared (cache-idle-slots + kv-unified)."""
        if slot is None:
            free = [i for i in self.tokens if i not in self.processing]
            slot = min(free, key=lambda i: self.tokens[i])
        for i in self.tokens:
            if i not in self.processing and i != slot:
                self.tokens[i], self.who[i] = 0, None
        reused = self.tokens[slot] if self.who[slot] == session else 0
        self.tokens[slot], self.who[slot] = tokens, session
        self.processing.add(slot)
        return slot, reused

    def end(self, slot: int) -> None:
        self.processing.discard(slot)

    # the HTTP API ------------------------------------------------------------------
    async def slots(self):
        self.calls.append(("slots",))
        return [{"id": i, "is_processing": i in self.processing} for i in self.tokens]

    async def save(self, slot, filename):
        self.calls.append(("save", slot, filename))
        if self.fail_save:
            raise EngineError("boom", status=500)
        n = self.tokens[slot]
        (self.dir / filename).write_bytes(b"x")
        return {"n_saved": n, "n_written": n * self.bpt + 720}

    async def restore(self, slot, filename):
        self.calls.append(("restore", slot, filename))
        if self.fail_restore_with:
            raise EngineError("x", status=self.fail_restore_with)
        p = self.dir / filename
        if not p.exists():
            raise EngineError("no file", status=400)
        n = self._size[filename]
        if sum(self.tokens.values()) - self.tokens[slot] + n > self.pool:
            raise EngineError("no room", status=400)
        self.tokens[slot], self.who[slot] = n, self._who[filename]
        return {"n_restored": n, "n_read": n * self.bpt}

    async def erase(self, slot):
        self.calls.append(("erase", slot))
        n, self.tokens[slot], self.who[slot] = self.tokens[slot], 0, None
        return {"n_erased": n}


class RecordingEngine(FakeEngine):
    async def save(self, slot, filename):
        res = await super().save(slot, filename)
        self._size[filename], self._who[filename] = self.tokens[slot], self.who[slot] or ""
        (self.dir / filename).write_bytes(b"x" * 1)
        return res


def model(**kw):
    d = dict(
        id="m",
        cache_tier="on",
        backend="llamacpp",
        cache_min_tokens=MIN,
        cache_max_gb=60,
    )
    d.update(kw)
    return SimpleNamespace(**d)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture(autouse=True)
def _fast_gate(monkeypatch):
    monkeypatch.setattr(lc, "DISPATCH_HOLD_S", 0.0)
    # plenty of room unless a test says otherwise
    monkeypatch.setattr(lg, "disk_usage", lambda path: (10**13, 10**13))


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    return SimpleNamespace(
        tier=SlotTier(clock=clock), eng=RecordingEngine(tmp_path), dir=tmp_path, clock=clock
    )


async def turn(env, session, tokens, *, mdl=None, epoch="e1", end=True):
    """One pinned-or-not request through the tier and the fake engine; returns (slot, reused)."""
    mdl = mdl or model()
    plan = await env.tier.plan(
        mdl, epoch=epoch, directory=env.dir, engine=env.eng, session=session, prompt_tokens=tokens
    )
    env.tier.dispatched(plan)
    slot, reused = env.eng.launch(plan.slot, session or "anon", tokens)
    await asyncio.sleep(0)
    if end:
        env.eng.end(slot)
        env.tier.finish(plan, ok=True, prompt_tokens=tokens)
        await drain(env)
    return plan, slot, reused


async def drain(env):
    await asyncio.sleep(0)
    while env.tier._tasks:
        await asyncio.gather(*list(env.tier._tasks))
    await asyncio.sleep(0)


async def test_small_requests_are_never_pinned(env):
    plan, *_ = await turn(env, "a", MIN - 1)
    assert plan.slot is None
    assert not any(c[0] in ("save", "restore") for c in env.eng.calls)


async def test_long_session_is_pinned_and_saved_when_it_ends(env):
    plan, slot, _ = await turn(env, "a", 5000)
    assert plan.slot == slot
    saves = [c for c in env.eng.calls if c[0] == "save"]
    assert len(saves) == 1 and saves[0][1] == slot
    assert env.tier.stats("m")["saves"] == 1
    assert env.tier.stats("m")["bytes_on_disk"] == 5000 * 10 + 720


async def test_session_returns_to_its_slot_when_nothing_ran_between(env):
    _, slot1, _ = await turn(env, "a", 5000)
    plan, slot2, reused = await turn(env, "a", 5200)
    assert slot2 == slot1 and reused == 5000
    assert not any(c[0] == "restore" for c in env.eng.calls)
    assert env.tier.stats("m")["affinity_hits"] == 1


async def test_displaced_session_is_restored_from_disk(env):
    _, slot1, _ = await turn(env, "a", 5000)
    # another client launches: llama.cpp clears the idle slots
    await turn(env, "b-small", 50)
    assert env.eng.tokens[slot1] == 0
    plan, slot2, reused = await turn(env, "a", 5300)
    assert plan.restored_tokens == 5000 and plan.slot is not None
    assert reused == 5000  # the prefix survived: only the new tokens are prefilled
    assert env.tier.stats("m")["restores"] == 1


async def test_dirty_slot_is_flushed_before_another_request_is_forwarded(env, monkeypatch):
    _, slot1, _ = await turn(env, "a", 5000)
    env.clock.t += 5  # inside the save interval: the second save is deferred
    await turn(env, "a", 5400)  # same slot, newest state not saved (fresh file)
    assert sum(1 for c in env.eng.calls if c[0] == "save") == 1
    env.eng.calls.clear()
    # a different client arrives: the newest state must be saved BEFORE its launch clears it
    plan = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="other", prompt_tokens=10
    )
    assert env.eng.calls[0][0] == "slots" or env.eng.calls[0][0] == "save"
    assert [c for c in env.eng.calls if c[0] == "save"]
    assert env.eng.tokens[slot1] == 5400  # still intact at the time of the save
    env.tier.finish(plan, ok=True, prompt_tokens=10)


async def test_save_of_a_cleared_slot_is_discarded(env):
    _, slot1, _ = await turn(env, "a", 5000, end=False)
    # simulate the race: the slot is cleared before the save lands
    env.eng.tokens[slot1] = 0
    st = env.tier._states["m"]
    env.eng.end(slot1)
    b = lc.Book("a", 5000, st.seq, 1.0)
    st.book[slot1] = b
    ok = await env.tier._save(st, env.eng, slot1, b)
    assert ok is False
    assert "a" not in st.sessions
    assert not list(env.dir.glob("*.bin"))  # the empty file is deleted
    assert st.stats.save_failures == 1


async def test_failed_save_does_not_fail_or_record(env):
    env.eng.fail_save = True
    plan, *_ = await turn(env, "a", 5000)
    assert plan.slot is not None
    assert env.tier.stats("m")["files"] == 0


async def test_new_save_supersedes_the_old_file(env):
    await turn(env, "a", 5000)
    first = set(p.name for p in env.dir.glob("*.bin"))
    env.clock.t += 100
    await turn(env, "a", 6000)
    second = set(p.name for p in env.dir.glob("*.bin"))
    assert len(second) == 1 and first != second


async def test_cap_deletes_oldest_first(env):
    m = model(cache_max_gb=1)
    env.eng = RecordingEngine(env.dir, bytes_per_token=100_000)  # 10k tokens = 1 GB
    await turn(env, "a", 5000, mdl=m)  # 0.5 GB
    env.clock.t += 100
    await turn(env, "b", 5000, mdl=m)  # 0.5 GB: total just over 1 GB
    env.clock.t += 100
    await turn(env, "c", 5000, mdl=m)
    s = env.tier._states["m"]
    assert set(s.sessions) == {"c"}
    assert env.tier.stats("m")["evicted_by_cap"] >= 2
    assert len(list(env.dir.glob("*.bin"))) == 1


async def test_engine_run_change_deletes_everything(env):
    await turn(env, "a", 5000)
    assert list(env.dir.glob("*.bin"))
    plan = await env.tier.plan(
        model(), epoch="e2", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5000
    )
    env.tier.finish(plan, ok=False, prompt_tokens=5000)
    assert not list(env.dir.glob("*.bin"))
    assert plan.restored_tokens == 0  # nothing to restore into the new engine run


async def test_orphan_files_from_an_earlier_run_are_swept_but_not_the_operators(env):
    stale = env.dir / f"lmw-{'c' * 32}-9.bin"
    stale.write_bytes(b"x")
    (env.dir / "operator.bin").write_bytes(b"keep")
    await turn(env, "a", 50)
    assert not stale.exists()
    assert (env.dir / "operator.bin").exists()


async def test_restore_without_pool_room_makes_room_then_retries(env):
    env.eng = RecordingEngine(env.dir, pool=6000)
    _, slot1, _ = await turn(env, "a", 5000)
    await turn(env, "x", 50)  # clears slots
    # another long session is running and holds most of the pool
    plan_b = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="b", prompt_tokens=4000
    )
    env.tier.dispatched(plan_b)
    env.eng.launch(plan_b.slot, "b", 4000)
    plan_b_slot = plan_b.slot
    # 'a' returns: 5000 does not fit next to b's 4000 -> restore refused, falls back unpinned
    plan_a = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5300
    )
    assert plan_a.restored_tokens == 0  # fell back to a normal run, never failed the request
    assert env.tier.stats("m")["restore_failures"] == 1
    env.eng.end(plan_b_slot)
    env.tier.finish(plan_b, ok=True, prompt_tokens=4000)


async def test_restore_retries_after_erasing_idle_slots(env):
    env.eng = RecordingEngine(env.dir, pool=6000)
    await turn(env, "a", 5000)
    await turn(env, "x", 50)  # clears slots; 'x' now holds 50 tokens idle
    env.eng.tokens[3], env.eng.who[3] = 3000, "junk"  # idle junk filling the pool
    plan = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5300
    )
    assert plan.slot is not None and plan.restored_tokens == 5000
    assert env.tier.stats("m")["restore_failures"] == 0
    env.eng.launch(plan.slot, "a", 5300)
    env.eng.end(plan.slot)
    env.tier.finish(plan, ok=True, prompt_tokens=5300)
    await drain(env)


async def test_missing_file_falls_back_and_forgets_the_session(env):
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    for p in env.dir.glob("*.bin"):
        p.unlink()
    plan, slot, reused = await turn(env, "a", 5300)
    assert plan.restored_tokens == 0 and reused == 0
    assert env.tier.stats("m")["restore_failures"] == 1
    assert plan.slot is None  # forwarded unpinned, as logged
    # the session was forgotten, so the next turn is a first turn: pinned, saved afresh
    await turn(env, "a", 5400)
    assert env.tier.stats("m")["files"] == 1


async def test_compacted_session_is_not_restored(env):
    await turn(env, "a", 8000)
    await turn(env, "x", 50)
    plan, *_ = await turn(env, "a", 2000)  # prompt shrank below half the saved state
    assert plan.restored_tokens == 0
    assert not any(c[0] == "restore" for c in env.eng.calls)


async def test_sessions_do_not_share_files(env):
    await turn(env, "a", 5000)
    await turn(env, "b", 6000)
    s = env.tier._states["m"]
    assert s.sessions["a"].filename != s.sessions["b"].filename
    assert s.sessions["a"].filename.startswith("lmw-a-")


async def test_busy_slots_are_not_picked(env):
    p1 = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5000
    )
    env.tier.dispatched(p1)
    env.eng.launch(p1.slot, "a", 5000)
    p2 = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="b", prompt_tokens=5000
    )
    assert p2.slot is not None and p2.slot != p1.slot
    env.tier.finish(p2, ok=False, prompt_tokens=0)
    env.tier.finish(p1, ok=False, prompt_tokens=0)


async def test_all_slots_busy_forwards_unpinned(env):
    plans = []
    for i in range(4):
        p = await env.tier.plan(
            model(),
            epoch="e1",
            directory=env.dir,
            engine=env.eng,
            session=f"s{i}",
            prompt_tokens=5000,
        )
        env.tier.dispatched(p)
        env.eng.launch(p.slot, f"s{i}", 5000)
        plans.append(p)
    p5 = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="s5", prompt_tokens=5000
    )
    assert p5.slot is None
    for p in plans + [p5]:
        env.tier.finish(p, ok=False, prompt_tokens=0)


async def test_gate_serialises_planning_until_dispatch(env):
    p1 = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5000
    )
    # A restore/flush holds the gate; a plan with no I/O releases at once.
    assert not env.tier._states["m"].gate.locked() or p1.holds_gate
    env.tier.finish(p1, ok=False, prompt_tokens=0)
    assert not env.tier._states["m"].gate.locked()


async def test_failed_request_after_restore_erases_the_slot(env):
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    plan = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5300
    )
    assert plan.restored_tokens
    env.tier.finish(plan, ok=False, prompt_tokens=0)
    await drain(env)
    assert ("erase", plan.slot) in env.eng.calls
    assert env.eng.tokens[plan.slot] == 0


async def test_annotate_sets_tier_columns(env):
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    plan = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5300
    )
    req = SimpleNamespace(
        served_gpu_tokens=None, served_ram_tokens=None, served_nvme_tokens=None, load_s=None
    )
    env.tier.annotate(plan, req, 5000)
    assert (req.served_gpu_tokens, req.served_ram_tokens, req.served_nvme_tokens) == (0, 0, 5000)
    assert req.load_s is not None
    env.tier.finish(plan, ok=False, prompt_tokens=0)
    other = SimpleNamespace(served_nvme_tokens=None)
    env.tier.annotate(None, other, 10)
    assert other.served_nvme_tokens is None  # unpinned requests keep NULL tiers


async def test_engine_errors_never_raise(env):
    class Dead(FakeEngine):
        async def slots(self):
            raise EngineError("down")

    env.eng = Dead(env.dir)
    plan = await env.tier.plan(
        model(), epoch="e1", directory=env.dir, engine=env.eng, session="a", prompt_tokens=5000
    )
    assert plan.slot is None
    env.tier.finish(plan, ok=True, prompt_tokens=5000)


async def test_gate_hands_over_in_order():
    g = Gate()
    assert g.try_acquire()
    order = []

    async def w(n):
        await g.acquire()
        order.append(n)
        g.release()

    ts = [asyncio.create_task(w(i)) for i in range(3)]
    await asyncio.sleep(0)
    g.release()
    await asyncio.gather(*ts)
    assert order == [0, 1, 2] and not g.locked()


class _Volume:
    """A fake volume: free space = total - the bytes of the .bin files in the folder."""

    def __init__(self, directory: Path, total: int):
        self.dir, self.total = directory, total

    def __call__(self, path):
        used = sum(f.stat().st_size for f in self.dir.glob("*.bin"))
        return self.total, self.total - used


class SizedEngine(RecordingEngine):
    """Writes files of the size the save reports, so the fake volume sees them."""

    async def save(self, slot, filename):
        res = await super().save(slot, filename)
        (self.dir / filename).write_bytes(b"x" * res["n_written"])
        return res


async def test_cap_reached_evicts_oldest_and_still_saves_the_new_state(env):
    big = model(cache_max_gb=1)
    m = model(cache_max_gb=0.0011)  # room for two 0.5 MB states
    env.eng = SizedEngine(env.dir, bytes_per_token=100)  # 5000 tokens = 500 KB
    for sess in "abc":
        env.clock.t += 100
        await turn(env, sess, 5000, mdl=big)
    s = env.tier._states["m"]
    assert len(s.sessions) == 3
    env.clock.t += 100
    await turn(env, "d", 5000, mdl=m)
    assert set(s.sessions) == {"c", "d"}
    assert "d" in s.sessions  # the new state is always saved
    assert "a" not in s.sessions  # oldest went first
    assert len(list(env.dir.glob("*.bin"))) == len(s.sessions)


async def test_free_space_floor_evicts_oldest_and_still_saves(env, monkeypatch):
    env.eng = SizedEngine(env.dir, bytes_per_token=100)
    vol = _Volume(env.dir, total=10_000_000)
    monkeypatch.setattr(lg, "disk_usage", vol)
    monkeypatch.setattr(lg, "MIN_FREE_BYTES", 8_000_000)  # floor: 8 MB free of 10 MB
    for sess in "abc":
        env.clock.t += 100
        await turn(env, sess, 5000)  # ~0.5 MB each
    s = env.tier._states["m"]
    assert len(s.sessions) == 3
    # the volume gets tighter (something else filled it): 1.2 MB left for states
    vol.total = 9_400_000 + 1_000_000
    monkeypatch.setattr(lg, "MIN_FREE_BYTES", 9_400_000 - 1)
    env.clock.t += 100
    await turn(env, "d", 5000)
    assert "d" in s.sessions
    assert "a" not in s.sessions
    free = vol(None)[1]
    assert free >= 9_400_000 - 1


async def test_a_state_bigger_than_the_cap_is_the_only_thing_not_saved(env):
    env.eng = SizedEngine(env.dir, bytes_per_token=100)
    await turn(env, "a", 5000, mdl=model(cache_max_gb=1))
    s = env.tier._states["m"]
    env.clock.t += 100
    await turn(env, "b", 5000, mdl=model(cache_max_gb=0.0001))  # one state (500 KB) > cap
    # learned size known after the first save: b is skipped up front, a is untouched
    assert "a" in s.sessions and "b" not in s.sessions
    assert s.stats.skipped_no_room == 1


async def test_restore_refreshes_recency_so_an_active_session_is_evicted_last(env):
    big = model(cache_max_gb=1)
    m = model(cache_max_gb=0.00105)  # two states
    env.eng = SizedEngine(env.dir, bytes_per_token=100)
    for sess in "ab":
        env.clock.t += 100
        await turn(env, sess, 5000, mdl=big)
    await turn(env, "x", 50, mdl=big)  # clears the slots
    env.clock.t += 100
    await turn(env, "a", 5200, mdl=big)  # a returns: restored, so now the most recently used
    s = env.tier._states["m"]
    assert s.sessions["a"].used_at > s.sessions["b"].used_at
    env.clock.t += 100
    await turn(env, "c", 5000, mdl=m)
    assert "b" not in s.sessions and {"a", "c"} <= set(s.sessions)


async def test_the_file_index_is_bounded(env, monkeypatch):
    monkeypatch.setattr(lg, "MAX_SESSIONS", 2)
    for sess in "abc":
        env.clock.t += 100
        await turn(env, sess, 5000)
    assert len(env.tier._states["m"].sessions) == 2
    assert "c" in env.tier._states["m"].sessions


# ---- code-review fixes (MR 749) -----------------------------------------------------


class SlowEngine(RecordingEngine):
    """Slot I/O that takes time (a gate Event or a delay), like a cold-disk restore."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.save_delay = 0.0
        self.restore_delay = 0.0
        self.slots_delay = 0.0
        self.hang_restore = False
        self.in_io = 0

    async def slots(self):
        if self.slots_delay:
            await asyncio.sleep(self.slots_delay)
        return await super().slots()

    async def save(self, slot, filename):
        self.in_io += 1
        try:
            if self.save_delay:
                await asyncio.sleep(self.save_delay)
            return await super().save(slot, filename)
        finally:
            self.in_io -= 1

    async def restore(self, slot, filename):
        self.in_io += 1
        try:
            if self.hang_restore:
                await asyncio.sleep(3600)
            if self.restore_delay:
                await asyncio.sleep(self.restore_delay)
            return await super().restore(slot, filename)
        finally:
            self.in_io -= 1


def _slow(env):
    env.eng = SlowEngine(env.dir)
    return env.eng


async def _plan(env, mdl, session, tokens, epoch="e1"):
    return await env.tier.plan(
        mdl, epoch=epoch, directory=env.dir, engine=env.eng, session=session, prompt_tokens=tokens
    )


# 2: cancellation never leaves the gate locked
@pytest.mark.parametrize("where", ["slots", "save", "restore"])
async def test_cancelled_planning_releases_the_gate(env, where):
    eng = _slow(env)
    await turn(env, "a", 5000)
    if where == "slots":
        eng.slots_delay = 5
    elif where == "save":
        env.clock.t += 1  # newest state of 'a' unsaved (fresh file): another turn
        await turn(env, "a", 5400)
        eng.save_delay = 5
    else:
        await turn(env, "x", 50)  # clears the slots; 'a' must be restored
        eng.restore_delay = 5
    t = asyncio.ensure_future(_plan(env, model(), "a" if where != "save" else "b", 5300))
    await asyncio.sleep(0.05)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t
    assert not env.tier._states["m"].gate.locked()


# 4: the failsafe never fires under live I/O, and still fires for a stuck holder
async def test_failsafe_does_not_release_while_a_restore_is_running(env, monkeypatch):
    monkeypatch.setattr(lc, "GATE_FAILSAFE_S", 0.05)
    eng = _slow(env)
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    eng.restore_delay = 0.3
    t = asyncio.ensure_future(_plan(env, model(), "a", 5300))
    await asyncio.sleep(0.2)
    assert eng.in_io == 1 and env.tier._states["m"].gate.locked()
    plan = await t
    assert plan.restored_tokens == 5000
    env.tier.finish(plan, ok=False, prompt_tokens=0)


async def test_failsafe_still_frees_a_truly_stuck_holder(env, monkeypatch):
    monkeypatch.setattr(lc, "GATE_FAILSAFE_S", 0.05)
    monkeypatch.setattr(lc, "IO_TIMEOUT_S", 0.1)
    eng = _slow(env)
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    eng.hang_restore = True
    t = asyncio.ensure_future(_plan(env, model(), "a", 5300))
    await asyncio.sleep(0.5)
    assert not env.tier._states["m"].gate.locked()
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t


async def test_failsafe_frees_a_plan_that_is_never_dispatched(env, monkeypatch):
    monkeypatch.setattr(lc, "GATE_FAILSAFE_S", 0.05)
    eng = _slow(env)
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    eng.restore_delay = 0.01
    plan = await _plan(env, model(), "a", 5300)
    assert env.tier._states["m"].gate.locked()  # restored: held until dispatch
    await asyncio.sleep(0.2)
    assert not env.tier._states["m"].gate.locked()
    env.tier.finish(plan, ok=False, prompt_tokens=0)


# 6: a failed restore does not pin
async def test_failed_restore_leaves_the_request_unpinned(env):
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    env.eng.fail_restore_with = 500
    plan = await _plan(env, model(), "a", 5300)
    assert plan.slot is None and plan.body_edits == {}
    assert env.tier._states["m"].reserved == set()
    env.tier.finish(plan, ok=True, prompt_tokens=5300)


# 7: the launch counter moves only when a request is really handed to the engine
async def test_a_request_that_never_launches_keeps_affinity(env):
    _, slot1, _ = await turn(env, "a", 5000)
    p = await _plan(env, model(), "other", 50)  # planned, then the client went away
    env.tier.finish(p, ok=False, prompt_tokens=0)
    plan, slot2, reused = await turn(env, "a", 5200)
    assert slot2 == slot1 and reused == 5000
    assert not any(c[0] == "restore" for c in env.eng.calls)


async def test_dirty_book_is_not_dropped_without_a_launch(env):
    await turn(env, "a", 5000)
    env.clock.t += 1
    await turn(env, "a", 5400)  # dirty: the file is fresh
    st = env.tier._states["m"]
    (slot,) = [s for s, b in st.book.items() if b.dirty]
    for _ in range(3):  # eligible plans that never launch (cancelled before dispatch)
        p = await _plan(env, model(), "b", 5000)
        env.tier.finish(p, ok=False, prompt_tokens=0)
    # either still waiting to be saved, or saved by the plans' flush: never dropped unsaved
    b = st.book.get(slot)
    assert b is not None and b.session == "a"
    assert st.sessions["a"].tokens >= 5400 or b.dirty


async def test_unlaunched_pinned_request_keeps_the_book(env):
    _, slot1, _ = await turn(env, "a", 5000)
    p = await _plan(env, model(), "a", 5200)  # affinity pin, then cancelled before dispatch
    assert p.slot == slot1
    env.tier.finish(p, ok=False, prompt_tokens=0)
    plan, slot2, reused = await turn(env, "a", 5200)
    assert slot2 == slot1 and reused == 5000
    assert not any(c[0] == "restore" for c in env.eng.calls)


# 3: short and sessionless requests never wait on long I/O
async def test_short_request_takes_no_gate_and_no_slots_call(env):
    env.eng.calls.clear()
    plan = await _plan(env, model(), None, 100)
    assert plan.slot is None and not plan.holds_gate
    assert env.eng.calls == []
    assert not env.tier._states["m"].gate.locked()


async def test_sessionless_long_request_is_ineligible(env):
    env.eng.calls.clear()
    plan = await _plan(env, model(), None, 50_000)
    assert plan.slot is None and env.eng.calls == []


async def test_short_request_is_not_delayed_beyond_the_bound_by_a_slow_save(env, monkeypatch):
    monkeypatch.setattr(lc, "INELIGIBLE_WAIT_S", 0.2)
    eng = _slow(env)
    await turn(env, "a", 5000)
    env.clock.t += 1
    await turn(env, "a", 5400)  # dirty
    eng.save_delay = 5
    t0 = asyncio.get_running_loop().time()
    plan = await _plan(env, model(), None, 100)
    dt = asyncio.get_running_loop().time() - t0
    assert plan.slot is None
    assert 0.15 <= dt < 1.0
    assert env.tier.stats("m")["bypassed"] == 1
    # let the background flush finish quickly and tidy up
    eng.save_delay = 0
    for t in list(env.tier._tasks):
        t.cancel()
    await asyncio.sleep(0)


async def test_short_request_is_not_delayed_beyond_the_bound_by_a_slow_restore(env, monkeypatch):
    monkeypatch.setattr(lc, "INELIGIBLE_WAIT_S", 0.2)
    eng = _slow(env)
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    eng.restore_delay = 1.5
    big = asyncio.ensure_future(_plan(env, model(), "a", 5300))
    await asyncio.sleep(0.05)
    t0 = asyncio.get_running_loop().time()
    plan = await _plan(env, model(), None, 100)
    dt = asyncio.get_running_loop().time() - t0
    assert plan.slot is None and dt < 0.8
    big.cancel()
    with pytest.raises(asyncio.CancelledError):
        await big


async def test_short_request_waits_for_a_restore_that_finishes_within_the_bound(env, monkeypatch):
    """A slot being restored must not be cleared by another launch: the short request waits."""
    monkeypatch.setattr(lc, "INELIGIBLE_WAIT_S", 2.0)
    eng = _slow(env)
    await turn(env, "a", 5000)
    await turn(env, "x", 50)
    eng.restore_delay = 0.2
    big = asyncio.ensure_future(_plan(env, model(), "a", 5300))
    await asyncio.sleep(0.05)
    short = asyncio.ensure_future(_plan(env, model(), None, 100))
    await asyncio.sleep(0.05)
    assert not short.done()  # restore mid-flight
    plan_big = await big
    env.tier.dispatched(plan_big)
    await asyncio.sleep(0.01)
    plan_short = await asyncio.wait_for(short, 1.0)
    assert plan_big.restored_tokens == 5000 and plan_short.slot is None
    env.tier.finish(plan_big, ok=False, prompt_tokens=0)


async def test_short_request_flushes_a_dirty_slot_before_it_launches(env):
    _, slot1, _ = await turn(env, "a", 5000)
    env.clock.t += 1
    await turn(env, "a", 5400)  # dirty
    before = sum(1 for c in env.eng.calls if c[0] == "save")
    plan = await _plan(env, model(), None, 100)
    assert sum(1 for c in env.eng.calls if c[0] == "save") == before + 1
    assert env.eng.tokens[slot1] == 5400  # saved while still intact
    env.tier.dispatched(plan)


async def test_deferred_save_is_flushed_proactively_when_the_interval_ends(env, monkeypatch):
    monkeypatch.setattr(lc, "SAVE_MIN_INTERVAL_S", 0.15)
    await turn(env, "a", 5000)
    await turn(env, "a", 5400)  # inside the interval: deferred
    assert sum(1 for c in env.eng.calls if c[0] == "save") == 1
    await asyncio.sleep(0.4)
    await drain(env)
    assert sum(1 for c in env.eng.calls if c[0] == "save") == 2
