"""A state save that needs room asks the block daemon to free it (dead models' blocks first)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from app.tiering import ledger as lg
from app.tiering.ledger import SharedDisk
from app.tiering.llamacpp import Book, LlamaCppAdapter, ModelState


class Disk:
    """A shared disk: the cap, the blocks on it, and a fake daemon that frees them."""

    def __init__(self, cap: int, blocks: int, dead: int) -> None:
        self.cap, self.blocks, self.dead = cap, blocks, dead
        self.calls: list[tuple[int, bool]] = []
        self.fail = False

    async def reclaim(self, n: int, dead_only: bool) -> int:
        self.calls.append((n, dead_only))
        if self.fail:
            raise RuntimeError("daemon down")
        pool = self.dead if dead_only else self.blocks
        freed = min(n, pool)
        self.blocks -= freed
        self.dead = max(0, self.dead - freed)
        return freed

    async def refresh(self) -> None:
        pass

    def shared(self) -> SharedDisk:
        return SharedDisk(
            cap_bytes=self.cap,
            other_bytes=lambda: self.blocks,
            reclaim=self.reclaim,
            refresh=self.refresh,
        )


@pytest.fixture(autouse=True)
def _roomy_volume(monkeypatch):
    monkeypatch.setattr(lg, "disk_usage", lambda p: (10**13, 10**13))


def _state(tmp_path: Path, disk: Disk, max_bytes: int = 10**9) -> ModelState:
    st = ModelState(directory=tmp_path, epoch="e", max_bytes=max_bytes)
    st.shared = disk.shared()
    return st


async def test_dead_blocks_are_reclaimed_before_any_state_is_evicted(tmp_path):
    disk = Disk(cap=1000, blocks=900, dead=900)
    st = _state(tmp_path, disk)
    st.record("old", "old.bin", 10, 80, 1.0)  # an existing state of 80 bytes
    ok = await LlamaCppAdapter()._make_room(st, 200, "new")
    assert ok and "old" in st.sessions  # the old state was NOT evicted
    assert disk.calls and disk.calls[0][1] is True  # dead blocks first


async def test_own_states_go_before_live_blocks(tmp_path):
    disk = Disk(cap=1000, blocks=500, dead=0)  # blocks of a loaded model: not dead
    st = _state(tmp_path, disk)
    st.record("a", "a.bin", 10, 300, 1.0)
    st.record("b", "b.bin", 10, 150, 2.0)
    ok = await LlamaCppAdapter()._make_room(st, 400, "new")
    assert ok and set(st.sessions) <= {"b"} and "a" not in st.sessions  # oldest state evicted
    assert disk.blocks == 500 and all(dead for _, dead in disk.calls)  # live blocks untouched


async def test_live_blocks_are_the_last_resort(tmp_path):
    disk = Disk(cap=1000, blocks=900, dead=0)
    st = _state(tmp_path, disk)
    ok = await LlamaCppAdapter()._make_room(st, 300, "new")
    assert ok and disk.blocks <= 700
    assert [d for _, d in disk.calls] == [True, False]  # dead tried, then any, oldest first


async def test_no_shortfall_means_no_call(tmp_path):
    disk = Disk(cap=1000, blocks=100, dead=100)
    st = _state(tmp_path, disk)
    assert await LlamaCppAdapter()._make_room(st, 200, "new")
    assert disk.calls == []


async def test_a_failing_daemon_never_fails_the_save_path(tmp_path):
    disk = Disk(cap=1000, blocks=900, dead=900)
    disk.fail = True
    st = _state(tmp_path, disk)
    assert await LlamaCppAdapter()._make_room(st, 200, "new") is False  # cannot fit: skipped
    st2 = _state(tmp_path, Disk(cap=1000, blocks=100, dead=100))
    assert await LlamaCppAdapter()._make_room(st2, 200, "new") is True  # room without the daemon


async def test_a_state_that_cannot_fit_even_with_every_block_gone_is_skipped(tmp_path):
    disk = Disk(cap=100, blocks=50, dead=50)
    st = _state(tmp_path, disk)
    assert await LlamaCppAdapter()._make_room(st, 500, "new") is False


def test_shortfall_is_capped_by_what_the_blocks_hold(tmp_path):
    disk = Disk(cap=1000, blocks=300, dead=0)
    st = _state(tmp_path, disk)
    assert st.block_shortfall(5000, "s") == 300  # cannot free more than the blocks
    assert st.block_shortfall(10, "s") == 0
    assert ModelState(directory=tmp_path, epoch="e").block_shortfall(10**9, "s") == 0  # no sharing


async def test_the_manager_wires_the_daemon_client_and_remeasures(tmp_path):
    from app.runtime.backends.llamacpp import slot_dir
    from app.tiering.manager import CacheManager

    class Client:
        def __init__(self) -> None:
            self.asked: list[tuple[int, bool]] = []

        def hello(self):
            return {"protocol": 1, "minor": 4}

        def reclaim_nvme(self, n: int, *, dead_only: bool, deadline_s: float | None = None) -> int:
            self.asked.append((n, dead_only))
            return n

    sizes = iter([900, 400])
    mgr = CacheManager(block_usage=lambda root: next(sizes))
    client = Client()
    mgr.set_kv_client_source(lambda: client)
    slot_dir.set_disk_root(tmp_path, 1000)
    try:
        shared = await mgr._shared_disk(tmp_path / "slot-states" / "m")
        assert shared is not None and shared.other_bytes() == 900
        assert await shared.reclaim(500, True) == 500
        await shared.refresh()
        assert client.asked == [(500, True)] and shared.other_bytes() == 400
        mgr.set_kv_client_source(lambda: None)  # daemon down
        assert await shared.reclaim(500, True) == 0
    finally:
        slot_dir.set_disk_root(None)


async def test_own_states_are_not_fixed_usage_for_the_fallback(tmp_path):
    # cap 1000, live blocks 500, own states 300, new state 600: evicting the states leaves
    # 100 of the blocks to go, not 400
    disk = Disk(cap=1000, blocks=500, dead=0)
    st = _state(tmp_path, disk)
    st.record("a", "a.bin", 10, 300, 1.0)
    assert st.block_shortfall(600, "new", own_evictable=True) == 100
    assert await LlamaCppAdapter()._make_room(st, 600, "new")
    assert disk.calls[-1] == (100, False) and disk.blocks == 400


async def test_no_call_when_evicting_own_states_covers_it(tmp_path):
    disk = Disk(cap=1000, blocks=500, dead=500)
    st = _state(tmp_path, disk)
    st.record("a", "a.bin", 10, 300, 1.0)
    assert await LlamaCppAdapter()._make_room(st, 450, "new")
    assert disk.calls == [] and "a" not in st.sessions


TB = 10**12  # a volume of 1 TB: its floor is 150 GB


async def test_no_live_block_reclaim_when_the_volume_floor_cannot_be_met(tmp_path, monkeypatch):
    # the volume is nearly full of something else: all of the blocks together do not cover it
    free = 100 * 10**9
    monkeypatch.setattr(lg, "disk_usage", lambda p: (TB, free))  # floor 150 GB
    disk = Disk(cap=10**15, blocks=20 * 10**9, dead=0)
    st = _state(tmp_path, disk)
    assert await LlamaCppAdapter()._make_room(st, 10**9, "new") is False
    assert disk.calls == [] and disk.blocks == 20 * 10**9  # not even the dead pass


async def test_live_blocks_go_when_they_do_cover_the_floor(tmp_path, monkeypatch):
    g = 10**9
    disk = Disk(cap=10**15, blocks=100 * g, dead=0)
    monkeypatch.setattr(lg, "disk_usage", lambda p: (TB, 100 * g + 100 * g - disk.blocks))
    st = _state(tmp_path, disk)
    assert await LlamaCppAdapter()._make_room(st, g, "new") is True  # floor 150, free 100, need 1
    assert disk.calls[-1] == (51 * g, False)  # 150 - (100 - 1)


async def test_no_live_block_reclaim_when_the_state_exceeds_the_model_cap(tmp_path):
    disk = Disk(cap=1000, blocks=900, dead=0)
    st = _state(tmp_path, disk, max_bytes=300)
    assert await LlamaCppAdapter()._make_room(st, 400, "new") is False
    assert disk.blocks == 900 and disk.calls == []


class KV:
    """A fake daemon client: its minor, the reply it gives (None: failed), how long it takes."""

    def __init__(self, minor: int = 4, reply: int | None = 0, delay: float = 0.0) -> None:
        self.minor, self.reply, self.delay = minor, reply, delay
        self.asked: list[tuple[int, bool, float | None]] = []
        self.hellos = 0

    def hello(self):
        self.hellos += 1
        return {"protocol": 1, "minor": self.minor}

    def reclaim_nvme(self, n: int, *, dead_only: bool, deadline_s: float | None = None):
        self.asked.append((n, dead_only, deadline_s))
        time.sleep(self.delay)
        return self.reply


@pytest.fixture
def disk_root(tmp_path):
    from app.runtime.backends.llamacpp import slot_dir

    slot_dir.set_disk_root(tmp_path, 1000)
    yield tmp_path / "slot-states" / "m"
    slot_dir.set_disk_root(None)


async def _mgr(kv, directory, usage=900):
    from app.tiering.manager import CacheManager

    mgr = CacheManager(block_usage=lambda root: usage)
    mgr.set_kv_client_source(lambda: kv)
    shared = await mgr._shared_disk(directory)
    assert shared is not None
    return mgr, shared


async def test_the_request_carries_the_one_deadline(disk_root):
    from app.tiering import manager as mg

    kv = KV(reply=0)
    _, shared = await _mgr(kv, disk_root)
    await shared.reclaim(5, False)
    assert kv.asked == [(5, False, mg.RECLAIM_DEADLINE_S)]


async def test_a_failed_reply_invalidates_the_figure_and_backs_off_for_every_model(disk_root):
    kv = KV(reply=None)  # failed, refused or timed out: the outcome is unknown
    mgr, shared = await _mgr(kv, disk_root)
    assert await shared.reclaim(5, True) == 0
    assert mgr._blocks_at == float("-inf")
    assert await shared.reclaim(5, True) == 0  # a second model's save, during the backoff
    assert len(kv.asked) == 1


async def test_a_reply_that_took_the_whole_deadline_backs_off(disk_root, monkeypatch):
    from app.tiering import manager as mg

    monkeypatch.setattr(mg, "RECLAIM_DEADLINE_S", 0.1)
    kv = KV(reply=0, delay=0.1)
    _, shared = await _mgr(kv, disk_root)
    await shared.reclaim(5, True)
    await shared.reclaim(5, True)
    assert len(kv.asked) == 1


async def test_the_daemon_minor_is_read_once_and_a_prompt_zero_backs_off_briefly(disk_root):
    kv = KV(reply=0)
    mgr, shared = await _mgr(kv, disk_root)
    await shared.reclaim(5, True)
    await shared.reclaim(5, False)  # the live ask is not held back by the dead one's zero
    await shared.reclaim(5, True)  # but a second dead ask right away is
    assert [d for _, d, _ in kv.asked] == [True, False] and kv.hellos == 1


async def test_a_slow_executor_is_not_a_slow_daemon(disk_root, monkeypatch):
    import asyncio as aio

    from app.tiering import manager as mg

    monkeypatch.setattr(mg, "RECLAIM_DEADLINE_S", 0.2)
    kv = KV(reply=0)
    _, shared = await _mgr(kv, disk_root)
    real = aio.to_thread

    async def late(fn, *a, **kw):
        await aio.sleep(0.3)  # queued behind other threads
        return await real(fn, *a, **kw)

    monkeypatch.setattr(mg.asyncio, "to_thread", late)
    await shared.reclaim(5, False)
    monkeypatch.setattr(mg.asyncio, "to_thread", real)
    mgr_calls = len(kv.asked)
    await shared.reclaim(5, True)  # not backed off: the daemon answered at once
    assert len(kv.asked) == mgr_calls + 1


async def test_an_unknown_outcome_is_remeasured_before_the_final_room_check(disk_root):
    sizes = iter([800, 100])
    from app.tiering.manager import CacheManager

    kv = KV(reply=None)
    mgr = CacheManager(block_usage=lambda root: next(sizes))
    mgr.set_kv_client_source(lambda: kv)
    shared = await mgr._shared_disk(disk_root)
    assert shared is not None and shared.other_bytes() == 800
    st = ModelState(directory=disk_root, epoch="e", max_bytes=10**9)
    st.shared = shared
    assert await LlamaCppAdapter()._make_room(st, 500, "new") is True  # the daemon did free it
    assert shared.other_bytes() == 100


async def test_concurrent_saves_do_not_ask_for_the_same_bytes_twice(disk_root):
    from app.tiering.manager import CacheManager

    freed = {"n": 0}

    class Kv(KV):
        def reclaim_nvme(self, n, *, dead_only, deadline_s=None):
            time.sleep(0.05)
            self.asked.append((n, dead_only, deadline_s))
            freed["n"] += n
            return n

    kv = Kv()
    mgr = CacheManager(block_usage=lambda root: 800 - freed["n"])
    mgr.set_kv_client_source(lambda: kv)
    shared = await mgr._shared_disk(disk_root)
    assert shared is not None  # cap 1000, blocks 800: a 500 byte state needs 300 of them
    sts = []
    for _ in range(2):
        st = ModelState(directory=disk_root, epoch="e", max_bytes=10**9)
        st.shared = shared
        sts.append(st)
    ok = await asyncio.gather(*(LlamaCppAdapter()._make_room(st, 500, "s") for st in sts))
    assert all(ok)
    assert sum(n for n, _, _ in kv.asked) <= 300  # what was needed, once


async def test_the_failsafe_is_rearmed_around_a_reclaim(disk_root):
    kv = KV(reply=0)
    _, shared = await _mgr(kv, disk_root)
    st = ModelState(directory=disk_root, epoch="e", max_bytes=10**9)
    st.shared = shared
    armed: list[float] = []

    class Eng:
        def rearm(self, limit_s: float) -> None:
            armed.append(limit_s)

    await LlamaCppAdapter()._make_room(st, 500, "s", Eng())
    assert len(armed) >= 2 and armed[0] > 0 and armed[-1] == 0  # up for the ask, back after


async def test_a_zero_holds_back_larger_asks_until_the_blocks_change(disk_root):
    # A zero means no segment could go: a growing session's bigger ask cannot do better, so it
    # must not reach the daemon again until something on the disk changed.
    kv = KV(reply=0)
    mgr, shared = await _mgr(kv, disk_root)
    await shared.reclaim(5, True)
    await shared.reclaim(5, True)  # same size: held back
    await shared.reclaim(50, True)  # larger, nothing changed: held back too
    assert [n for n, _, _ in kv.asked] == [5]
    mgr._blocks_bytes += 64  # the blocks on the disk changed since the zero
    await shared.reclaim(50, True)
    assert [n for n, _, _ in kv.asked] == [5, 50]


async def test_another_client_object_is_asked_for_its_minor(disk_root):
    kv = KV(reply=5)
    mgr, shared = await _mgr(kv, disk_root)
    await shared.reclaim(5, False)
    kv2 = KV(minor=3, reply=5)
    mgr.set_kv_client_source(lambda: kv2)
    assert await shared.reclaim(5, False) == 0  # a minor 3 daemon: no live reclaim
    assert kv2.hellos == 1 and kv2.asked == []


class _Rearm:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def rearm(self, limit_s: float) -> None:
        self.calls.append(limit_s)


async def test_a_save_whose_room_was_made_by_another_models_reclaim_goes_ahead(tmp_path):
    from app.tiering import ledger as lgr
    from app.tiering import llamacpp as lc

    disk = Disk(cap=1000, blocks=600, dead=0)
    sh = disk.shared()
    sh.lock = asyncio.Lock()
    st = _state(tmp_path, disk)
    st.shared = sh
    old = lc.RECLAIM_LOCK_WAIT_S
    lc.RECLAIM_LOCK_WAIT_S = 0.2
    try:
        await sh.lock.acquire()  # model A is mid-ask

        async def a_finishes() -> None:
            await asyncio.sleep(0.3)  # B's dead phase has given up on the lock by now
            disk.blocks = 300  # A freed enough for B too
            sh.lock.release()

        t = asyncio.create_task(a_finishes())
        assert await LlamaCppAdapter()._make_room(st, 500, "b") is True
        await t
        assert st.stats.skipped_no_room == 0 and disk.calls == []
    finally:
        lc.RECLAIM_LOCK_WAIT_S = old
    assert lgr.RECLAIM_LOCK_WAIT_S == 2.0


async def test_a_busy_lock_skips_the_reclaim_promptly_and_leaves_the_failsafe_alone(tmp_path):
    from app.tiering import llamacpp as lc

    disk = Disk(cap=1000, blocks=900, dead=900)
    sh = disk.shared()
    sh.lock = asyncio.Lock()
    st = _state(tmp_path, disk)
    st.shared = sh
    eng = _Rearm()
    old = lc.RECLAIM_LOCK_WAIT_S
    lc.RECLAIM_LOCK_WAIT_S = 0.05
    try:
        await sh.lock.acquire()  # a holder that outlasts the wait
        t0 = time.monotonic()
        assert await LlamaCppAdapter()._make_room(st, 500, "b", eng) is False
        assert time.monotonic() - t0 < 0.5
    finally:
        lc.RECLAIM_LOCK_WAIT_S = old
        sh.lock.release()
    assert disk.calls == [] and eng.calls and eng.calls[-1] == 0  # re-armed, then back to normal


async def test_an_old_daemon_is_never_sent_a_live_reclaim(disk_root):
    kv = KV(minor=3, reply=50)
    mgr, shared = await _mgr(kv, disk_root)
    assert await shared.reclaim(100, False) == 0 and kv.asked == []
    assert await shared.reclaim(100, True) == 50  # dead-only may go; its deadline is ignored
    assert mgr._blocks_at == float("-inf")  # but how long it ran is unknown: measure again


async def test_a_measure_started_before_a_reclaim_cannot_stamp_a_stale_figure(disk_root):
    import threading

    from app.tiering.manager import CacheManager

    kv = KV(reply=None)
    mgr = CacheManager(block_usage=lambda root: 900)
    mgr.set_kv_client_source(lambda: kv)
    shared = await mgr._shared_disk(disk_root)
    assert shared is not None
    release = threading.Event()
    mgr._block_usage = lambda root: (release.wait(5), 700)[1]  # the slow measure
    mgr._blocks_at = float("-inf")
    measure = asyncio.create_task(mgr._measure_blocks())
    await asyncio.sleep(0.05)
    await shared.reclaim(5, True)  # fails: invalidates while the measure is in flight
    release.set()
    await measure
    assert mgr._blocks_at == float("-inf")  # the in-flight figure was not stamped fresh


async def test_a_flush_of_several_slots_asks_a_failing_daemon_once(tmp_path, disk_root):
    kv = KV(reply=None)
    _, shared = await _mgr(kv, disk_root)
    st = ModelState(directory=disk_root, epoch="e", max_bytes=10**9)
    st.shared = shared
    st.min_tokens = 1
    st.bytes_per_token = 100.0

    class Eng:
        async def save(self, slot, filename):
            return {"n_saved": 10, "n_written": 1000}

    for i in range(6):
        st.book[i] = Book(f"s{i}", 10, st.seq, 1.0, dirty=True)
    await LlamaCppAdapter()._flush_dirty(st, Eng(), except_slot=None)
    assert len(kv.asked) == 1
    assert st.stats.skipped_no_room == 6  # each skipped save counted once


async def test_a_skipped_save_is_counted_and_logged_once(tmp_path, caplog):
    import logging

    disk = Disk(cap=100, blocks=50, dead=50)
    st = _state(tmp_path, disk)
    with caplog.at_level(logging.INFO):
        assert await LlamaCppAdapter()._make_room(st, 500, "new") is False
    assert st.stats.skipped_no_room == 1
    assert len([r for r in caplog.records if "not saved" in r.getMessage()]) == 1


async def test_a_phase_one_that_found_nothing_still_evicts_own_states(tmp_path):
    disk = Disk(cap=1000, blocks=600, dead=0)  # nothing dead: the dead pass frees 0
    st = _state(tmp_path, disk)
    st.record("a", "a.bin", 10, 300, 1.0)
    assert await LlamaCppAdapter()._make_room(st, 400, "new") is True
    assert "a" not in st.sessions


async def test_a_save_that_fits_after_the_fallback_is_not_counted(tmp_path):
    disk = Disk(cap=1000, blocks=900, dead=0)
    st = _state(tmp_path, disk)
    assert await LlamaCppAdapter()._make_room(st, 300, "new") is True
    assert st.stats.skipped_no_room == 0


async def test_an_abandoned_ask_invalidates_the_block_figure(disk_root):
    kv = KV(reply=300, delay=0.5)
    mgr, shared = await _mgr(kv, disk_root)
    assert mgr._blocks_at != float("-inf")
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(shared.reclaim(500, False), 0.05)
    assert mgr._blocks_at == float("-inf")  # measured again at the next use


async def test_the_manager_subtracts_what_was_freed_when_the_remeasure_fails(disk_root):
    from app.tiering.manager import CacheManager

    calls = {"n": 0}

    def usage(root):
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError("du failed")
        return 900

    kv = KV(reply=300)
    mgr = CacheManager(block_usage=usage)
    mgr.set_kv_client_source(lambda: kv)
    shared = await mgr._shared_disk(disk_root)
    assert shared is not None and shared.other_bytes() == 900
    assert await shared.reclaim(500, False) == 300
    await shared.refresh()
    assert shared.other_bytes() == 600  # the stale 900 less what the daemon freed
    assert mgr._blocks_at == float("-inf")  # not marked fresh: measured again next time


def test_book_import_is_used():  # keeps the Book name exercised for the type checker
    assert Book("s", 1, 0, 0.0).dirty is True
