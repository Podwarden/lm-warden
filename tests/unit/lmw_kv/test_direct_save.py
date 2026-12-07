"""Saves written from the GPU straight into the daemon's slots (``LMW_KV_SAVE_DIRECT=1``): the
slot lifecycle, on the fake daemon client with fake events (no torch needed). Byte identity with
the staged path is in ``test_gather.py``."""

from __future__ import annotations

import threading
import time
from typing import Any

from lmw_kv import connector_logic as cl
from tests.unit.lmw_kv.test_connector_logic import (
    NAMES,
    SIZES,
    STORE_IDS,
    AnyGroup,
    FakeClient,
    _saves,
)

# ---- the slot lifecycle -------------------------------------------------------------


class Events:
    """Fake events: ``record`` hands out a numbered token, ``wait`` notes the host sync."""

    def __init__(self) -> None:
        self.n = 0
        self.synced: list[int] = []

    def record(self) -> int:
        self.n += 1
        return self.n

    def wait_done(self, ev: int) -> None:
        self.synced.append(ev)


def _job() -> cl.DirectSave:
    return cl.DirectSave(_saves(), fwd="fwd")


def _go(
    fc: FakeClient,
    job: cl.DirectSave,
    ev: Events,
    copies: list[tuple[int, Any, int]],
    *,
    same: bool = True,
    limit: int = 1 << 20,
    copy_raises: bool = False,
) -> int:
    def copy_one(j: cl.DirectSave, gid: int, bid: Any, off: int) -> None:
        if copy_raises:
            raise RuntimeError("cuda")
        copies.append((gid, bid, off))

    return cl.run_direct_save(
        fc, job, STORE_IDS, NAMES, SIZES, limit, copy_one, lambda j: None, ev.record,
        ev.wait_done, lambda: same,
    )  # fmt: skip


def _fc() -> FakeClient:
    fc = FakeClient()
    fc.offsets_override = AnyGroup({"*": 0})
    return fc


def test_a_direct_save_copies_into_the_begun_slots_waits_then_commits() -> None:
    fc, ev, copies = _fc(), Events(), []
    job = _job()
    assert _go(fc, job, ev, copies) == 3
    assert len(copies) == 3 and job.copied == 3
    assert ev.synced == [1] and job.done == 1  # waited for the copies before committing
    assert len(fc.ops("commit_save")) == 3 and fc.ops("abort_save") == []
    order = [c[0] for c in fc.calls]
    assert order.index("commit_save") > order.index("begin_save")


def test_blocks_already_stored_are_not_copied() -> None:
    fc, ev, copies = _fc(), Events(), []
    fc.stored.add((STORE_IDS[_saves()[0].gid], _saves()[0].key))
    assert _go(fc, _job(), ev, copies) == 2 and len(copies) == 2


def test_a_failing_copy_aborts_every_slot_and_commits_nothing() -> None:
    fc, ev, copies = _fc(), Events(), []
    assert _go(fc, _job(), ev, copies, copy_raises=True) == 0
    assert fc.ops("commit_save") == [] and len(fc.ops("abort_save")) >= 1
    assert ev.synced == []


def test_a_replaced_ram_file_aborts_after_the_copies() -> None:
    fc, ev, copies = _fc(), Events(), []
    assert _go(fc, _job(), ev, copies, same=False) == 0
    assert fc.ops("commit_save") == [] and len(fc.ops("abort_save")) == 3


def test_an_out_of_range_slot_is_aborted_and_never_copied() -> None:
    fc, ev, copies = _fc(), Events(), []
    fc.offsets_override = AnyGroup({"*": 1 << 20})
    assert _go(fc, _job(), ev, copies, limit=1 << 20) == 0
    assert copies == [] and len(fc.ops("abort_save")) == 3


def test_a_cancelled_save_copies_nothing_and_aborts_its_slots() -> None:
    fc, ev, copies = _fc(), Events(), []
    job = _job()
    job.cancelled = True  # the next step could not wait for it
    assert _go(fc, job, ev, copies) == 0
    assert copies == [] and fc.ops("commit_save") == []
    assert len(fc.ops("abort_save")) >= 1


# ---- the barrier before the next step -------------------------------------------------


def test_settle_returns_the_last_event_of_a_finished_job() -> None:
    d, ev = cl.DirectSaves(wait_s=1.0), Events()
    job = _job()
    d.submit(job)
    job.done = ev.record()
    d.finish(job)
    assert d.settle(ev.record) == 1
    assert d.settle(ev.record) == 1  # nothing open: the same barrier again
    assert cl.DirectSaves().settle(ev.record) is None  # nothing was ever saved


def test_settle_waits_for_a_job_that_is_still_enqueueing() -> None:
    d, ev = cl.DirectSaves(wait_s=5.0), Events()
    job = _job()
    d.submit(job)

    def finish_later() -> None:
        time.sleep(0.1)
        job.copied, job.done = 2, ev.record()
        d.finish(job)

    t = threading.Thread(target=finish_later)
    t.start()
    t0 = time.monotonic()
    got = d.settle(ev.record)
    t.join()
    assert got == 1 and time.monotonic() - t0 >= 0.09 and not job.cancelled


def test_settle_cancels_a_job_that_does_not_make_it_and_covers_its_copies() -> None:
    d, ev = cl.DirectSaves(wait_s=0.05), Events()
    stuck, begun = _job(), _job()
    begun.copied = 2  # it enqueued two copies, then the daemon stopped answering
    d.submit(stuck)
    d.submit(begun)
    got = d.settle(ev.record)
    assert stuck.cancelled and begun.cancelled and d.cancelled_jobs == 2
    assert got == 1  # an event recorded after the copies enqueued so far
    # a late-arriving copy of the cancelled job is refused, so its slots are aborted
    fc, copies = _fc(), []
    assert _go(fc, stuck, ev, copies) == 0 and copies == []
    assert len(fc.ops("abort_save")) >= 1


def test_a_job_with_no_copies_cancelled_needs_no_wait() -> None:
    d, ev = cl.DirectSaves(wait_s=0.01), Events()
    job = _job()
    d.submit(job)
    assert d.settle(ev.record) is None and job.cancelled and ev.n == 0
