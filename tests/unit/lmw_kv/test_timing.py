"""The daemon's always-on timings, the slow-op warning, and its non-blocking log."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import logsetup, timing
from lmw_kv.client import Client
from lmw_kv.timing import Recorder, TimedCondition
from tests.unit.lmw_kv import test_daemon
from tests.unit.lmw_kv.test_daemon import GROUPS, NS, Running, _k

running = test_daemon.running


def _rec(slow_s: float = 10.0, **gauges: Any) -> Recorder:
    return Recorder(lambda full: {"slots_free": 7, "write_queue": 3, **gauges}, slow_s=slow_s)


# ---- the recorder ----------------------------------------------------------------------


def test_a_span_is_counted_and_its_percentiles_come_back() -> None:
    r = _rec()
    for i in range(100):
        with r.span("lookup_many", queue=i / 1000):
            pass
    row = r.snapshot()["ops"]["lookup_many"]
    assert row["count"] == 100 and row["window"] == 100
    assert row["queue"]["p50"] == pytest.approx(0.05, abs=0.002)
    assert row["queue"]["p90"] == pytest.approx(0.09, abs=0.002)
    assert (
        row["queue"]["max"] == pytest.approx(0.099)
        and row["queue"]["max_ever"] == row["queue"]["max"]
    )
    assert row["slots_free_at_call_min"] == 7
    assert set(row) >= {"queue", "lock_wait", "lock_held", "run", "count"}


def test_the_window_slides_but_the_all_time_max_stays() -> None:
    r = _rec()
    with r.span("op", queue=5.0):
        pass
    for _ in range(timing.WINDOW):
        with r.span("op"):
            pass
    row = r.snapshot()["ops"]["op"]
    assert row["count"] == timing.WINDOW + 1 and row["window"] == timing.WINDOW
    assert row["queue"]["max"] == 0.0 and row["queue"]["max_ever"] == 5.0


def test_gauges_that_raise_never_break_an_op() -> None:
    def boom(full: bool) -> dict[str, Any]:
        raise RuntimeError("gauge")

    r = Recorder(boom)
    with r.span("op"):
        pass
    assert r.snapshot()["ops"]["op"]["count"] == 1 and r.snapshot()["gauges"] == {}


def test_wrap_runs_the_function_in_a_span() -> None:
    r = _rec()
    f = r.wrap("promote", lambda a, b=2: a + b)
    assert f(1, b=5) == 6 and r.snapshot()["ops"]["promote"]["count"] == 1


# ---- the lock ---------------------------------------------------------------------------


def test_lock_wait_is_charged_to_the_waiter_with_the_holders_name() -> None:
    r = _rec()
    cond = TimedCondition(r)
    inside, release = threading.Event(), threading.Event()

    def holder() -> None:
        with r.span("begin_saves"), cond:
            inside.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    assert inside.wait(5)
    out: dict[str, Any] = {}

    def waiter() -> None:
        with r.span("begin_load") as sp:
            with cond:
                pass
            out["sp"] = sp

    w = threading.Thread(target=waiter)
    w.start()
    time.sleep(0.15)
    release.set()
    t.join(5)
    w.join(5)
    sp = out["sp"]
    assert sp.lock_wait >= 0.1 and sp.holder == "begin_saves"
    snap = r.snapshot()["ops"]
    assert snap["begin_saves"]["lock_held"]["max"] >= 0.1
    assert snap["begin_load"]["lock_wait"]["max"] >= 0.1


def test_a_condition_wait_is_not_held_time_and_reentry_is_not_double_counted() -> None:
    r = _rec()
    cond = TimedCondition(r)
    with r.span("op"):
        with cond:
            with cond:  # re-entrant, as the store does
                cond.wait(0.2)  # the lock is free for all of this
    row = r.snapshot()["ops"]["op"]
    assert row["lock_held"]["max"] < 0.1 and row["run"]["max"] >= 0.2
    # still a working Condition: notify wakes a waiter
    box: list[int] = []

    def waiter() -> None:
        with cond:
            cond.wait(5)
            box.append(1)

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    with cond:
        cond.notify_all()
    t.join(5)
    assert box == [1]


def test_lock_time_outside_any_span_is_still_seen() -> None:
    r = _rec()
    cond = TimedCondition(r)
    with cond:
        time.sleep(0.02)
    assert r.snapshot()["ops"]["(other)"]["lock_held"]["max"] >= 0.02


# ---- the slow-op warning ----------------------------------------------------------------


def test_a_slow_op_logs_one_warning_with_the_breakdown(caplog: pytest.LogCaptureFixture) -> None:
    r = _rec(slow_s=0.05, slots_evictable=2)
    cond = TimedCondition(r)
    caplog.set_level(logging.WARNING, logger="lmw_kv.timing")
    gate, free = threading.Event(), threading.Event()

    def holder() -> None:
        with r.span("commit_saves"), cond:
            gate.set()
            free.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    gate.wait(5)
    threading.Timer(0.12, free.set).start()
    with r.span("begin_saves", queue=0.07):
        with cond:
            time.sleep(0.06)
    t.join(5)
    msgs = [x.getMessage() for x in caplog.records if x.name == "lmw_kv.timing"]
    mine = [m for m in msgs if m.startswith("slow begin_saves")]
    assert len(mine) == 1
    m = mine[0]
    assert "queued 0.07s for a thread" in m and "held by commit_saves" in m
    assert "slots free at call 7" in m and "'write_queue': 3" in m and "'slots_evictable': 2" in m
    rows = r.snapshot()["slow"]
    row = next(x for x in rows if x["op"] == "begin_saves")
    assert row["lock_holder"] == "commit_saves" and row["lock_wait_s"] >= 0.05
    assert row["run_s"] >= 0.1 and row["gauges"]["slots_evictable"] == 2
    assert r.snapshot()["slow_total"] >= 1


def test_fast_ops_do_not_warn_and_a_burst_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    r = _rec(slow_s=0.02)
    caplog.set_level(logging.WARNING, logger="lmw_kv.timing")
    for _ in range(5):
        with r.span("fast"):
            pass
    assert not caplog.records
    for _ in range(5):  # a stall hits every caller at once
        with r.span("slow", queue=0.05):
            pass
    assert len([x for x in caplog.records if "slow slow" in x.getMessage()]) == 1
    assert r.snapshot()["slow_total"] == 5  # all kept for the stats reply


# ---- through the real daemon ------------------------------------------------------------


def test_the_stats_reply_has_timings_for_the_ops_a_client_made(running: Running) -> None:
    c = Client(running.sock, timeout_s=30.0, slow_timeout_s=30.0)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = [_k(f"t{i}") for i in range(3)]
    blocks = [
        {"ns": ns, "key": k, "parent": keys[i - 1] if i else b"\0" * 32, "scope": b"", "depth": i}
        for i, k in enumerate(keys)
    ]
    assert c.begin_saves(blocks) is not None and c.commit_saves([(ns, k) for k in keys])
    c.lookup_many([(ns, keys)])
    h = c.begin_load(ns, keys)
    assert h is not None and c.end_load(h[0], used=True)
    running.store.flush()
    st = c.stats()
    assert st is not None
    t = st["timings"]
    for op in (
        "begin_saves",
        "commit_saves",
        "lookup_many",
        "begin_load",
        "end_load",
        "nvme_write",
    ):
        assert t["ops"][op]["count"] >= 1, op
    assert t["ops"]["begin_load"]["run"]["max"] >= 0 and "queue" in t["ops"]["begin_load"]
    g = t["gauges"]
    assert g["slots_total"] > 0 and g["slots_evictable"] is not None and "write_queue" in g
    assert t["ops"]["lookup_many"]["slots_free_at_call_min"] is not None


# ---- the log ----------------------------------------------------------------------------


def test_a_full_queue_drops_records_instead_of_blocking() -> None:
    q: queue.Queue[logging.LogRecord] = queue.Queue(2)
    h = logsetup.DropQueueHandler(q)
    lg = logging.Logger("t")
    lg.addHandler(h)
    t0 = time.perf_counter()
    for i in range(1000):
        lg.warning("line %d", i)
    assert time.perf_counter() - t0 < 2.0 and q.qsize() == 2 and h.dropped == 998


def test_a_stuck_output_never_stalls_the_logging_caller(tmp_path: Path) -> None:
    """The pipe to the api full (nobody reading): the listener thread blocks, the daemon's
    log calls do not, and the file still gets what the listener reached before."""
    stuck = threading.Event()

    class Stuck(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            stuck.wait(30)

    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    listener = logsetup.setup(tmp_path, stream=Stuck())
    try:
        t0 = time.perf_counter()
        for i in range(logsetup.QUEUE_MAX * 2):
            logging.getLogger("lmw_kv.daemon").warning("line %d", i)
        assert time.perf_counter() - t0 < 5.0
    finally:
        stuck.set()
        logsetup.stop(listener)
        root.handlers[:] = saved
        root.setLevel(level)


def test_the_log_goes_to_a_rotating_file_in_the_nvme_dir(tmp_path: Path) -> None:
    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    listener = logsetup.setup(tmp_path, stream=logging.NullHandler())
    try:
        logging.getLogger("lmw_kv.daemon").warning("hello from the daemon")
    finally:
        listener.stop()
        root.handlers[:] = saved
        root.setLevel(level)
    text = (tmp_path / logsetup.FILE_NAME).read_text()
    assert "WARNING lmw_kv.daemon hello from the daemon" in text
    fh = next(h for h in listener.handlers if isinstance(h, logging.handlers.RotatingFileHandler))
    assert (fh.maxBytes, fh.backupCount) == (20 * 1024 * 1024, 3)


def test_an_unwritable_dir_only_loses_the_file(tmp_path: Path) -> None:
    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    listener = logsetup.setup(tmp_path / "missing", stream=logging.NullHandler())
    listener.stop()
    root.handlers[:] = saved
    root.setLevel(level)
    assert len(listener.handlers) == 1  # the stream only


import logging.handlers  # noqa: E402  (used by the rotating-file test)
