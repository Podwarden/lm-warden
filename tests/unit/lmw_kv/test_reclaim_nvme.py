"""``reclaim_nvme`` (protocol 1, minor 3): free NVMe from outside the daemon's own writes.

``SEGMENT_BYTES`` is shrunk so one segment file holds exactly four blocks of ``GROUPS``.
The op runs on the writer thread (the only one that creates and deletes segments), takes
whole segments, dead namespaces first, then the oldest, and never one a load is reading.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from lmw_kv import store as store_mod
from lmw_kv.client import Client
from lmw_kv.fair import Policy
from lmw_kv.format import HEADER_LEN
from lmw_kv.store import Store
from tests.unit.lmw_kv import test_daemon
from tests.unit.lmw_kv.test_daemon import Running
from tests.unit.lmw_kv.test_protocol_minor1 import SLOW, _client, _Raw
from tests.unit.lmw_kv.test_store import (
    BLOCK_ON_DISK,
    GROUPS,
    ROOT,
    SCOPE,
    Conn,
    _disk,
    _k,
    _ns,
    opened,  # noqa: F401  (fixture)
)
from tests.unit.lmw_kv.test_store_fair_nvme import (
    M1,
    F,
    X,
    _cfg,
    _reg,
    _store,
    _w,
)

running = test_daemon.running  # the daemon fixture, shared

SEG = HEADER_LEN + 4 * BLOCK_ON_DISK


@pytest.fixture(autouse=True)
def _small_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", SEG)


def _fill(s: Store, ns_id: bytes, name: str, n: int = 4) -> list[bytes]:
    keys = [_k(f"{name}{i}") for i in range(n)]
    for key in keys:
        _w(s, ns_id, key, X)
    return keys


def _present(s: Store, ns_id: bytes, keys: list[bytes]) -> int:
    with s._cond:
        return sum((ns_id, k) in s._nv for k in keys)


def _age(tmp: Path, ns_id: bytes, seconds_ago: float) -> None:
    t = time.time() - seconds_ago
    for seg in (tmp / "nvme" / ns_id.hex()).glob("*.seg"):
        os.utime(seg, (t, t))


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_frees_at_least_what_was_asked_oldest_first(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    mode: str,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=8), Policy(mode=mode))  # type: ignore[arg-type]
    ns = _reg(s)
    a, b, c = _fill(s, ns, "a"), _fill(s, ns, "b"), _fill(s, ns, "c")
    used = s.stats()["nvme_used"]
    freed, after = s.reclaim_nvme(SEG)  # one segment's worth
    assert freed >= SEG and after == used - freed == _disk(_cfg(tmp_path, segs=8))
    assert _present(s, ns, a) == 0  # the oldest went
    assert _present(s, ns, b) == 4 and _present(s, ns, c) == 4
    assert s.stats()["nvme_used"] == after


def test_asking_for_more_than_there_is_frees_everything_that_can_go(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    ns = _reg(s)
    _fill(s, ns, "a")
    _fill(s, ns, "b")
    freed, after = s.reclaim_nvme(10**12)
    assert after == 0 and freed > 0 and _disk(cfg) == 0


def _owner_ns(s: Store, rev: str, owner: str) -> bytes:
    return s.register_namespace(_ns(rev, groups=tuple(GROUPS)), GROUPS, owner=owner, model=M1)


def test_a_dead_namespace_goes_before_an_older_live_one(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    """Owner a's model is still loaded (its segment is the OLDEST); b's was unloaded."""
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    na, nb = _owner_ns(s, "a", "a"), _owner_ns(s, "b", "b")
    a_keys = _fill(s, na, "a")
    b_keys = _fill(s, nb, "b")
    _age(tmp_path, na, 600)
    _age(tmp_path, nb, 60)
    with s._cond:  # the store ages a segment by what it recorded at write time
        for (ns_id, _seg), rec in s._segs.items():
            rec[0] = time.time() - (600 if ns_id == na else 60)
    assert s.release_owner("b") == 1  # b's model went away
    freed, _ = s.reclaim_nvme(SEG)
    assert freed >= SEG
    assert _present(s, nb, b_keys) == 0  # the dead one went first although newer
    assert _present(s, na, a_keys) == 4


def test_dead_only_takes_nothing_when_every_namespace_is_live(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    ns = _reg(s)
    keys = _fill(s, ns, "a")
    freed, used = s.reclaim_nvme(SEG, dead_only=True)
    assert freed == 0 and used == s.stats()["nvme_used"] and _present(s, ns, keys) == 4
    assert _disk(cfg) == used


def test_dead_only_takes_a_released_namespace(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    ns = _reg(s)
    keys = _fill(s, ns, "a")
    s.release_owner("a")
    freed, used = s.reclaim_nvme(SEG, dead_only=True)
    assert freed >= SEG and _present(s, ns, keys) == 0 and _disk(cfg) == used


def test_a_segment_a_load_is_reading_is_never_deleted(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    ns = _reg(s)
    keys = _fill(s, ns, "a")
    before = _disk(cfg)
    monkeypatch.setattr(Store, "_plan_reclaim", lambda self, ns_id, seg: None)  # all busy
    freed, used = s.reclaim_nvme(SEG)
    assert freed == 0 and _disk(cfg) == before == used and _present(s, ns, keys) == 4


def test_the_work_runs_on_the_writer_thread(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=8))
    ns = _reg(s)
    _fill(s, ns, "a")
    seen: list[str] = []
    real = Store._delete_segment

    def spy(self: Store, ns_id: bytes, seg: int) -> None:
        seen.append(threading.current_thread().name)
        real(self, ns_id, seg)

    monkeypatch.setattr(Store, "_delete_segment", spy)
    s.reclaim_nvme(SEG)
    assert seen and set(seen) == {"lmw-kv-writer"}


def test_nvme_off_or_nothing_asked_is_a_no_op(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=8))
    ns = _reg(s)
    _fill(s, ns, "a")
    assert s.reclaim_nvme(0)[0] == 0 and s.reclaim_nvme(-5)[0] == 0
    s2 = Store(store_cfg_without_nvme(tmp_path))
    opened.append(s2)
    assert s2.reclaim_nvme(SEG) == (0, 0)


def store_cfg_without_nvme(tmp_path: Path):
    from tests.unit.lmw_kv.test_store import SLOT, StoreConfig

    return StoreConfig(
        ram_path=tmp_path / "ram2.pool", ram_bytes=4 * SLOT, nvme_dir=None, nvme_cap_bytes=0
    )


def test_a_reclaim_in_the_middle_of_writes_keeps_the_books_exact(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    """Writers and reclaimers at once: no exception, and the byte count stays the disk's."""
    cfg = _cfg(tmp_path, segs=64)
    s = _store(opened, cfg)
    ns = _reg(s)
    stop = threading.Event()
    errors: list[BaseException] = []

    def reclaimer() -> None:
        try:
            while not stop.is_set():
                s.reclaim_nvme(SEG // 2)
                time.sleep(0.001)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=reclaimer)
    t.start()
    try:
        for i in range(120):
            _w(s, ns, _k(f"w{i}"), F)
    finally:
        stop.set()
        t.join(10)
    s.flush()
    assert not errors
    assert s.stats()["nvme_enabled"] is True
    assert s.stats()["nvme_used"] == _disk(cfg)


# ---- the wire --------------------------------------------------------------------


def test_hello_reports_a_minor_of_4_or_more(running: Running) -> None:
    r = _client(running).hello()
    assert r is not None and r["protocol"] == 1 and r["minor"] >= 4


def test_the_op_frees_and_reports(running: Running) -> None:
    c = Client(running.sock, timeout_s=SLOW, slow_timeout_s=SLOW)
    assert c.reclaim_nvme(1 << 20) == 0  # nothing on NVMe yet: asked, none to give
    raw = _Raw(running.sock)
    try:
        r = raw.ask({"op": "reclaim_nvme", "id": 9, "bytes": 1 << 20})
        assert r["ok"] is True and r["freed"] == 0 and r["nvme_used"] == 0
    finally:
        raw.close()


def test_the_op_frees_real_segments_through_the_socket(running: Running) -> None:
    s = running.store
    ns = s.register_namespace(_ns("r1", groups=tuple(GROUPS)), GROUPS, owner="a", model=M1)
    for i in range(8):
        key = _k(f"s{i}")
        assert s.begin_save(ns, key, ROOT, SCOPE, tenant=X) is not None
        s.commit_save(ns, key)
        s.flush()
    used = s.stats()["nvme_used"]
    assert used >= 2 * SEG
    c = Client(running.sock, timeout_s=SLOW, slow_timeout_s=SLOW)
    freed = c.reclaim_nvme(SEG)
    assert freed is not None and freed >= SEG
    assert s.stats()["nvme_used"] == used - freed
    assert c.reclaim_nvme(1, dead_only=True) == 0  # the namespace still has its owner


@pytest.mark.parametrize("bad", [0, -1, True, "5", 1.5, 1 << 51, None])
def test_bytes_must_be_a_positive_int(running: Running, bad: object) -> None:
    raw = _Raw(running.sock)
    try:
        r = raw.ask({"op": "reclaim_nvme", "id": 1, "bytes": bad})
        assert r["ok"] is False and r["error"].startswith("bad_request")
    finally:
        raw.close()


@pytest.mark.parametrize("bad", [1, "yes", None])
def test_dead_only_must_be_a_boolean(running: Running, bad: object) -> None:
    raw = _Raw(running.sock)
    try:
        r = raw.ask({"op": "reclaim_nvme", "id": 1, "bytes": 10, "dead_only": bad})
        assert r["ok"] is False and r["error"].startswith("bad_request")
    finally:
        raw.close()


def _hold_writer(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """The first reclaim job the writer takes blocks until the returned event is set (and
    does nothing); every later one runs for real."""
    gate = threading.Event()
    real = Store._run_reclaim
    first = [True]

    def run(self: Store, job: store_mod._ReclaimJob) -> None:
        if first[0]:
            first[0] = False
            gate.wait(10)
            job.done.set()
            return
        real(self, job)

    monkeypatch.setattr(Store, "_run_reclaim", run)
    return gate


def _park_writer(s: Store) -> threading.Thread:
    t = threading.Thread(target=lambda: s.reclaim_nvme(1, timeout_s=30), daemon=True)
    t.start()
    time.sleep(0.2)  # the writer has taken it and is blocked
    return t


def test_a_caller_that_gave_up_gets_no_deletes_afterwards(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    ns = _reg(s)
    keys = _fill(s, ns, "a")
    gate = _hold_writer(monkeypatch)
    parked = _park_writer(s)
    t0 = time.monotonic()
    freed, _ = s.reclaim_nvme(10**12, timeout_s=0.3)  # waits behind the parked job
    assert freed == 0 and time.monotonic() - t0 < 2.0  # one deadline, not two
    gate.set()
    parked.join(5)
    s.flush()
    assert _present(s, ns, keys) == 4  # the writer skipped the job nobody waits for


def test_a_waiter_is_released_when_the_store_closes(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=8))
    ns = _reg(s)
    _fill(s, ns, "a")
    gate = _hold_writer(monkeypatch)
    parked = _park_writer(s)
    out: list[tuple[int, int]] = []
    waiter = threading.Thread(target=lambda: out.append(s.reclaim_nvme(10**12, timeout_s=30)))
    waiter.start()
    time.sleep(0.2)
    closer = threading.Thread(target=s.close)  # joins the (blocked) writer
    closer.start()
    waiter.join(3)
    assert not waiter.is_alive() and out and out[0][0] == 0  # not the full 30 s
    gate.set()
    parked.join(5)
    closer.join(5)


@pytest.mark.parametrize("bad", [0, -1, True, "5", None, float("inf")])
def test_deadline_s_must_be_a_positive_number(running: Running, bad: object) -> None:
    raw = _Raw(running.sock)
    try:
        r = raw.ask({"op": "reclaim_nvme", "id": 1, "bytes": 10, "deadline_s": bad})
        assert r["ok"] is False and r["error"].startswith("bad_request")
    finally:
        raw.close()


def test_the_daemon_honours_the_callers_deadline(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that will stop waiting in 0.3 s gets its answer then, and the job it queued
    behind a slow writer deletes nothing afterwards."""
    s = running.store
    ns = s.register_namespace(_ns("r2", groups=tuple(GROUPS)), GROUPS, owner="a", model=M1)
    for i in range(8):
        key = _k(f"d{i}")
        assert s.begin_save(ns, key, ROOT, SCOPE, tenant=X) is not None
        s.commit_save(ns, key)
        s.flush()
    used = s.stats()["nvme_used"]
    gate = _hold_writer(monkeypatch)
    parked = _park_writer(s)
    c = Client(running.sock, timeout_s=SLOW, slow_timeout_s=SLOW)
    t0 = time.monotonic()
    assert c.reclaim_nvme(1 << 40, deadline_s=0.3) == 0
    assert time.monotonic() - t0 < 3.0
    gate.set()
    parked.join(5)
    s.flush()
    assert s.stats()["nvme_used"] == used  # nothing deleted for the caller that left


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True])
def test_the_client_ignores_a_deadline_that_is_not_a_positive_finite_number(
    running: Running, monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    c = Client(running.sock, timeout_s=SLOW, slow_timeout_s=SLOW)
    sent: list[tuple[dict, float | None]] = []
    monkeypatch.setattr(c, "_call", lambda req, t=None: sent.append((req, t)) or {"freed": 0})
    c.reclaim_nvme(10, deadline_s=bad)
    assert "deadline_s" not in sent[0][0] and sent[0][1] == max(SLOW, 90.0)


def test_the_client_socket_outlasts_the_daemons_deadline_by_the_margin(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lmw_kv import client as cl

    c = Client(running.sock, timeout_s=SLOW, slow_timeout_s=SLOW)
    sent: list[tuple[dict, float | None]] = []
    monkeypatch.setattr(c, "_call", lambda req, t=None: sent.append((req, t)) or {"freed": 0})
    c.reclaim_nvme(10, deadline_s=3.0)
    assert sent[0][0]["deadline_s"] == 3.0 and sent[0][1] == 3.0 + cl.RECLAIM_MARGIN_S


def test_a_reclaim_goes_ahead_of_a_deep_write_backlog(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under heavy writes the deadline must cover the reclaim, not the writes queued first."""
    cfg = _cfg(tmp_path, segs=8)
    s = _store(opened, cfg)
    ns = _reg(s)
    _fill(s, ns, "a")
    monkeypatch.setattr(Store, "_write_through", lambda self, ik: time.sleep(0.05))
    for _ in range(40):  # two seconds of writes ahead of it
        s._queue.put(object())  # type: ignore[arg-type]
    t0 = time.monotonic()
    freed, _ = s.reclaim_nvme(SEG, timeout_s=1.0)
    assert freed >= SEG and time.monotonic() - t0 < 1.0


def test_waiting_lookups_get_the_lock_between_segments(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=8))
    ns = _reg(s)
    _fill(s, ns, "a", 8)
    naps: list[float] = []
    real = time.sleep
    monkeypatch.setattr(store_mod.time, "sleep", lambda t: (naps.append(t), real(t))[1])
    freed, _ = s.reclaim_nvme(10**12)
    assert freed >= 2 * SEG and len(naps) >= 2  # a pause after each segment it took
