"""The worker reattaches to a restarted daemon without an engine restart.

``lmw_kv.connector`` needs vLLM and torch, so these tests drive the same torch-free parts
it is built from (``connector_logic.attach_store``, ``UseGate``, ``Reattacher``) with a
small worker that maps the daemon's RAM file like ``LmwKVConnector._map_ram`` does,
against a real daemon that is stopped and started again.
"""

from __future__ import annotations

import asyncio
import mmap
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import connector_logic as cl
from lmw_kv.client import Client
from lmw_kv.daemon import Daemon
from lmw_kv.store import Store, StoreConfig
from tests.unit.lmw_kv.test_daemon import NS, PAGE

GROUP = "full@tp0"
SIZE = 1000


class Restartable:
    """A real daemon on a fixed socket and pool path that can go away and come back."""

    def __init__(self, tmp: Path, **cfg_over: Any) -> None:
        self.sockdir = tempfile.mkdtemp(dir="/tmp")
        self.sock = os.path.join(self.sockdir, "kv.sock")
        self.cfg = StoreConfig(
            ram_path=tmp / "ram.pool",
            ram_bytes=8 * 2 * PAGE,
            nvme_dir=tmp / "nvme",
            nvme_cap_bytes=1 << 30,
            **cfg_over,
        )
        self.loop = asyncio.new_event_loop()
        self._thread: threading.Thread | None = None
        self.store: Store | None = None
        self.daemon: Daemon | None = None
        self.generation = 0

    def start(self) -> None:
        self.store = Store(self.cfg)
        self.daemon = Daemon(self.store, self.sock)
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.daemon.start())  # type: ignore[union-attr]
            ready.set()
            self.loop.run_forever()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        assert ready.wait(5)
        self.generation += 1

    def stop(self) -> None:
        if self.daemon is None:
            return
        asyncio.run_coroutine_threadsafe(self.daemon.stop(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        assert self._thread is not None
        self._thread.join(5)
        self.loop.close()
        assert self.store is not None
        self.store.close()  # unlinks the pool, like a daemon that exits cleanly
        self.daemon = self.store = None

    def close(self) -> None:
        self.stop()
        shutil.rmtree(self.sockdir, ignore_errors=True)


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[Restartable]:
    d = Restartable(tmp_path)
    d.start()
    try:
        yield d
    finally:
        d.close()


class FakeShm:
    """A /dev/shm with room for one and a half pools. A deleted pool still takes its room
    while a worker maps it, as on the host; the daemon's own pool counts by its file."""

    def __init__(self, pool_bytes: int, path: Path) -> None:
        self.cap = pool_bytes * 3 // 2
        self.path = path
        self.mapped: dict[tuple[int, int], int] = {}
        self.lock = threading.Lock()

    def map(self, ident: tuple[int, int], size: int) -> None:
        with self.lock:
            self.mapped[ident] = size

    def unmap(self, ident: tuple[int, int] | None) -> None:
        with self.lock:
            self.mapped.pop(ident, None)  # type: ignore[arg-type]

    def free(self, _directory: object = None) -> int:
        with self.lock:
            held = dict(self.mapped)
        try:
            st = os.stat(self.path)
            held.setdefault((st.st_dev, st.st_ino), st.st_size)  # the live file, once
        except OSError:
            pass
        return self.cap - sum(held.values())


class Worker:
    """What ``LmwKVConnector`` does on the worker side, without torch."""

    def __init__(
        self,
        sock: str,
        first_s: float = 0.05,
        max_s: float = 0.2,
        shm: FakeShm | None = None,
        watch_s: float = 0.0,
    ) -> None:
        self.shm = shm
        self.client = Client(sock, timeout_s=0.5, slow_timeout_s=5.0)
        self.gate = cl.UseGate()
        self.ready = False
        self.mm: mmap.mmap | None = None
        self.fd = -1  # a handle kept on the mapped file, as the connector does
        self.ram_id: tuple[int, int] | None = None
        self.path = ""
        self.hello: dict = {}
        self.attached = 0
        self.ns_ids: dict[int, bytes] = {}
        self.reattacher = cl.Reattacher(self._reattach, first_s=first_s, max_s=max_s)
        self.watch = cl.Ticker(self._watch_once, watch_s) if watch_s > 0 else None
        if self.watch is not None:
            self.watch.start()

    def _watch_once(self) -> None:
        if self.ready and not self.same_file():
            self.lost()

    def _release(self) -> None:
        if self.mm is not None:
            if self.shm is not None:
                self.shm.unmap(self.ram_id)
            self.mm.close()
            self.mm = None
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def _map_ram(self) -> None:
        h = self.client.hello()
        if not h or h.get("protocol") != 1:
            raise cl.SetupError("daemon unreachable")
        self.hello = h
        fd = os.open(h["ram_path"], os.O_RDWR)
        try:
            st = os.fstat(fd)
            self.mm = mmap.mmap(fd, st.st_size)
            self.fd = os.dup(fd)
        finally:
            os.close(fd)
        self.path, self.ram_id = h["ram_path"], (st.st_dev, st.st_ino)
        if self.shm is not None:
            self.shm.map(self.ram_id, st.st_size)

    def same_file(self) -> bool:
        try:
            st = os.stat(self.path)
            if self.fd >= 0 and os.fstat(self.fd).st_nlink == 0:
                return False  # unlinked: not ours even if a new file got the same inode number
        except OSError:
            return False
        return (st.st_dev, st.st_ino) == self.ram_id

    def attach_error(self) -> str | None:
        """What a worker that tried now would be told (None: it would attach)."""
        h = self.client.hello()
        if not h or not isinstance(h.get("ram_bytes"), int) or h["ram_bytes"] <= 0:
            return "the daemon has no RAM pool yet"
        return None

    def _attach(self) -> None:
        err = self.attach_error()  # as the connector: nothing is registered before a pool exists
        if err is not None:
            raise cl.SetupError(err)
        self.ns_ids = cl.attach_store(
            self.client,
            [(0, NS, {GROUP: SIZE})],
            self._map_ram,
            self.same_file,
            owner="m",
            model=b"\x01" * 16,
            rank=0,
            groups=[
                cl.GroupDesc(
                    gid=0, kind="FullAttentionSpec", n_layers=1, page_bytes=SIZE, is_state=False
                )
            ],
        )
        self.attached += 1

    def _reattach(self) -> bool:
        if self.ready and self.same_file():
            return True
        self.ready = False
        if not cl.reattach_step(self.gate, self._release, self._attach, drain_s=2.0):
            return False
        self.ready = True
        return True

    def start(self) -> None:
        self._attach()
        self.ready = True

    def lost(self) -> None:
        self.ready = False
        self.reattacher.lost()

    def use(self) -> str:
        """One load or save as the connector does it: a miss when not attached."""
        with self.gate.use() as ok:
            if not ok or not self.ready:
                return "skipped"
            if not self.same_file():
                self.lost()
                return "lost"
            assert self.mm is not None
            self.mm[0:1] = b"x"
            return "ok"


def _until(cond: Callable[[], bool], limit_s: float = 10.0) -> None:
    end = time.monotonic() + limit_s
    while not cond():
        assert time.monotonic() < end, "condition not met in time"
        time.sleep(0.01)


def test_worker_reattaches_to_a_restarted_daemon(daemon: Restartable) -> None:
    w = Worker(daemon.sock)
    w.start()
    assert w.use() == "ok"
    daemon.stop()
    # while the daemon is away: a skip or a miss, never an exception, never a hang
    t0 = time.monotonic()
    assert w.use() in ("lost", "skipped")
    assert w.use() == "skipped"
    assert time.monotonic() - t0 < 2.0
    time.sleep(0.3)  # the worker keeps trying, with back-off, and fails quietly
    assert not w.ready
    daemon.start()
    _until(lambda: w.ready)
    # (a new file may reuse the old one's inode number on ext4: only the remap is checked)
    assert w.attached == 2
    assert w.use() == "ok"
    w.reattacher.close()


def test_worker_survives_several_restarts(daemon: Restartable) -> None:
    w = Worker(daemon.sock)
    w.start()
    for n in range(2, 5):
        daemon.stop()
        assert w.use() in ("lost", "skipped")
        daemon.start()
        _until(lambda: w.ready)
        assert w.attached == n
        assert w.use() == "ok"
    w.reattacher.close()


def test_registrations_are_back_after_a_reattach(daemon: Restartable) -> None:
    w = Worker(daemon.sock)
    w.start()
    daemon.stop()
    w.use()
    daemon.start()
    _until(lambda: w.ready)
    assert daemon.store is not None
    assert w.ns_ids[0] in daemon.store._ns  # type: ignore[attr-defined]
    w.reattacher.close()


def test_reattach_waits_for_a_copy_in_flight(daemon: Restartable) -> None:
    w = Worker(daemon.sock)
    w.start()
    release = threading.Event()
    inside = threading.Event()

    def long_copy() -> None:
        with w.gate.use() as ok:
            assert ok
            inside.set()
            release.wait(5)
            assert w.mm is not None
            w.mm[0:1] = b"y"  # the old mapping must still be there

    t = threading.Thread(target=long_copy)
    t.start()
    assert inside.wait(5)
    daemon.stop()
    daemon.start()
    w.lost()
    time.sleep(0.5)  # negative check: the reattach is held back by the running copy
    assert w.attached == 1
    release.set()
    t.join(5)
    _until(lambda: w.ready)
    assert w.attached == 2
    w.reattacher.close()


def test_reattacher_backs_off_and_stops_when_it_succeeds() -> None:
    calls: list[float] = []

    def attempt() -> bool:
        calls.append(time.monotonic())
        return len(calls) >= 4

    r = cl.Reattacher(attempt, first_s=0.05, max_s=0.2)
    r.lost()
    r.lost()  # a second loss while running starts no second thread
    _until(lambda: len(calls) == 4)
    _until(lambda: not r.running())
    gaps = [b - a for a, b in zip(calls, calls[1:], strict=False)]
    assert gaps[0] < gaps[-1] + 0.05 and gaps[-1] >= 0.15
    time.sleep(0.3)
    assert len(calls) == 4  # negative check: nothing more after success
    r.close()


def test_a_failing_attempt_never_kills_the_thread() -> None:
    n = {"v": 0}

    def attempt() -> bool:
        n["v"] += 1
        if n["v"] < 3:
            raise RuntimeError("boom")
        return True

    r = cl.Reattacher(attempt, first_s=0.02, max_s=0.05)
    r.lost()
    _until(lambda: n["v"] == 3)
    r.close()


def test_a_loss_during_a_successful_attempt_is_not_missed() -> None:
    n = {"v": 0}
    r_holder: list[cl.Reattacher] = []

    def attempt() -> bool:
        n["v"] += 1
        if n["v"] == 1:
            r_holder[0].lost()  # lost again while attaching
        return True

    r = cl.Reattacher(attempt, first_s=0.02, max_s=0.05)
    r_holder.append(r)
    r.lost()
    _until(lambda: n["v"] == 2)
    r.close()


def test_gate_refuses_new_users_while_draining_and_times_out() -> None:
    g = cl.UseGate()
    with g.use() as ok:
        assert ok
        assert g.drain(0.05) is False  # a user is inside: timed out, gate reopened
        with g.use() as ok2:
            assert ok2
    assert g.drain(0.5) is True
    with g.use() as ok3:
        assert not ok3
    g.reopen()
    with g.use() as ok4:
        assert ok4


# ---- the restart that used to deadlock on /dev/shm -----------------------------------------


def _small_shm(monkeypatch: pytest.MonkeyPatch, d: Restartable) -> FakeShm:
    shm = FakeShm(d.cfg.ram_bytes, d.cfg.ram_path)
    monkeypatch.setattr("lmw_kv.ram.free_bytes", shm.free)
    monkeypatch.setattr("lmw_kv.store.fit_shm", lambda path, wanted: wanted)
    monkeypatch.setattr("lmw_kv.store.fit_memory", lambda wanted, **kw: wanted)
    return shm


KEY1 = b"\x07" * 32
ROOT = b"\x00" * 32


def test_a_restart_while_a_worker_holds_the_old_pool_recovers_without_a_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The d5 failure: /dev/shm has room for one pool. The daemon restarts, the engine is idle
    and still maps the old (deleted) pool, so the new pool does not fit. The worker notices
    on its own and lets go; the daemon, which keeps trying, gets its pool; the worker attaches
    and saves work again."""
    import logging

    d = Restartable(tmp_path, ram_retry_first_s=0.05)
    shm = _small_shm(monkeypatch, d)
    d.start()
    w = Worker(d.sock, shm=shm)  # no watch yet: an idle engine that has not noticed
    w.start()
    old = w.ram_id
    assert old in shm.mapped
    d.stop()  # the daemon's SIGTERM: its pool is unlinked, the worker still maps it
    with caplog.at_level(logging.INFO, logger="lmw_kv.store"):
        d.start()
        assert d.store is not None
        assert d.store.ram_bytes() == 0  # no room: the old pool still holds it
        assert "does not fit" in (d.store.pool_error() or "")
        assert old in shm.mapped
        # until it has a pool the daemon registers nobody, so the api sees nobody attached
        assert w.attached == 1 and not d.store._ns  # type: ignore[attr-defined]
        assert w.attach_error() is not None  # a worker trying now is told: no pool yet
        w.watch = cl.Ticker(w._watch_once, 0.05)  # the idle worker's background check
        w.watch.start()
        _until(lambda: old not in shm.mapped)  # it let go of the old mapping first
        _until(lambda: d.store.ram_bytes() > 0)  # which let the daemon create its pool
        assert d.store.pool_error() is None
        _until(lambda: w.ready and w.attached == 2)
    assert sum("now available" in r.getMessage() for r in caplog.records) == 1  # logged once
    assert w.use() == "ok"
    ns_id = w.ns_ids[0]
    assert w.client.begin_save(ns_id, KEY1, ROOT, b"") is not None  # saves work again
    w.client.commit_save(ns_id, KEY1)
    assert w.client.lookup(ns_id, [KEY1]) == 1
    w.watch.close()
    w.reattacher.close()


def test_saves_and_lookups_are_refused_cleanly_while_the_daemon_has_no_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No pool, no saves (a block reaches NVMe from its RAM slot) and no loads: a refusal, not
    an error; the reason is in hello."""
    d = Restartable(tmp_path, ram_retry_first_s=0.05)
    shm = _small_shm(monkeypatch, d)
    d.start()
    w = Worker(d.sock, shm=shm)
    w.start()
    ns_id = w.ns_ids[0]
    d.stop()
    d.start()
    c = Client(d.sock, timeout_s=0.5, slow_timeout_s=5.0)
    h = c.hello()
    assert h is not None and h["ram_bytes"] == 0 and "does not fit" in h["pool_error"]
    assert c.lookup(ns_id, [KEY1]) == 0
    assert c.begin_save(ns_id, KEY1, ROOT, b"") is None
    w.reattacher.close()


def test_the_daemon_stops_trying_after_its_bounded_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    d = Restartable(tmp_path, ram_retry_first_s=0.02, ram_retry_max_s=0.3)
    shm = _small_shm(monkeypatch, d)
    d.start()
    w = Worker(d.sock, shm=shm)  # never lets go
    w.start()
    d.stop()
    with caplog.at_level(logging.WARNING, logger="lmw_kv.store"):
        d.start()
        assert d.store is not None
        t = d.store._ram_retry  # type: ignore[attr-defined]
        assert t is not None
        t.join(5)
    assert not t.is_alive()
    assert d.store.ram_bytes() == 0 and "does not fit" in (d.store.pool_error() or "")
    assert any("giving up" in r.getMessage() for r in caplog.records)
    w.reattacher.close()


def test_the_ticker_runs_until_closed_and_survives_a_raising_body() -> None:
    n = {"v": 0}

    def body() -> None:
        n["v"] += 1
        if n["v"] == 2:
            raise RuntimeError("boom")

    t = cl.Ticker(body, 0.01)
    t.start()
    _until(lambda: n["v"] >= 4)
    t.close()
    seen = n["v"]
    time.sleep(0.1)
    assert n["v"] == seen  # closed: no more calls


def test_reattach_step_releases_before_it_attaches_and_again_when_attach_fails() -> None:
    order: list[str] = []
    gate = cl.UseGate()

    def attach_fail() -> None:
        order.append("attach")
        raise RuntimeError("no pool yet")

    assert not cl.reattach_step(gate, lambda: order.append("release"), attach_fail)
    assert order == ["release", "attach", "release"]
    with gate.use() as ok:  # the gate is open again
        assert ok
    order.clear()
    assert cl.reattach_step(gate, lambda: order.append("release"), lambda: order.append("attach"))
    assert order == ["release", "attach"]


def test_reattach_step_waits_for_a_running_copy_and_gives_up_without_touching_anything() -> None:
    gate = cl.UseGate()
    calls: list[str] = []
    with gate.use():
        assert not cl.reattach_step(
            gate, lambda: calls.append("release"), lambda: calls.append("attach"), drain_s=0.05
        )
    assert calls == []  # a copy was running: the mapping is not touched


# ---- the pool made in a retry is full size (d5: 8.69 of 24 GiB, for good) --------------------


class _Mem:
    """What ``fit_memory`` answers: bytes of free memory, changed by the test."""

    def __init__(self, n: int) -> None:
        self.n = n

    def __call__(self, wanted: int, **kw: Any) -> int:
        return min(wanted, self.n)


def _old_holder_then_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **cfg: Any
) -> tuple[Restartable, FakeShm, _Mem, int]:
    monkeypatch.setattr("lmw_kv.ram.MIN_POOL_BYTES", PAGE)  # tiny pools in the test
    d = Restartable(tmp_path, ram_retry_first_s=0.03, **cfg)
    shm = _small_shm(monkeypatch, d)
    full = d.cfg.ram_bytes
    mem = _Mem(full // 2)  # the old pool's memory is only partly back
    monkeypatch.setattr("lmw_kv.store.fit_memory", mem)
    shm.map((0, 1), full)  # an engine that still maps the old, deleted pool
    d.start()
    assert d.store is not None and d.store.ram_bytes() == 0
    return d, shm, mem, full


def test_the_retry_waits_for_memory_instead_of_making_a_small_pool_that_never_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    d, shm, mem, full = _old_holder_then_retry(tmp_path, monkeypatch, ram_grow_wait_s=30.0)
    assert d.store is not None
    with caplog.at_level(logging.INFO, logger="lmw_kv.store"):
        shm.unmap((0, 1))  # the engines let go: room in /dev/shm, but memory for half only
        _until(lambda: "waits for memory" in (d.store.pool_error() or ""))
        time.sleep(0.3)  # negative check: several retries pass and none makes a pool
        assert d.store.ram_bytes() == 0 and not d.cfg.ram_path.exists()
        mem.n = full  # the memory comes back
        _until(lambda: d.store.ram_bytes() == full)  # the whole pool, not half
    assert d.store.pool_error() is None
    assert os.path.getsize(d.cfg.ram_path) == full
    assert not any("shrunk" in r.getMessage() for r in caplog.records)
    assert sum("now available" in r.getMessage() for r in caplog.records) == 1
    d.close()


def test_after_the_bounded_wait_a_shrunk_pool_is_made_and_the_warning_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    d, shm, mem, full = _old_holder_then_retry(tmp_path, monkeypatch, ram_grow_wait_s=0.3)
    assert d.store is not None
    with caplog.at_level(logging.INFO, logger="lmw_kv.store"):
        shm.unmap((0, 1))
        _until(lambda: d.store.ram_bytes() > 0)
    got = d.store.ram_bytes()
    assert 0 < got < full and got == full // 2 // PAGE * PAGE  # what memory allowed, whole pages
    assert d.store.pool_error() is None
    assert any(
        "shrunk" in r.getMessage() and "did not come back" in r.getMessage() for r in caplog.records
    )
    d.close()


def test_a_pool_that_fits_in_full_at_the_first_retry_is_made_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d, shm, mem, full = _old_holder_then_retry(tmp_path, monkeypatch, ram_grow_wait_s=30.0)
    assert d.store is not None
    mem.n = full
    t0 = time.monotonic()
    shm.unmap((0, 1))
    _until(lambda: d.store.ram_bytes() == full)
    assert time.monotonic() - t0 < 5
    d.close()


def test_a_restart_beside_running_engines_gets_the_whole_pool_and_a_cold_start_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Memory for two pools, half a pool of margin: with 4 workers reserved (a quarter pool each) (a cold
    start) the pool is shrunk; with none reserved (they run already) it is whole. The numbers
    the decision used are logged."""
    import logging

    from lmw_kv import ram as ram_mod

    monkeypatch.setattr("lmw_kv.ram.MIN_POOL_BYTES", PAGE)
    monkeypatch.setattr("lmw_kv.ram.free_bytes", lambda _d: 1 << 40)
    monkeypatch.setattr("lmw_kv.store.fit_shm", lambda path, wanted: wanted)
    full = 16 * PAGE
    monkeypatch.setattr(ram_mod, "ENGINE_WORKER_RESERVE_BYTES", full // 4)
    monkeypatch.setattr(ram_mod, "memory_margin", lambda total: full // 2)
    monkeypatch.setattr(ram_mod, "memory_room", lambda **kw: (2 * full, 8 * full))
    got: dict[int, int] = {}
    for workers in (4, 0):
        caplog.clear()
        d = Restartable(tmp_path / f"w{workers}", engine_workers=workers)
        (tmp_path / f"w{workers}").mkdir()
        with caplog.at_level(logging.INFO, logger="lmw_kv.store"):
            d.start()
        assert d.store is not None
        got[workers] = d.store.ram_bytes()
        line = [r.getMessage() for r in caplog.records if "RAM pool sizing" in r.getMessage()]
        assert len(line) == 1 and f"{workers} worker(s) not running yet" in line[0]
        assert "margin" in line[0] and "available" in line[0] and "fits" in line[0]
        d.close()
    assert got[0] == full  # 2 - 0.5 margin = 1.5 pools: the whole pool
    assert got[4] == full // 2 // PAGE * PAGE  # 2 - 0.5 - 4 x 0.25 = half a pool


def test_a_new_file_with_the_old_inode_number_is_still_seen_as_a_new_file(tmp_path: Path) -> None:
    """ext4 hands a freed inode number out again: the link count of the kept handle, not the
    inode number, says the mapped file was deleted."""
    path = tmp_path / "pool"
    path.write_bytes(b"\0" * PAGE)
    w = Worker("unused")
    w.path = str(path)
    st = os.stat(path)
    w.ram_id = (st.st_dev, st.st_ino)
    w.fd = os.open(path, os.O_RDWR)
    assert w.same_file()
    os.unlink(path)
    path.write_bytes(b"\0" * PAGE)  # a new file at the path (the inode number may be the same)
    assert w.same_file() is False
    os.close(w.fd)
    w.reattacher.close()
