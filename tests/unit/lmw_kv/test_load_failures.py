"""Failed store loads on d5 (kv-store-and-daemon): why they ended "incomplete" and what the
request records afterwards. Real daemon where the failure needs one."""

from __future__ import annotations

from typing import Any

import pytest

from lmw_kv import connector_logic as cl
from lmw_kv.client import Client
from tests.unit.lmw_kv import test_daemon
from tests.unit.lmw_kv.test_daemon import GROUPS, NS, ROOT, Running, _k

running = test_daemon.running  # the daemon fixture: a 16-slot pool and an NVMe tier

T = bytes([1]) * 16


def _chain(n: int) -> list[bytes]:
    return [_k(f"b{i}") for i in range(n)]


def _save(c: Client, ns: bytes, keys: list[bytes]) -> None:
    blocks = [
        {"ns": ns, "key": k, "parent": keys[i - 1] if i else ROOT, "scope": b"", "depth": i}
        for i, k in enumerate(keys)
    ]
    offs = c.begin_saves(blocks)
    assert offs is not None and all(o is not None for o in offs)
    assert c.commit_saves([(ns, k) for k in keys])


def test_a_load_waits_for_slots_that_other_loads_hold_then_succeeds(running: Running) -> None:
    """The pool is pinned whole by another request's load: the old 0.2 s budget made this
    load fail ("incomplete") although its blocks were stored; now it waits and succeeds."""
    c = Client(running.sock, timeout_s=30.0, slow_timeout_s=30.0)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain(24)  # 16 slots, two per block: all but the last 8 blocks are NVMe only
    for i in range(0, 24, 4):
        _save(c, ns, keys[i : i + 4])
        running.store.flush()  # written to NVMe, so the next batch can evict it
    assert c.lookup(ns, keys) == 24
    hold = c.begin_load(ns, keys[-8:])  # another request pins every slot
    assert hold is not None and len(hold[1]) == 8

    released: list[int] = []

    def sleep(s: float) -> None:
        released.append(1)
        if len(released) == 30:  # ~2 s of waiting later the other load finishes
            c.end_load(hold[0], used=True)

    copies: list[tuple[int, int, int]] = []
    job = cl.LoadJob("r", "t", 4 * 16, [cl.LoadEntry(0, keys[:4], list(range(100, 104)))], False, T)
    got = cl.run_load_job(
        c, job, {0: ns}, {0: "full"}, {0: 1000}, 1 << 30,
        lambda g, b, o: copies.append((g, b, o)), lambda: None, lambda: True,
        window=4, sleep=sleep,
    )  # fmt: skip
    assert got == [4] and len(copies) == 4  # all four promoted from NVMe
    assert len(released) >= 30


def test_a_load_that_never_gets_slots_fails_after_the_budget(running: Running) -> None:
    c = Client(running.sock, timeout_s=30.0, slow_timeout_s=30.0)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain(24)
    for i in range(0, 24, 4):
        _save(c, ns, keys[i : i + 4])
        running.store.flush()  # written to NVMe, so the next batch can evict it
    assert c.begin_load(ns, keys[-8:]) is not None
    slept: list[float] = []
    job = cl.LoadJob("r", "t", 128, [cl.LoadEntry(0, keys[:4], list(range(4)))], False, T)
    got = cl.run_load_job(
        c, job, {0: ns}, {0: "full"}, {0: 1000}, 1 << 30, lambda *a: None, lambda: None,
        lambda: True, window=4, sleep=slept.append,
    )  # fmt: skip
    assert got is None and cl.LOAD_SLOT_WAIT_S - 0.2 <= sum(slept) <= cl.LOAD_SLOT_WAIT_S


def test_a_failed_load_records_no_tokens_and_the_wasted_time(running: Running) -> None:
    """After a failed load the turn reads "nothing loaded" (not NULL), and the cost model
    learns nothing from it."""
    c = Client(running.sock, timeout_s=30.0, slow_timeout_s=30.0)
    job = cl.LoadJob("r", "tag-1", 4000, [], True, T)
    cl.record_failed_load(c, job, 3.5, rank=1)  # only rank 0 records
    assert c.pop_hits("tag-1") == {}
    cl.record_failed_load(c, job, 3.5, rank=0)
    hits = c.pop_hits("tag-1")
    assert hits == {"ram_tokens": 0, "nvme_tokens": 0, "load_s": 3.5}
    snap = running.store.calib.snapshot()
    assert snap["tiers"]["ram"]["samples_total"] == 0
    assert snap["tiers"]["nvme"]["samples_total"] == 0


def test_serve_loads_records_a_failed_load_but_not_as_a_sample() -> None:
    jobs = [cl.LoadJob("bad", "tb", 4000, [], False, T), cl.LoadJob("ok", "to", 4000, [], False, T)]
    it = iter([*jobs, None])
    ok: list[str] = []
    failed: list[tuple[str, float]] = []

    class Tracker:
        def finish(self, rid: str, good: bool) -> None: ...

    class Q:
        def get(self) -> Any:
            return next(it)

    cl.serve_loads(
        Q(), Tracker(), lambda: None,  # type: ignore[arg-type]
        lambda j, c: [0] if j.req_id == "ok" else None,
        lambda j, n, s: ok.append(j.req_id), lambda e: None,
        lambda j, s: failed.append((j.req_id, s)),
    )  # fmt: skip
    assert ok == ["ok"] and [f[0] for f in failed] == ["bad"]


def test_pop_hits_uses_the_slow_deadline_not_the_hot_path_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proxy reads the hits with its 50 ms hot-path client: under a daemon busy with
    saves it timed out and the request's served_* were recorded NULL (d5, 44.6k recall)."""
    c = Client("/nonexistent", timeout_s=0.05, slow_timeout_s=2.0)
    seen: list[Any] = []

    def call(req: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        seen.append(timeout_s)
        return {"hits": {}}

    monkeypatch.setattr(c, "_call", call)
    assert c.pop_hits("t") == {}
    assert seen == [2.0]
