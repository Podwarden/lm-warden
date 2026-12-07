"""The loss counters (``stats.losses``) that show a full write queue, a revoked NVMe copy or a
reclaim that took more than it should, and the journal's counters; plus the write retries,
the cascade pass-over and the journal-thread tenant persistence.

``SEGMENT_BYTES`` is shrunk so one segment file holds exactly four blocks of ``GROUPS``.
"""

from __future__ import annotations

import random
import threading
import time
from pathlib import Path

import pytest

from lmw_kv import store as store_mod
from lmw_kv.fair import Policy, TenantPolicy
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    ROOT,
    SCOPE,
    Conn,
    _k,
    opened,  # noqa: F401  (fixture)
)
from tests.unit.lmw_kv.test_store_fair_nvme import (
    SEG,
    C,
    V,
    X,
    _cfg,
    _reg,
    _store,
    _w,
)


@pytest.fixture(autouse=True)
def _small_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", SEG)


def _commit(s: Store, ns_id: bytes, key: bytes, tenant: bytes = X) -> bool:
    got = s.begin_save(ns_id, key, ROOT, SCOPE, tenant=tenant)
    if got is None:
        return False
    s.commit_save(ns_id, key)
    return True


def _queue_full(s: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(s, "_queue_room", lambda: False)


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_late_block_evicted_before_its_write_is_counted(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=2), Policy(mode=mode))  # type: ignore[arg-type]
    ns_id = _reg(s)
    _queue_full(s, monkeypatch)
    for i in range(4):  # two slots: the first two go before the writer ever saw them
        assert _commit(s, ns_id, _k(f"l{i}"))
    sat = s.stats()["losses"]
    assert sat["evicted_not_durable"] == 2 == sat["evicted_not_durable_from_late"]
    assert sat["evicted_not_durable_write_skipped"] == sat["evicted_not_durable_other"] == 0


def test_a_block_whose_write_found_no_room_is_counted_as_write_skipped(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=2), Policy(mode="lru"))
    ns_id = _reg(s)
    monkeypatch.setattr(s, "_make_nvme_room", lambda *a, **k: False)
    for i in range(3):
        _w(s, ns_id, _k(f"w{i}"), X)
    sat = s.stats()["losses"]
    assert sat["evicted_not_durable_write_skipped"] == 1 == sat["evicted_not_durable"]


def test_a_durable_block_leaving_ram_is_not_counted(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=2), Policy(mode="lru"))
    ns_id = _reg(s)
    for i in range(4):
        _w(s, ns_id, _k(f"d{i}"), X)
    st = s.stats()
    assert st["evictions"] >= 2 and st["losses"]["evicted_not_durable"] == 0


def test_a_save_with_no_evictable_slot_is_counted_as_refused_noslot(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=2), Policy(mode="lru"))
    ns_id = _reg(s)
    for i in range(2):  # both slots hold saves in flight: nothing can be evicted
        assert s.begin_save(ns_id, _k(f"s{i}"), ROOT, SCOPE, tenant=X) is not None
    assert s.begin_save(ns_id, _k("s2"), ROOT, SCOPE, tenant=X) is None
    sat = s.stats()["losses"]
    assert sat["save_refused_noslot"] == 1 and sat["save_refused_fair"] == 0


def test_a_save_over_the_tenants_ram_share_is_counted_as_refused_fair(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    pol = Policy(mode="fair", tenants={C: TenantPolicy(max_ram_pct=50)})
    s = _store(opened, _cfg(tmp_path, segs=4, slots=4), pol)
    ns_id = _reg(s)
    for i in range(2):  # saves in flight fill the tenant's cap of two slots
        assert s.begin_save(ns_id, _k(f"c{i}"), ROOT, SCOPE, tenant=C) is not None
    assert s.begin_save(ns_id, _k("c2"), ROOT, SCOPE, tenant=C) is None
    sat = s.stats()["losses"]
    assert sat["save_refused_fair"] == 1 and sat["save_refused_noslot"] == 0


def test_a_reclaim_counts_the_descendants_it_takes_beyond_the_segments_own_records(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=2, slots=2), Policy(mode="lru"))
    ns_id = _reg(s)
    parent = ROOT
    for i in range(8):  # one chain over two segments, RAM only holds the last two
        _w(s, ns_id, _k(f"n{i}"), X, parent=parent)
        parent = _k(f"n{i}")
    assert s.stats()["losses"]["reclaim_cascade_dropped"] == 0
    _w(s, ns_id, _k("other"), X)  # needs a segment: the oldest goes, and the chain with it
    assert s.stats()["losses"]["reclaim_cascade_dropped"] == 4


def test_the_journal_counts_its_ops_by_kind_and_how_long_a_drain_took(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=4), Policy(mode="lru"))
    ns_id = _reg(s)
    for i in range(3):
        _w(s, ns_id, _k(f"j{i}"), X)
    s._journal_drain()
    j = s.stats()["journal"]
    assert j["ops_put"] == 3 and j["drains"] >= 1
    assert 0.0 <= j["drain_s_max"] <= j["drain_s_sum"]
    assert set(j) >= {"ops_put", "ops_touch", "ops_del", "ops_unlink"}


def test_a_pending_block_is_evicted_and_counted_as_from_late(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=2), Policy(mode="lru"))
    ns_id = _reg(s)
    _queue_full(s, monkeypatch)
    for i in range(3):
        assert _commit(s, ns_id, _k(f"o{i}"))
    assert s.stats()["losses"]["evicted_not_durable_from_late"] == 1


def _plan_by_scan(s: Store, ns_id: bytes, seg: int) -> tuple[set[bytes], set[bytes]] | None:
    """``_plan_reclaim`` as it was before the children index: the same walk, with the RAM
    children of a parent found by scanning the whole ``_ram`` dict."""
    known = ns_id in s._manifests
    keys = list(s._seg_bytes.get((ns_id, seg), ())) if known else []
    nvme_drop: set[bytes] = set(keys)
    ram_drop: set[bytes] = set()
    lost: list[bytes] = []
    for key in keys:
        b = s._ram.get((ns_id, key))
        if b is not None and b.state == store_mod._PROMOTING:
            return None
        if b is None or b.state != store_mod._VALID:
            lost.append(key)
    if not lost:
        return nvme_drop, ram_drop
    ram_kids: dict[bytes, list[bytes]] = {}
    for (bns, bkey), b in s._ram.items():
        if bns == ns_id:
            ram_kids.setdefault(b.parent, []).append(bkey)
    seen = set(lost)
    while lost:
        parent = lost.pop()
        kids = set(ram_kids.get(parent, []))
        if known:
            on_nvme = s._nv_child.get((ns_id, parent))
            if on_nvme is not None:
                if isinstance(on_nvme, bytes):
                    kids.add(on_nvme)
                else:
                    kids.update(on_nvme)
        for kid in kids - seen:
            seen.add(kid)
            b = s._ram.get((ns_id, kid))
            if b is not None:
                if b.state != store_mod._VALID or b.pins or b.queued:
                    return None
                ram_drop.add(kid)
            nvme_drop.add(kid)
            lost.append(kid)
    return nvme_drop, ram_drop


@pytest.mark.parametrize("seed", range(5))
def test_the_children_index_plans_every_reclaim_as_the_full_scan_did(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    seed: int,
) -> None:
    rnd = random.Random(seed)
    s = _store(opened, _cfg(tmp_path, segs=12, slots=6), Policy(mode="lru"))
    ns_a, ns_b = _reg(s, "r1"), _reg(s, "r2")
    stored: dict[bytes, list[bytes]] = {ns_a: [ROOT], ns_b: [ROOT]}
    for i in range(70):  # trees, with RAM too small for them: some blocks only on NVMe
        ns_id = rnd.choice((ns_a, ns_b))
        key = _k(f"{seed}-{i}")
        parent = rnd.choice(stored[ns_id][-8:] if rnd.random() < 0.7 else stored[ns_id])
        if s.begin_save(ns_id, key, parent, SCOPE, tenant=X) is None:
            continue  # RAM full of blocks that cannot go yet: the store refused
        s.commit_save(ns_id, key)
        s.flush()
        stored[ns_id].append(key)
        if rnd.random() < 0.05:  # a pinned or still-saving block makes some plans refuse
            other = _k(f"{seed}-busy-{i}")
            if s.begin_save(ns_id, other, rnd.choice(stored[ns_id]), SCOPE, tenant=X) is not None:
                stored[ns_id].append(other)
                if rnd.random() < 0.5:
                    s.commit_save(ns_id, other)
    with s._cond:
        want = {
            (ns_id, k): b.parent for (ns_id, k), b in s._ram.items()
        }  # the index holds exactly the RAM blocks, under their parents
        have = {(ns_id, k): p[1] for p, ks in s._ram_kids.items() for k in ks for ns_id in (p[0],)}
        assert have == want and all(s._ram_kids.values())
        plans = 0
        for ns_id, seg in sorted(s._segs):
            got = s._plan_reclaim(ns_id, seg)
            old = _plan_by_scan(s, ns_id, seg)
            assert (got is None) == (old is None)
            if got is not None and old is not None:
                assert got[0] == old[0] and {ik[1] for ik, _ in got[1]} == old[1]
                plans += len(got[0])
        assert plans > 0


def test_the_parent_check_refusals_are_in_the_losses_block(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=4), Policy(mode="lru"))
    ns_id = _reg(s)
    assert s.begin_save(ns_id, _k("kid"), _k("missing"), SCOPE, depth=3) is None
    assert s.stats()["losses"]["parent_refused"] == 1


def test_a_load_hands_tenant_changes_to_the_journal_thread(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=4), Policy(mode="lru"))
    ns_id = _reg(s)
    keys = [_k(f"t{i}") for i in range(3)]
    parent = ROOT
    for key in keys:
        _w(s, ns_id, key, X, parent=parent)
        parent = key
    s._journal_drain()
    caller = threading.get_ident()
    drained_by: list[int] = []
    real = s._journal_drain

    def drain() -> None:
        drained_by.append(threading.get_ident())
        real()

    monkeypatch.setattr(s, "_journal_drain", drain)
    h = s.begin_load(ns_id, keys, tenant=V)
    assert len(h.slots) == 3
    assert caller not in drained_by  # the load did not wait for the manifest
    deadline = time.monotonic() + 5
    while s._tenant_dirty and time.monotonic() < deadline:
        time.sleep(0.01)
    s.end_load(h.id)
    assert not s._tenant_dirty
    assert {e.tenant for k in keys for e in s._manifests[ns_id].get(ns_id, k)} == {V}


def test_nothing_dirty_means_no_journal_drain(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=4))
    calls: list[int] = []
    monkeypatch.setattr(s, "_journal_drain", lambda: calls.append(1))
    s._persist_tenants()
    assert calls == []


def _busy_planner(s: Store, monkeypatch: pytest.MonkeyPatch, busy: list[int]) -> None:
    """``_plan_reclaim`` that refuses as a busy block does while ``busy`` has a count left."""
    real = s._plan_reclaim

    def plan(ns_id: bytes, seg: int) -> object:
        if busy and busy[0] > 0:
            busy[0] -= 1
            s._busy_plans += 1
            return None
        return real(ns_id, seg)

    monkeypatch.setattr(s, "_plan_reclaim", plan)


def _full_nvme(s: Store, ns_id: bytes) -> None:
    for i in range(3):  # all the one segment's cap holds: the next block needs a reclaim
        _w(s, ns_id, _k(f"f{i}"), X)


def test_a_write_refused_by_busy_plans_is_tried_again(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=1, slots=8), Policy(mode="lru"))
    ns_id = _reg(s)
    _full_nvme(s, ns_id)
    busy = [10**6]
    _busy_planner(s, monkeypatch, busy)
    _w(s, ns_id, _k("late"), X)
    b = s._ram[(ns_id, _k("late"))]
    assert not b.write_skipped
    assert (b.retries, b.late) == (1, True)
    busy[0] = 0  # the blocks are free now
    with s._cond:
        b.retry_after = 0.0  # the retry is due
        s._queue_late()
    s.flush()
    assert b.durable


def test_the_retries_of_a_write_are_bounded(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=1, slots=8), Policy(mode="lru"))
    ns_id = _reg(s)
    _full_nvme(s, ns_id)
    _busy_planner(s, monkeypatch, [10**6])  # busy for good
    _w(s, ns_id, _k("late"), X)
    for _ in range(store_mod.LATE_RETRIES + 2):
        with s._cond:
            s._ram[(ns_id, _k("late"))].retry_after = 0.0  # due
            s._queue_late()
        s.flush()
    b = s._ram[(ns_id, _k("late"))]
    assert b.write_skipped and b.retries == store_mod.LATE_RETRIES and not b.durable
    assert s.stats()["losses"]["write_requeued"] == store_mod.LATE_RETRIES


def test_a_ram_copy_that_lost_its_nvme_copy_is_queued_again(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=4, slots=8), Policy(mode="lru"))
    ns_id = _reg(s)
    _w(s, ns_id, _k("a"), X)
    b = s._ram[(ns_id, _k("a"))]
    assert b.durable
    with s._cond:
        s._drop_nvme(ns_id, _k("a"))
    assert not b.durable and b.late and list(s._late) == [(ns_id, _k("a"))]


def test_busy_plans_do_not_use_up_the_reclaim_tries(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _store(opened, _cfg(tmp_path, segs=20, slots=8), Policy(mode="fair"))
    ns_id = _reg(s)
    for i in range(40):
        _w(s, ns_id, _k(f"s{i}"), X)
    _busy_planner(s, monkeypatch, [store_mod.RECLAIM_TRIES])  # as many busy as tries
    with s._cond:
        chosen = s._choose_segment(b"", 0)
    assert chosen is not None


def _reclaim_one(s: Store, mode: str) -> bool:
    with s._cond:
        return s._reclaim_segment() if mode == "fair" else s._reclaim_oldest_segment()


def _chain_then_independents(s: Store, ns_id: bytes, independents: int) -> list[bytes]:
    """Six chained blocks over two segments, then ``independents`` blocks, one segment's worth."""
    chain = [_k(f"c{i}") for i in range(6)]
    parent = ROOT
    for key in chain:
        _w(s, ns_id, key, X, parent=parent)
        parent = key
    for i in range(independents):
        _w(s, ns_id, _k(f"y{i}"), X)
    return chain


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_reclaim_cascade_is_passed_over_for_a_segment_that_takes_nothing_else(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    monkeypatch.setattr(store_mod, "CASCADE_K", 0)  # any descendant beyond the segment's own
    s = _store(opened, _cfg(tmp_path, segs=8, slots=2), Policy(mode=mode))  # type: ignore[arg-type]
    ns_id = _reg(s)
    chain = _chain_then_independents(s, ns_id, 3)
    _reclaim_one(s, mode)
    with s._cond:
        kept = [(ns_id, k) in s._nv for k in chain]
    # the first segment (whose chain continues in the next) is passed over
    assert kept[:3] == [True] * 3
    assert s.stats()["losses"]["reclaim_plans_refused_cascade"] > 0


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_cascade_is_taken_when_no_other_plan_exists(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    monkeypatch.setattr(store_mod, "CASCADE_K", 0)
    s = _store(opened, _cfg(tmp_path, segs=8, slots=2), Policy(mode=mode))  # type: ignore[arg-type]
    ns_id = _reg(s)
    chain = _chain_then_independents(s, ns_id, 0)
    _queue_full(s, monkeypatch)  # a RAM-only child of the chain's end: every plan cascades
    assert s.begin_save(ns_id, _k("kid"), chain[-1], SCOPE, tenant=X) is not None
    s.commit_save(ns_id, _k("kid"))
    assert _reclaim_one(s, mode)  # none is free of it: one is taken anyway
    with s._cond:
        assert not all((ns_id, k) in s._nv for k in chain)
    assert s.stats()["losses"]["reclaim_plans_refused_cascade"] > 0
