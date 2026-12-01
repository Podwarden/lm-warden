"""No disk work under the store lock: the in-memory NVMe index answers every read, and the
manifest (rows, deletes, touches) and the removal of reclaimed segments follow it through
a journal applied outside the lock.

``SEGMENT_BYTES`` is shrunk so one segment file holds exactly four blocks of ``GROUPS``.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import store as store_mod
from lmw_kv.format import SegmentWriter
from lmw_kv.manifest import Manifest
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    GROUPS,
    ROOT,
    SCOPE,
    Conn,
    _disk,
    _k,
    _payload,
    opened,  # noqa: F401  (fixture)
)
from tests.unit.lmw_kv.test_store_fair_nvme import (
    SEG,
    X,
    _cfg,
    _on_nvme,
    _reg,
    _store,
    _w,
)

_MANIFEST_CALLS = (
    "apply", "put", "get", "delete", "touch", "set_tenant", "set_tenants", "has_child",
    "segment_in_use", "keys_in_segment", "children", "leaves_lru", "longest_prefix",
)  # fmt: skip


@pytest.fixture(autouse=True)
def _small_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", SEG)


def _watch_disk(monkeypatch: pytest.MonkeyPatch, s: Store) -> tuple[list[str], list[str]]:
    """Record every manifest call, segment close and file removal: (all, under the lock)."""
    seen: list[str] = []
    locked: list[str] = []

    def note(name: str) -> None:
        seen.append(name)
        if s._cond._is_owned():  # type: ignore[attr-defined]
            locked.append(name)

    def wrap(cls: Any, attr: str, name: str) -> None:
        real = getattr(cls, attr)

        def call(*args: Any, **kw: Any) -> Any:
            note(name)
            return real(*args, **kw)

        monkeypatch.setattr(cls, attr, call)

    for attr in _MANIFEST_CALLS:
        wrap(Manifest, attr, f"sql.{attr}")
    wrap(SegmentWriter, "append", "seg.append")
    wrap(SegmentWriter, "close", "seg.close")
    real_unlink = Path.unlink

    def unlink(self: Path, *args: Any, **kw: Any) -> None:
        if self.suffix == ".seg":
            note("unlink")
        real_unlink(self, *args, **kw)

    monkeypatch.setattr(Path, "unlink", unlink)
    return seen, locked


def _save(s: Store, ns_id: bytes, key: bytes, parent: bytes = ROOT) -> None:
    got = s.begin_save(ns_id, key, parent, SCOPE, tenant=X)
    assert got is not None
    s.commit_save(ns_id, key)


def test_saves_reclaims_and_loads_touch_no_disk_under_the_store_lock(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path, segs=3, slots=4)  # 12 blocks fit on NVMe, 4 in RAM
    s = _store(opened, cfg)
    ns_id = _reg(s)
    seen, locked = _watch_disk(monkeypatch, s)
    keys = [_k(f"b{i}") for i in range(40)]
    for i, key in enumerate(keys):  # short chains, so reclaims have descendants to follow
        _w(s, ns_id, key, X, parent=ROOT if i % 3 == 0 else keys[i - 1])
        if i % 5 == 4:  # a load of the newest blocks: RAM hits and NVMe promotions
            h = s.begin_load(ns_id, [keys[i - 1]], tenant=X)
            s.end_load(h.id, used=True)
    s.flush()
    assert s.stats()["nvme_evictions"] > 0  # segments were reclaimed
    assert {"sql.apply", "seg.append", "unlink"} <= set(seen)
    assert locked == []  # not one of them with the store lock held
    # and nothing reads the manifest any more once the store is open
    reads = {"sql.get", "sql.has_child", "sql.children", "sql.keys_in_segment",
             "sql.segment_in_use", "sql.leaves_lru", "sql.longest_prefix"}  # fmt: skip
    assert not reads & set(seen)


def test_a_reclaimed_segment_file_goes_after_the_rows_of_its_blocks(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _cfg(tmp_path, segs=2, slots=4)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    keys = [_k(f"b{i}") for i in range(7)]  # a full segment and three blocks of the next
    for key in keys:
        _w(s, ns_id, key, X)
    assert _on_nvme(s, ns_id, keys) == 7 and _disk(cfg) <= cfg.nvme_cap_bytes
    order: list[tuple[str, Any]] = []
    real_apply, real_unlink = Manifest.apply, Path.unlink

    def apply(self: Manifest, ns: bytes, ops: Any) -> None:
        order.extend((op[0], op[1]) for op in ops)
        real_apply(self, ns, ops)

    def unlink(self: Path, *args: Any, **kw: Any) -> None:
        if self.suffix == ".seg":
            order.append(("unlink", self.name))
        real_unlink(self, *args, **kw)

    monkeypatch.setattr(Manifest, "apply", apply)
    monkeypatch.setattr(Path, "unlink", unlink)
    _w(s, ns_id, _k("new"), X)  # no room: the oldest segment (b0..b3) is reclaimed
    assert _on_nvme(s, ns_id, keys[:4]) == 0 and _on_nvme(s, ns_id, keys[4:]) == 3
    gone = [i for i, (kind, _) in enumerate(order) if kind == "unlink"]
    dels = [i for i, (kind, key) in enumerate(order) if kind == "del" and key in keys[:4]]
    assert len(gone) == 1 and len(dels) == 4 and max(dels) < gone[0]
    assert _disk(cfg) <= cfg.nvme_cap_bytes
    m = s._manifests[ns_id]
    assert all(m.get(ns_id, key) == [] for key in keys[:4])
    assert all(len(m.get(ns_id, key)) == len(GROUPS) for key in [*keys[4:], _k("new")])


def test_a_written_block_is_found_and_loaded_before_its_rows_reach_the_manifest(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index is what reads use: a block is loadable from NVMe as soon as its records
    are in the segment, while its manifest rows still wait in the journal."""
    cfg = _cfg(tmp_path, segs=8, slots=2)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    held, release = threading.Event(), threading.Event()
    real_apply = Manifest.apply

    def slow_apply(self: Manifest, ns: bytes, ops: Any) -> None:
        held.set()
        release.wait(30)
        real_apply(self, ns, ops)

    conn = Conn(cfg.ram_path, GROUPS)
    opened.append(conn)
    a, b, c = _k("a"), _k("b"), _k("c")
    try:
        monkeypatch.setattr(Manifest, "apply", slow_apply)
        for key in (a, b, c):  # two slots: a leaves RAM once it is on NVMe
            offs = s.begin_save(ns_id, key, ROOT, SCOPE, tenant=X)
            assert offs is not None
            conn.write(key, offs)
            s.commit_save(ns_id, key)
            s._queue.join()  # written (the journal may still hold its rows)
        assert held.wait(30)  # the writer is idle and stuck applying the journal
        assert s._manifests[ns_id].get(ns_id, c) == []  # the newest rows are not on disk yet
        assert (ns_id, a) not in s._ram and s.lookup(ns_id, [a]) == 1
        h = s.begin_load(ns_id, [a])  # promoted from the segment, located by the index
        assert len(h.slots) == 1 and h.nvme_blocks == 1
        assert conn.read(h.slots[0]) == {g: _payload(a, g, n) for g, n in GROUPS.items()}
        s.end_load(h.id)
    finally:
        release.set()
    s.flush()
    assert all(len(s._manifests[ns_id].get(ns_id, key)) == len(GROUPS) for key in (a, b, c))


def test_the_index_and_the_manifest_agree_after_a_flush_and_after_a_reopen(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    cfg = _cfg(tmp_path, segs=3, slots=4)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    keys = [_k(f"b{i}") for i in range(30)]
    conn = Conn(cfg.ram_path, GROUPS)
    opened.append(conn)
    for i, key in enumerate(keys):
        offs = s.begin_save(ns_id, key, ROOT if i % 4 == 0 else keys[i - 1], SCOPE, tenant=X)
        assert offs is not None
        conn.write(key, offs)
        s.commit_save(ns_id, key)
        s.flush()

    def index(st: Store) -> dict[bytes, Any]:
        with st._cond:
            return {
                ik[1]: (r.parent, r.locs, r.groups, r.nbytes, r.scope, r.tenant, r.model, r.pos)
                for ik, r in st._nv.items()
                if ik[0] == ns_id
            }

    before = index(s)
    rows = {r.key: r for r in s._manifests[ns_id].iter_blocks(ns_id)}
    assert set(rows) == set(before) and 0 < len(before) < len(keys)  # some were reclaimed
    for key, r in rows.items():
        assert (r.parent, r.locs, r.groups) == before[key][:3]
    with s._cond:
        kids = dict(s._nv_kids)
        named = {pk: ({v} if isinstance(v, bytes) else set(v)) for pk, v in s._nv_child.items()}
    assert {pk: len(v) for pk, v in named.items()} == kids
    s.close()
    opened.remove(s)

    s2 = _store(opened, cfg)
    assert _reg(s2) == ns_id
    assert index(s2) == before
    stored = [k for k in keys if k in before]
    conn2 = Conn(cfg.ram_path, GROUPS)
    opened.append(conn2)
    for key in stored[-3:]:  # read back through the reopened index
        h = s2.begin_load(ns_id, [key])
        assert len(h.slots) == 1
        assert conn2.read(h.slots[0]) == {g: _payload(key, g, n) for g, n in GROUPS.items()}
        s2.end_load(h.id)


def test_a_block_that_found_the_write_queue_full_is_written_when_there_is_room(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store_mod, "WRITE_QUEUE_MAX", 2)
    monkeypatch.setattr(store_mod, "WRITE_QUEUE_SHARE", 0.0)
    cfg = _cfg(tmp_path, segs=8, slots=8)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    gate, entered = threading.Event(), threading.Event()
    real = s._write_through_once

    def paced(ik: Any) -> None:
        entered.set()
        gate.wait(30)
        real(ik)

    s._write_through_once = paced  # type: ignore[method-assign]
    keys = [_k(f"b{i}") for i in range(6)]
    try:
        _save(s, ns_id, keys[0])
        assert entered.wait(30)  # the writer holds the first; the queue is empty again
        for i in range(1, 6):
            _save(s, ns_id, keys[i], parent=keys[i - 1])
        with s._cond:
            queued = [s._ram[(ns_id, k)].queued for k in keys]
            late = list(s._late)
        assert queued == [True, True, True, False, False, False]  # two wait, three found it full
        assert late == [(ns_id, k) for k in keys[3:]]
        assert s.lookup(ns_id, keys) == 6  # in RAM meanwhile, and found
    finally:
        gate.set()
    s.flush()
    assert _on_nvme(s, ns_id, keys) == 6  # every one reached NVMe, oldest first
    with s._cond:
        assert not s._late and all(s._ram[(ns_id, k)].durable for k in keys)


def test_a_late_block_that_left_ram_is_forgotten(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store_mod, "WRITE_QUEUE_MAX", 1)
    monkeypatch.setattr(store_mod, "WRITE_QUEUE_SHARE", 0.0)
    cfg = _cfg(tmp_path, segs=8, slots=3)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    gate, entered = threading.Event(), threading.Event()
    real = s._write_through_once

    def paced(ik: Any) -> None:
        entered.set()
        gate.wait(30)
        real(ik)

    s._write_through_once = paced  # type: ignore[method-assign]
    a, b, c, d = (_k(n) for n in "abcd")
    try:
        _save(s, ns_id, a)
        assert entered.wait(30)
        _save(s, ns_id, b)  # waits in the queue of one
        _save(s, ns_id, c)  # finds it full: RAM only, a leaf
        _save(s, ns_id, d)  # no free slot: c is the only block that may go
        assert s.lookup(ns_id, [c]) == 0 and s.lookup(ns_id, [d]) == 1
    finally:
        gate.set()
    s.flush()
    assert _on_nvme(s, ns_id, [a, b, c, d]) == 3 and s.lookup(ns_id, [c]) == 0
    with s._cond:
        assert not s._late


def test_the_write_queue_holds_a_share_of_the_pool(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(store_mod, "WRITE_QUEUE_MAX", 1)
    cfg = _cfg(tmp_path, segs=8, slots=8)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    assert store_mod.WRITE_QUEUE_SHARE == 0.5
    gate, entered = threading.Event(), threading.Event()
    real = s._write_through_once

    def paced(ik: Any) -> None:
        entered.set()
        gate.wait(30)
        real(ik)

    s._write_through_once = paced  # type: ignore[method-assign]
    keys = [_k(f"b{i}") for i in range(7)]
    try:
        _save(s, ns_id, keys[0])
        assert entered.wait(30)
        for key in keys[1:]:
            _save(s, ns_id, key)
        with s._cond:
            waiting = sum(s._ram[(ns_id, k)].queued for k in keys[1:])
        assert waiting == 4  # half of the 8 slots, not WRITE_QUEUE_MAX
    finally:
        gate.set()
    s.flush()
    assert _on_nvme(s, ns_id, keys) == 7


def test_stats_does_not_walk_every_member_of_a_live_position(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reuse report asks, per position, whether it is dead and who pays: both stop at
    the first live member (a position has one member per namespace: 48 on a 4-GPU model)."""
    cfg = _cfg(tmp_path, segs=8, slots=8)
    s = _store(opened, cfg)
    ids = [_reg(s, rev=f"r{i}") for i in range(6)]
    pos = _k("p")
    for ns_id in ids:
        got = s.begin_save(ns_id, _k("k"), ROOT, SCOPE, tenant=X, pos=pos)
        assert got is not None
        s.commit_save(ns_id, _k("k"))
    s.flush()
    asked: list[bytes] = []
    real_dead = Store._dead

    def dead(self: Store, ns_id: bytes, tag: bytes) -> bool:
        asked.append(ns_id)
        return real_dead(self, ns_id, tag)

    monkeypatch.setattr(Store, "_dead", dead)
    with s._cond:
        (position,) = [p for p in s._positions["ram"] if p[1] == pos]
        assert s._reuse_dead(position) is False
        assert len(asked) == 1
        assert s._reuse_charged(position) == X
    st = s.stats()
    assert st["by_tenant"][X.hex()]["reuse"]["charged"]["positions"]["ram"] == 1
