"""An NVMe reclaim does not drop live records to free
garbage, and a save offered for a stored block is a use of it.

The d5 office runs (Inkling-2-Mini, 12 KV groups): the window groups are saved only at a
prompt's end (an "anchor"), a stored prefix is loadable only where its anchors are, and one
segment of an anchor namespace holds the anchors of ~64 prompts. As soon as half of them
were dropped (their chains were reclaimed) the segment was "mostly garbage", went first, and
took the live anchors of the running sessions with it: 30 anchors were left for 96,597
attention blocks, and 222 of 242 stored chains could not be matched.

``SEGMENT_BYTES`` is shrunk so one segment file holds exactly four blocks of ``GROUPS``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lmw_kv import store as store_mod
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
    V,
    X,
    _cfg,
    _Clock,
    _on_nvme,
    _reg,
    _store,
    _w,
)


@pytest.fixture(autouse=True)
def _small_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", SEG)


def test_a_half_garbage_segment_keeps_its_live_records_until_it_is_the_oldest(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two namespaces of one model: ``attn`` (a prefix chain) and ``anchor`` (one block per
    prompt end). Half of the anchor segment's records are dropped, as the peers of reclaimed
    chains are. The next write needs room: the oldest segment goes, not the anchor segment
    with its two live anchors (it used to go first, for its garbage)."""
    s = _store(opened, _cfg(tmp_path, segs=4))
    attn = _reg(s, "attn")
    anchor = _reg(s, "anchor")
    old = [_k(f"o{i}") for i in range(4)]  # attn segment 1: the oldest, all live
    for key in old:
        _w(s, attn, key, X)
    anchors = [_k(f"a{i}") for i in range(4)]  # anchor segment 1: newer
    for key in anchors:
        _w(s, anchor, key, X)
    for i in range(2):  # the current segment of each namespace
        _w(s, attn, _k(f"x{i}"), X)
        _w(s, anchor, _k(f"y{i}"), X)
    with s._cond:
        for key in anchors[:2]:  # their chains were reclaimed: half the segment is garbage
            s._drop_nvme(anchor, key)
    for i in range(2, 6):  # fills attn's current segment and starts the next: over the cap
        _w(s, attn, _k(f"x{i}"), X)
    assert s.stats()["reclaim"]["reclaims"] == 1
    assert _on_nvme(s, anchor, anchors[2:]) == 2  # the live anchors are still loadable
    assert _on_nvme(s, attn, old) == 0  # the oldest segment paid for the room
    assert s.stats()["losses"]["reclaim_garbage_live_dropped"] == 0


def test_a_segment_with_no_live_record_still_goes_first(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All garbage costs nothing to reclaim: it is still taken before any live data."""
    s = _store(opened, _cfg(tmp_path, segs=6))
    ns_id = _reg(s)
    old = [_k(f"o{i}") for i in range(4)]
    new = [_k(f"n{i}") for i in range(4)]
    for key in old + new:
        _w(s, ns_id, key, X)
    for i in range(2):
        _w(s, ns_id, _k(f"x{i}"), X)
    with s._cond:
        for key in new[:3]:  # three of four dropped: one live record keeps it in line
            s._drop_nvme(ns_id, key)
        got = s._choose_segment(b"", 0)
        assert got is not None and got[1] == 1  # the oldest, by age
        s._drop_nvme(ns_id, new[3])  # nothing live left in segment 2
        got = s._choose_segment(b"", 0)
        assert got is not None and got[1] == 2 and got[2] == (set(), [])


def test_a_save_offered_for_a_stored_block_keeps_its_segment_young(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A prompt whose first blocks are already stored (a shared system prompt, a session's
    earlier turns served from the engine's own cache) offers them again: ``begin_save``
    refuses, and that is a use of the stored block. Its segment is then no
    longer the oldest, so the chain saved under it is not cut at the root."""
    clock = _Clock()
    s = _store(opened, _cfg(tmp_path, segs=6, clock=clock))
    ns_id = _reg(s)
    root = [_k(f"r{i}") for i in range(4)]  # segment 1: the shared prefix
    for i, key in enumerate(root):
        clock.now += 1
        _w(s, ns_id, key, X, parent=root[i - 1] if i else ROOT)
    clock.now += 100
    other = [_k(f"n{i}") for i in range(4)]  # segment 2: someone else's, newer
    for key in other:
        clock.now += 1
        _w(s, ns_id, key, X)
    for i in range(2):  # segment 3 is the writer's current one
        clock.now += 1
        _w(s, ns_id, _k(f"x{i}"), X)
    clock.now += 100
    for i, key in enumerate(root):  # the next request builds on the prefix
        assert s.begin_save(ns_id, key, root[i - 1] if i else ROOT, SCOPE, tenant=X) is None
    touched = s.stats()["losses"]["dup_save_touched"]
    with s._cond:
        got = s._choose_segment(b"", 0)
    assert got is not None
    assert touched == 4 and got[1] == 2  # the prefix is in use: the other segment is older
    for key in root:  # again at once: at most one refresh a minute per block
        assert s.begin_save(ns_id, key, ROOT, SCOPE, tenant=X) is None
    assert s.stats()["losses"]["dup_save_touched"] == touched


def test_the_refreshed_use_survives_a_restart(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock()
    cfg = _cfg(tmp_path, segs=6, clock=clock)
    s = _store(opened, cfg)
    ns_id = _reg(s)
    key = _k("r0")
    _w(s, ns_id, key, X)
    with s._cond:
        first = s._nv[(ns_id, key)].last_used
    clock.now += 1000
    assert s.begin_save(ns_id, key, ROOT, SCOPE, tenant=X) is None
    s.flush()
    s.close()
    opened.remove(s)
    s2 = _store(opened, cfg)
    ns2 = _reg(s2)
    with s2._cond:
        assert s2._nv[(ns2, key)].last_used > first


def test_an_over_share_tenants_oldest_segment_goes_not_its_fullest(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One tenant holds most of the NVMe, another a little, so the first is over its share
    (d5: 203 GB of a 60 GB share). Its older segment lost one record (a peer left); its
    newer one is whole. The shares only say whose segment goes, age says which (weighted
    bytes used to put the whole, newer segment first, the data saved last)."""
    clock = _Clock()
    s = _store(opened, _cfg(tmp_path, segs=8, clock=clock))
    ns_id = _reg(s)
    small = [_k(f"v{i}") for i in range(4)]  # segment 1: the small tenant's, under its share
    for key in small:
        clock.now += 1
        _w(s, ns_id, key, V)
    old = [_k(f"o{i}") for i in range(4)]  # segment 2: the big tenant's, older
    new = [_k(f"n{i}") for i in range(4)]  # segment 3: the big tenant's, newer, whole
    for key in old + new:
        clock.now += 100
        _w(s, ns_id, key, X)
    for i in range(14):  # segments 4 to 7 (the writer's current one): 21 blocks of a share of 16
        clock.now += 100
        _w(s, ns_id, _k(f"x{i}"), X)
    with s._cond:
        s._drop_nvme(ns_id, old[0])  # one of four: not "mostly garbage"
        assert s._segment_score(ns_id, 2)[0] == 0 and s._segment_score(ns_id, 3)[2] > 0
        got = s._choose_segment(b"", 0)
    assert got is not None
    assert got[1] == 2
