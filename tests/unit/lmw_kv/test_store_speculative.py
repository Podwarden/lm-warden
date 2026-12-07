# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""Speculative blocks (protocol minor 12): the per-chunk window snapshots.

They take only spare RAM (nothing is evicted for one), are never written to NVMe, are the
first blocks to go when room is needed, and never count as a loss. A save of the same key
that is not speculative (a prompt ends there) promotes the block to an ordinary one.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lmw_kv import protocol as p
from lmw_kv.fair import Policy
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    ROOT,
    SCOPE,
    Conn,
    _k,
    opened,  # noqa: F401  (fixture)
)
from tests.unit.lmw_kv.test_store_fair_nvme import X, _cfg, _reg, _store

SLOTS = 10  # ``PREFETCH_KEEP_FREE_SHARE`` keeps one of them free from speculative blocks


def _save(s: Store, ns_id: bytes, key: bytes, *, spec: bool = False) -> bool:
    if s.begin_save(ns_id, key, ROOT, SCOPE, tenant=X, spec=spec) is None:
        return False
    s.commit_save(ns_id, key)
    return True


def _open(tmp_path: Path, opened: list[Store | Conn], mode: str) -> tuple[Store, bytes]:
    s = _store(opened, _cfg(tmp_path, segs=64, slots=SLOTS), Policy(mode=mode))  # type: ignore[arg-type]
    return s, _reg(s)


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_speculative_block_is_never_written_to_nvme(
    tmp_path: Path, opened: list[Store | Conn], mode: str
) -> None:
    s, ns_id = _open(tmp_path, opened, mode)
    assert _save(s, ns_id, _k("spec"), spec=True)
    assert _save(s, ns_id, _k("real"))
    s.flush()
    assert (ns_id, _k("spec")) not in s._nv
    assert (ns_id, _k("real")) in s._nv
    st = s.stats()["speculative"]
    assert st["saved"] == 1 and st["ram_blocks"] == 1


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_speculative_save_takes_only_spare_ram(
    tmp_path: Path, opened: list[Store | Conn], mode: str
) -> None:
    s, ns_id = _open(tmp_path, opened, mode)
    for i in range(SLOTS - 1):
        assert _save(s, ns_id, _k(f"r{i}"))
    # one slot is free, but it is the share kept free: nothing is evicted for a guess
    assert not _save(s, ns_id, _k("spec"), spec=True)
    assert s.stats()["speculative"]["refused"] == 1
    assert s.stats()["evictions"] == 0


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_speculative_blocks_go_first_when_room_is_needed(
    tmp_path: Path, opened: list[Store | Conn], mode: str
) -> None:
    s, ns_id = _open(tmp_path, opened, mode)
    for i in range(4):
        assert _save(s, ns_id, _k(f"r{i}"))
    s.flush()  # the real blocks are on NVMe: evictable too
    for i in range(5):
        assert _save(s, ns_id, _k(f"s{i}"), spec=True)
    for i in range(4, 8):  # fill the pool, then go past it
        assert _save(s, ns_id, _k(f"r{i}"))
    for i in range(8):
        assert (ns_id, _k(f"r{i}")) in s._ram, f"r{i} was evicted before a speculative block"
    st = s.stats()
    assert st["speculative"]["dropped"] == 3
    assert st["losses"]["evicted_not_durable"] == 0  # a dropped guess is not a loss


def test_a_real_save_of_a_speculative_key_promotes_it(
    tmp_path: Path, opened: list[Store | Conn]
) -> None:
    s, ns_id = _open(tmp_path, opened, "fair")
    assert _save(s, ns_id, _k("w"), spec=True)
    assert not _save(s, ns_id, _k("w"))  # already stored: no second slot
    s.flush()
    assert (ns_id, _k("w")) in s._nv  # written once promoted
    st = s.stats()["speculative"]
    assert st["promoted"] == 1 and st["ram_blocks"] == 0


def test_the_spec_flag_goes_over_the_wire_and_is_left_out_when_false() -> None:
    blk = {"ns": b"\x01" * 32, "key": b"\x02" * 32, "parent": b"\x03" * 32, "depth": None}
    got = p.unpack_begin_saves(p.pack_begin_saves([{**blk, "spec": True}, blk]))
    assert got[0]["spec"] is True
    assert "spec" not in got[1]


def test_a_load_that_pins_a_speculative_block_counts_it(
    tmp_path: Path, opened: list[Store | Conn]
) -> None:
    s, ns_id = _open(tmp_path, opened, "fair")
    assert _save(s, ns_id, _k("w"), spec=True)
    assert _save(s, ns_id, _k("r"))
    h = s.begin_load(ns_id, [_k("w")])
    assert len(h.slots) == 1
    s.end_load(h.id)
    h = s.begin_load(ns_id, [_k("r")])
    s.end_load(h.id)
    assert s.stats()["speculative"]["loaded"] == 1


@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_speculative_block_a_lookup_matched_is_kept_until_its_load_comes(
    tmp_path: Path, opened: list[Store | Conn], mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The scheduler matches a request on a snapshot, then loads it a step later. Dropping
    the snapshot in between fails the load and vLLM recomputes the whole request."""
    import lmw_kv.store as store_mod

    now = [100.0]
    monkeypatch.setattr(store_mod, "_mono", lambda: now[0])
    s, ns_id = _open(tmp_path, opened, mode)
    for i in range(4):
        assert _save(s, ns_id, _k(f"r{i}"))
    s.flush()
    for i in range(5):
        assert _save(s, ns_id, _k(f"s{i}"), spec=True)
    assert s.lookup(ns_id, [_k("s0")]) == 1  # the oldest snapshot is matched
    for i in range(4, 7):
        assert _save(s, ns_id, _k(f"r{i}"))
    assert (ns_id, _k("s0")) in s._ram, "a matched snapshot went before unmatched ones"
    assert s.stats()["speculative"]["kept_matched"] >= 1
    now[0] += store_mod.SPEC_MATCH_HOLD_S + 1  # no load came: it is a guess again
    for i in range(7, 10):  # the snapshots left go, s0 last (it was moved behind the others)
        assert _save(s, ns_id, _k(f"r{i}"))
    assert (ns_id, _k("s0")) not in s._ram
    assert s.stats()["speculative"]["ram_blocks"] == 0


def test_a_speculative_block_is_never_an_lru_candidate_until_promoted(
    tmp_path: Path, opened: list[Store | Conn]
) -> None:
    """Only ``_spec_victim`` drops a snapshot: listed for LRU eviction, one with a stored
    block under it is never evictable and every scan walked past it."""
    s, ns_id = _open(tmp_path, opened, "fair")
    assert _save(s, ns_id, _k("w"), spec=True)
    listed = {pos for _, pos in s._cand_all}
    b = s._ram[(ns_id, _k("w"))]
    assert (b.model, b.pos) not in listed
    assert not _save(s, ns_id, _k("w"))  # a real save of the key promotes it
    assert (b.model, b.pos) in {pos for _, pos in s._cand_all}


def test_a_victim_search_looks_at_a_bounded_run_and_rotates(
    tmp_path: Path, opened: list[Store | Conn], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A snapshot that cannot go (a parent of a stored block) goes to the back, and one
    search looks at no more than ``SPEC_SCAN_MAX`` of them, so a later search reaches the
    leaf behind them."""
    import lmw_kv.store as store_mod

    monkeypatch.setattr(store_mod, "SPEC_SCAN_MAX", 2)
    s, ns_id = _open(tmp_path, opened, "fair")
    for i in range(3):  # three parents, each with a real child under it
        assert _save(s, ns_id, _k(f"p{i}"), spec=True)
        assert s.begin_save(ns_id, _k(f"c{i}"), _k(f"p{i}"), SCOPE, tenant=X, depth=1)
        s.commit_save(ns_id, _k(f"c{i}"))
    assert _save(s, ns_id, _k("leaf"), spec=True)
    with s._cond:
        assert s._spec_victim() is None  # p0, p1 looked at, moved back
        got = s._spec_victim()  # p2, then the leaf
    assert got is not None and got[0][0] == (ns_id, _k("leaf"))
