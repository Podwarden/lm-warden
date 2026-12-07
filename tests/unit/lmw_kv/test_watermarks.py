# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""Watermark eviction: past the high mark the store evicts in the background down to the low one."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import store as store_mod
from lmw_kv.fair import Policy, TenantPolicy
from lmw_kv.format import HEADER_LEN, record_size
from lmw_kv.scopes import model_tag  # noqa: E402
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    GROUPS,
    ROOT,
    SLOT,
    Conn,
    _cfg,
    _k,
    _ns,
    _open,
    _save,
    opened,  # noqa: F401  (fixture)
)

A, B = b"\xaa" * 16, b"\xbb" * 16
M1 = model_tag("org/model", "rev-1")


def _until(cond: Callable[[], bool], limit_s: float = 10.0) -> None:
    end = time.monotonic() + limit_s
    while not cond():
        assert time.monotonic() < end, "condition not met in time"
        time.sleep(0.01)


def _used(s: Store) -> int:
    assert s._pool is not None
    return s._pool.slots_total - s._pool.slots_free()


def _fill(s: Store, c: Conn, ns_id: bytes, n: int, prefix: str = "k") -> list[bytes]:
    keys = []
    for i in range(n):
        key = _k(f"{prefix}{i}")
        assert _save(s, c, ns_id, key, ROOT)
        keys.append(key)
    return keys


# ---- the policy document --------------------------------------------------------


def test_the_wire_defaults_leave_watermarks_off_and_a_high_mark_alone_gets_a_low_one() -> None:
    off = Policy.from_wire({})
    assert (off.ram_high_pct, off.ram_low_pct, off.nvme_high_pct, off.nvme_low_pct) == (100,) * 4
    p = Policy.from_wire({"ram_high_pct": 90, "nvme_high_pct": 95, "nvme_low_pct": 50})
    assert (p.ram_high_pct, p.ram_low_pct, p.nvme_high_pct, p.nvme_low_pct) == (90, 80, 95, 50)


@pytest.mark.parametrize(
    "doc",
    [
        {"ram_high_pct": 80, "ram_low_pct": 80},
        {"ram_high_pct": 70, "ram_low_pct": 90},
        {"ram_high_pct": 0},
        {"ram_high_pct": 101},
        {"nvme_high_pct": True},
        {"nvme_high_pct": "90"},
        {"nvme_high_pct": 90, "nvme_low_pct": 0},
    ],
)
def test_bad_watermarks_are_refused_whole(doc: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Policy.from_wire(doc)


# ---- RAM --------------------------------------------------------------------------


def test_ram_is_trimmed_to_the_low_mark_once_it_passes_the_high_one(
    tmp_path: Path, opened: list
) -> None:
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=20, nvme=False))
    s.set_policy(Policy(ram_high_pct=90, ram_low_pct=70))
    _fill(s, c, ns_id, 18)  # 18 of 20 is exactly 90%: not above it
    time.sleep(0.2)
    assert _used(s) == 18  # negative check: nothing evicted at the mark itself
    assert s.stats()["watermark"]["ram_passes"] == 0
    _fill(s, c, ns_id, 1, prefix="over")  # 19: past it
    _until(lambda: _used(s) <= 14)  # the low mark, 70% of 20
    st = s.stats()
    assert _used(s) == 14
    assert st["watermark"]["ram_evicted"] == 5 and st["evictions"] == 5
    assert st["watermark"]["ram_passes"] == 1


def test_the_oldest_blocks_go_first_and_the_newest_stay(tmp_path: Path, opened: list) -> None:
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=10, nvme=False))
    s.set_policy(Policy(ram_high_pct=80, ram_low_pct=50))
    keys = _fill(s, c, ns_id, 9)
    _until(lambda: _used(s) <= 5)
    assert s.lookup(ns_id, keys[:1]) == 0  # the oldest is gone
    assert s.lookup(ns_id, keys[-1:]) == 1  # the newest stays


def test_a_save_after_the_trim_finds_a_free_slot_without_evicting(
    tmp_path: Path, opened: list
) -> None:
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=10, nvme=False))
    s.set_policy(Policy(ram_high_pct=80, ram_low_pct=50))
    _fill(s, c, ns_id, 9)
    _until(lambda: _used(s) <= 5)
    before = s.stats()["evictions"]
    _fill(s, c, ns_id, 3, prefix="later")  # 5 + 3 = 8: still not past the high mark
    assert s.stats()["evictions"] == before


def test_off_by_default_the_pool_fills_to_the_brim(tmp_path: Path, opened: list) -> None:
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=10, nvme=False))
    _fill(s, c, ns_id, 10)
    time.sleep(0.2)
    assert _used(s) == 10 and s.stats()["evictions"] == 0
    assert s.stats()["watermark"]["ram_high_pct"] == 100


def test_pinned_blocks_are_never_trimmed(tmp_path: Path, opened: list) -> None:
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=10, nvme=False))
    keys = _fill(s, c, ns_id, 9)
    h = s.begin_load(ns_id, keys[:1])  # a load holds the oldest block
    assert len(h.slots) == 1
    s.set_policy(Policy(ram_high_pct=80, ram_low_pct=50))
    _fill(s, c, ns_id, 1, prefix="x")
    _until(lambda: _used(s) <= 5)
    assert s.lookup(ns_id, keys[:1]) == 1  # kept: it was pinned, the next ones went
    s.end_load(h.id)


def test_fair_order_dead_then_over_share_before_global_lru(tmp_path: Path, opened: list) -> None:
    """Under ``fair`` the background pass evicts the tenant that is over its share first."""
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=10, nvme=False))
    s.set_policy(Policy(mode="fair", ram_high_pct=80, ram_low_pct=70))
    ns_id = s.register_namespace(_ns(), GROUPS, owner="a", model=M1)  # shares need a model
    # B saves 2 blocks first (older), then A floods 7: A is over its share, B under it
    for name in ("b0", "b1"):
        assert s.begin_save(ns_id, _k(name), ROOT, b"", tenant=B) is not None
        s.commit_save(ns_id, _k(name))
    for i in range(7):
        assert s.begin_save(ns_id, _k(f"a{i}"), ROOT, b"", tenant=A) is not None
        s.commit_save(ns_id, _k(f"a{i}"))
    # 9 of 10 used: past 80%
    _until(lambda: _used(s) <= 7)
    time.sleep(0.2)
    assert _used(s) == 7  # exactly down to the low mark
    assert s.lookup(ns_id, [_k("b0")]) == 1 and s.lookup(ns_id, [_k("b1")]) == 1  # B untouched
    gone = sum(1 for i in range(7) if s.lookup(ns_id, [_k(f"a{i}")]) == 0)
    assert gone == 2  # both from the over-share tenant, oldest first
    assert [s.lookup(ns_id, [_k(f"a{i}")]) for i in (0, 1)] == [0, 0]


def test_a_policy_change_applies_to_the_next_allocation(tmp_path: Path, opened: list) -> None:
    s, ns_id, c = _open(opened, _cfg(tmp_path, slots=10, nvme=False))
    _fill(s, c, ns_id, 9)
    s.set_policy(Policy(ram_high_pct=80, ram_low_pct=50))
    _fill(s, c, ns_id, 1, prefix="n")  # the allocation sees the new mark
    _until(lambda: _used(s) <= 5)


def test_the_watermark_thread_stops_with_the_store(tmp_path: Path, opened: list) -> None:
    s, _ns, _c = _open(opened, _cfg(tmp_path, slots=4, nvme=False))
    t = s._wm_thread
    assert t.is_alive()
    s.close()
    assert not t.is_alive()


# ---- NVMe -------------------------------------------------------------------------


def _seg_cfg(tmp_path: Path, n_segments: int) -> Any:
    seg = sum(HEADER_LEN + record_size(g, n) for g, n in GROUPS.items())  # a segment per record
    return _cfg(tmp_path, cap=n_segments * seg), seg


def test_nvme_is_trimmed_in_the_background_past_the_high_mark(
    tmp_path: Path, opened: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", 1)  # a segment per block
    cfg, seg = _seg_cfg(tmp_path, 10)
    s, ns_id, c = _open(opened, cfg)
    s.set_policy(Policy(nvme_high_pct=80, nvme_low_pct=50))
    keys = []
    for i in range(7):  # 70%: under the high mark
        key = _k(f"n{i}")
        assert _save(s, c, ns_id, key, ROOT)
        keys.append(key)
        s.flush()
    time.sleep(0.2)
    assert s.stats()["nvme_used"] == 7 * seg
    assert s.stats()["watermark"]["nvme_passes"] == 0  # negative check: below the mark
    for i in range(2):  # 9 segments: 90%, past 80%
        key = _k(f"m{i}")
        assert _save(s, c, ns_id, key, ROOT)
        s.flush()
    _until(lambda: s.stats()["nvme_used"] <= 5 * seg)
    _until(lambda: s.stats()["watermark"]["nvme_freed_bytes"] >= 4 * seg)
    st = s.stats()
    assert st["nvme_used"] <= 5 * seg  # down to the low mark (50% of ten blocks)
    assert st["watermark"]["nvme_passes"] >= 1
    assert st["nvme_used"] < cfg.nvme_cap_bytes  # it never had to reclaim at the cap
    # the oldest blocks were reclaimed: the first key is gone from NVMe (RAM copy aside)
    c.close()
    s.close()
    opened.clear()
    s2, ns2, c2 = _open(opened, cfg)
    assert s2.lookup(ns2, keys[:1]) == 0
    assert s2.lookup(ns2, [_k("m1")]) == 1


def test_nvme_is_left_alone_with_watermarks_off(
    tmp_path: Path, opened: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", 1)
    cfg, seg = _seg_cfg(tmp_path, 10)
    s, ns_id, c = _open(opened, cfg)
    for i in range(9):
        assert _save(s, c, ns_id, _k(f"z{i}"), ROOT)
        s.flush()
    time.sleep(0.2)
    assert s.stats()["nvme_used"] == 9 * seg


def test_nvme_trim_respects_fair_order_over_share_goes_first(
    tmp_path: Path, opened: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", 1)
    cfg, seg = _seg_cfg(tmp_path, 10)
    s, ns_id, c = _open(opened, cfg)
    s.set_policy(Policy(mode="fair", nvme_high_pct=80, nvme_low_pct=70))
    ns_id = s.register_namespace(_ns(), GROUPS, owner="a", model=M1)
    # B's two blocks are the oldest, A saves the rest; A has the larger share of the disk
    for name, tenant in (("b0", B), ("b1", B)) + tuple((f"a{i}", A) for i in range(7)):
        offsets = s.begin_save(ns_id, _k(name), ROOT, b"", tenant=tenant)
        assert offsets is not None
        c.write(_k(name), offsets)
        s.commit_save(ns_id, _k(name))
        s.flush()
    _until(lambda: s.stats()["nvme_used"] <= 7 * seg)
    time.sleep(0.2)
    assert s.stats()["nvme_used"] > 5 * seg  # it stopped at the low mark, not below
    c.close()
    s.close()
    opened.clear()
    s2, ns2, _c2 = _open(opened, cfg)
    s2.set_policy(Policy(mode="fair"))
    s2.register_namespace(_ns(), GROUPS, owner="a", model=M1)
    # the tenant over its share lost blocks; the under-share one kept its oldest ones
    assert s2.lookup(ns2, [_k("b0")]) == 1 and s2.lookup(ns2, [_k("b1")]) == 1


def test_a_trim_that_can_free_nothing_does_not_spin(
    tmp_path: Path, opened: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", 1)
    cfg, seg = _seg_cfg(tmp_path, 10)
    s, ns_id, c = _open(opened, cfg)
    s.set_policy(Policy(nvme_high_pct=50, nvme_low_pct=20))
    monkeypatch.setattr(Store, "_reclaim_oldest_segment", lambda self: False)
    monkeypatch.setattr(Store, "_reclaim_dead_segment", lambda self: False)
    for i in range(7):
        _save(s, c, ns_id, _k(f"q{i}"), ROOT)
        s.flush()
    time.sleep(0.5)
    passes = s.stats()["watermark"]["nvme_passes"]
    assert 1 <= passes <= 3  # retried at most once a second, never in a tight loop


def test_tenant_policy_import_is_unused_but_kept_for_the_fair_mode() -> None:
    assert TenantPolicy().weight > 0
    assert SLOT > 0
