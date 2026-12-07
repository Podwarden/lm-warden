# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""Keep-warm pins (protocol minor 9, ``Store.pin``): a conversation's blocks are held for a
while. Pins expire, are bounded by a global cap, by each tenant's weighted part and hard cap,
and never stop the tiers from making room for others."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from lmw_kv import store as store_mod
from lmw_kv.fair import Policy, TenantPolicy, pin_floor, pin_limit
from lmw_kv.format import HEADER_LEN
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_daemon import running  # noqa: F401  (fixture)
from tests.unit.lmw_kv.test_store import (
    BLOCK_ON_DISK,
    SCOPE,
    SLOT,
    Conn,
    _cfg,
    _k,
    _open,
    opened,  # noqa: F401  (fixture)
)
from tests.unit.lmw_kv.test_store_fair_nvme import (
    ROOT,
    X,
    Y,
    _Clock,
    _w,
)
from tests.unit.lmw_kv.test_store_fair_nvme import _cfg as _nv_cfg
from tests.unit.lmw_kv.test_store_fair_nvme import _reg as _nv_reg
from tests.unit.lmw_kv.test_store_fair_nvme import _store as _nv_store

A, B = b"\x0a" * 16, b"\x0b" * 16


def _policy(**kw: Any) -> Policy:
    return Policy(mode=kw.pop("mode", "fair"), pin_max_pct=kw.pop("pct", 50), **kw)


def _tenants(**weights: tuple[bytes, int, int | None]) -> Any:
    return MappingProxyType(
        {t: TenantPolicy(weight=w, max_ram_pct=cap) for t, w, cap in weights.values()}
    )


def _ram(
    tmp_path: Path, opened: list[Any], slots: int, policy: Policy, clock: _Clock | None = None
) -> tuple[Store, bytes, Conn]:
    cfg = _cfg(tmp_path, slots=slots, nvme=False)
    if clock is not None:
        cfg.clock = clock
    s, ns, c = _open(opened, cfg)
    s.set_policy(policy)
    return s, ns, c


def _put(s: Store, c: Conn, ns: bytes, name: str, tenant: bytes = b"") -> bytes:
    key = _k(name)
    offs = s.begin_save(ns, key, ROOT, SCOPE, tenant=tenant)
    assert offs is not None
    c.write(key, offs)
    s.commit_save(ns, key)
    return key


def _stored(s: Store, ns: bytes, keys: list[bytes]) -> int:
    return s.lookup(ns, keys)


# ---- the policy -----------------------------------------------------------------------


def test_pins_are_off_until_the_policy_allows_them(tmp_path: Path, opened: list[Any]) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, Policy())
    k = _put(s, c, ns, "a")
    got = s.pin(ns, [k], tenant=A, ttl_s=60)
    assert got["pinned"] == 0 and got["refused"] == 1
    assert s.stats()["pins"]["refused_off"] == 1 and s.stats()["pins"]["max_pct"] == 0


def test_the_policy_document_takes_the_pin_fields_and_checks_them() -> None:
    p = Policy.from_wire({"pin_max_pct": 20, "pin_max_ttl_s": 600})
    assert (p.pin_max_pct, p.pin_max_ttl_s) == (20, 600.0)
    assert Policy.from_wire({}).pin_max_pct == 0
    for bad in ({"pin_max_pct": 51}, {"pin_max_pct": -1}, {"pin_max_pct": True},
                {"pin_max_pct": 1.5}, {"pin_max_ttl_s": 0}, {"pin_max_ttl_s": "x"}):  # fmt: skip
        with pytest.raises(ValueError):
            Policy.from_wire(bad)


# ---- RAM ------------------------------------------------------------------------------


def test_a_pinned_block_is_not_evicted_and_an_unpinned_one_is(
    tmp_path: Path, opened: list[Any]
) -> None:
    s, ns, c = _ram(tmp_path, opened, 4, _policy(mode="lru", pct=50))
    keep = _put(s, c, ns, "keep", A)
    got = s.pin(ns, [keep], tenant=A, ttl_s=60)
    assert got["pinned"] == 1 and got["ram"] == 1 and got["ram_bytes"] == SLOT
    for i in range(10):  # churn far past the pool
        _put(s, c, ns, f"x{i}", B)
    assert _stored(s, ns, [keep]) == 1  # the oldest by far, and still there
    assert s.stats()["evictions"] > 0


def test_a_pin_expires_and_the_block_is_evictable_again(tmp_path: Path, opened: list[Any]) -> None:
    clock = _Clock()
    s, ns, c = _ram(tmp_path, opened, 4, _policy(mode="lru"), clock)
    k = _put(s, c, ns, "k", A)
    s.pin(ns, [k], tenant=A, ttl_s=100)
    clock.now += 99
    assert s.stats()["pins"]["ram_blocks"] == 1
    clock.now += 2  # past the expiry
    st = s.stats()["pins"]
    assert st["ram_blocks"] == 0 and st["ram_bytes"] == 0 and st["expired"] == 1
    with s._cond:
        assert s._ram[(ns, k)].pins == 0
    for i in range(10):
        _put(s, c, ns, f"x{i}", B)
    assert _stored(s, ns, [k]) == 0


def test_the_background_sweep_releases_due_pins_without_a_call(
    tmp_path: Path, opened: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    monkeypatch.setattr(store_mod, "PIN_SWEEP_S", 0.0)
    clock = _Clock()
    s, ns, c = _ram(tmp_path, opened, 4, _policy(mode="lru"), clock)
    k = _put(s, c, ns, "k", A)
    s.pin(ns, [k], tenant=A, ttl_s=10)
    clock.now += 11
    end = time.monotonic() + 5
    while time.monotonic() < end:
        with s._cond:
            if s._ram[(ns, k)].pins == 0:
                break
        time.sleep(0.02)
    with s._cond:
        assert s._ram[(ns, k)].pins == 0


def test_ttl_is_clamped_extended_never_shortened_and_zero_releases(
    tmp_path: Path, opened: list[Any]
) -> None:
    clock = _Clock()
    s, ns, c = _ram(tmp_path, opened, 4, _policy(mode="lru", pin_max_ttl_s=300.0), clock)
    k = _put(s, c, ns, "k", A)
    s.pin(ns, [k], tenant=A, ttl_s=10**6)
    pin = s._pinbook.get("ram", (ns, k))
    assert pin is not None and pin.expiry == clock.now + 300  # clamped
    s.pin(ns, [k], tenant=A, ttl_s=10)  # asking for less does not shorten it
    assert s._pinbook.get("ram", (ns, k)).expiry == clock.now + 300  # type: ignore[union-attr]
    assert s.stats()["pins"]["extended"] == 1 and s.stats()["pins"]["ram_blocks"] == 1
    got = s.pin(ns, [k], tenant=A, ttl_s=0)
    assert got["released"] == 1 and s.stats()["pins"]["ram_blocks"] == 0
    with s._cond:
        assert s._ram[(ns, k)].pins == 0


def test_the_global_cap_refuses_pins_past_it_and_the_rest_stays_evictable(
    tmp_path: Path, opened: list[Any]
) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, _policy(mode="lru", pct=25))  # 2 of 8 slots
    keys = [_put(s, c, ns, f"k{i}", A) for i in range(4)]
    got = s.pin(ns, keys, tenant=A, ttl_s=60)
    assert got["pinned"] == 2 and got["refused"] == 2  # the walk stops at the first refusal
    assert s.stats()["pins"]["refused_global"] == 1
    for i in range(20):
        _put(s, c, ns, f"y{i}", B)  # the pool never runs out of evictable slots
    assert _stored(s, ns, keys[:1]) == 1 and _stored(s, ns, keys[2:3]) == 0


def test_a_tenant_holding_pins_keeps_its_equal_part_against_a_second_one(
    tmp_path: Path, opened: list[Any]
) -> None:
    pol = _policy(pct=50, tenants=_tenants(a=(A, 1, None), b=(B, 1, None)))  # 4 of 8 slots
    s, ns, c = _ram(tmp_path, opened, 8, pol)
    a_keys = [_put(s, c, ns, f"a{i}", A) for i in range(4)]
    b_keys = [_put(s, c, ns, f"b{i}", B) for i in range(4)]
    assert s.pin(ns, b_keys[:2], tenant=B, ttl_s=60)["pinned"] == 2  # B holds pins now
    got = s.pin(ns, a_keys, tenant=A, ttl_s=60)
    assert got["pinned"] == 2 and got["refused"] == 2  # an equal part of the budget, not more
    st = s.stats()["pins"]
    assert st["refused_tenant"] + st["refused_global"] == 1 and st["ram_bytes"] == 4 * SLOT


def test_the_budget_is_split_among_the_tenants_that_hold_pins_not_every_key() -> None:
    cap = 1000
    pol = _policy(
        pct=40,
        tenants=_tenants(
            a=(A, 3, None),
            b=(B, 1, 5),
            **{f"k{i}": (bytes([i + 32]) * 16, 1, None) for i in range(1, 46)},
        ),
    )  # 47 keys exist; fmt: skip
    assert (
        pin_limit(pol, "ram", cap, A) == 400
    )  # alone: the whole budget, 46 idle keys cost it nothing
    assert pin_limit(pol, "ram", cap, A, {B: 50}) == 300  # 400 * 3/4 with B holding pins
    assert pin_limit(pol, "ram", cap, B, {A: 10}) == 50  # 100 by weight, 5% of the tier by its cap
    assert pin_limit(pol, "ram", cap, b"\x09" * 16, {A: 1}) == 400 * 6 // 9  # default weight 6
    assert pin_limit(Policy(), "ram", cap, A) == 0 and pin_limit(pol, "ram", 0, A) == 0


def test_the_floor_is_what_a_tenant_may_always_pin_and_never_more_than_a_quarter() -> None:
    cap = 10_000
    pol = _policy(pct=40, tenants=_tenants(a=(A, 1, None), b=(B, 100, None)), pin_floor_bytes=900)
    assert pol.pin_floor_bytes == 900 and pin_floor(pol, cap) == 900  # budget 4000: quarter 1000
    # B is 100 times heavier and holds pins: A still has its floor
    assert pin_limit(pol, "ram", cap, A, {B: 3000}) == 900
    big = _policy(pct=40, pin_floor_bytes=10**9)
    assert pin_floor(big, cap) == 1000  # clamped to a quarter of the budget
    cap_pct = _policy(pct=40, tenants=_tenants(a=(A, 1, 5)), pin_floor_bytes=900)
    assert pin_limit(cap_pct, "ram", cap, A) == 500  # its own hard cap still wins


def _slots(n: int) -> int:
    return n * SLOT


def test_one_active_tenant_among_46_pins_a_whole_chain_under_default_style_settings(
    tmp_path: Path, opened: list[Any]
) -> None:
    """46 keys exist, one is active: it is not held to 1/46 of the budget."""
    others = {f"k{i}": (bytes([i + 32]) * 16, 6, None) for i in range(1, 46)}
    pol = _policy(
        mode="fair", pct=50, tenants=_tenants(a=(A, 6, None), **others), pin_floor_bytes=2 * SLOT
    )
    s, ns, c = _ram(tmp_path, opened, 16, pol)  # 8 slots of budget
    keys = _chain_put(s, c, ns, [f"b{i}" for i in range(6)], A)
    got = s.pin(ns, keys, tenant=A, ttl_s=60)
    assert got["pinned"] == 6 and got["refused"] == 0 and "needed_bytes" not in got
    assert s.stats()["pins"]["ram_bytes"] == 6 * SLOT <= _slots(8)


def test_two_active_tenants_get_fair_parts_and_the_global_cap_holds(
    tmp_path: Path, opened: list[Any]
) -> None:
    pol = _policy(mode="fair", pct=50, tenants=_tenants(a=(A, 6, None), b=(B, 6, None)))
    s, ns, c = _ram(tmp_path, opened, 16, pol)  # budget: 8 slots
    a_keys = _chain_put(s, c, ns, [f"a{i}" for i in range(8)], A)
    b_keys = _chain_put(s, c, ns, [f"b{i}" for i in range(8)], B)
    assert s.pin(ns, a_keys[:4], tenant=A, ttl_s=60)["pinned"] == 4  # A holds, B has not asked
    got = s.pin(ns, b_keys, tenant=B, ttl_s=60)
    assert (
        got["pinned"] == 4 and got["refused_reason"] == "global"
    )  # B: its half, the rest of the budget
    more = s.pin(ns, a_keys[4:], tenant=A, ttl_s=60)
    assert more["pinned"] == 0 and more["refused"] == 4  # A is at its half, with both holding
    pins = s.stats()["pins"]
    assert pins["ram_bytes"] == _slots(8) == pins["ram_limit_bytes"]  # never above the budget


def test_a_newcomer_gets_its_floor_even_when_one_tenant_pinned_everything_it_could(
    tmp_path: Path, opened: list[Any]
) -> None:
    pol = _policy(
        mode="fair",
        pct=50,
        tenants=_tenants(a=(A, 6, None), b=(B, 6, None)),
        pin_floor_bytes=2 * SLOT,
    )
    s, ns, c = _ram(tmp_path, opened, 16, pol)  # budget 8 slots, floor 2
    a_keys = _chain_put(s, c, ns, [f"a{i}" for i in range(8)], A)
    b_keys = _chain_put(s, c, ns, [f"b{i}" for i in range(4)], B)
    got = s.pin(ns, a_keys, tenant=A, ttl_s=60)
    assert got["pinned"] == 6 and got["refused_reason"] == "global"  # 2 slots stay free for others
    assert s.pin(ns, b_keys, tenant=B, ttl_s=60)["pinned"] == 2  # B's floor
    assert s.stats()["pins"]["ram_bytes"] <= _slots(8)


def test_a_cut_short_pin_says_how_many_bytes_the_rest_needed(
    tmp_path: Path, opened: list[Any]
) -> None:
    s, ns, c = _ram(tmp_path, opened, 16, _policy(mode="lru", pct=25))  # budget 4 slots
    keys = _chain_put(s, c, ns, [f"k{i}" for i in range(7)], A)
    got = s.pin(ns, keys, tenant=A, ttl_s=60)
    assert got["pinned"] == 4 and got["refused"] == 3
    assert got["needed_bytes"] == 3 * SLOT  # the three blocks from the refused one on
    assert got["ram_limit_bytes"] == 4 * SLOT


def test_a_tenants_hard_cap_refuses_a_pin_that_would_pass_it(
    tmp_path: Path, opened: list[Any]
) -> None:
    pol = _policy(pct=50, tenants=_tenants(a=(A, 1, 25)))  # 25% of 8 slots = 2
    s, ns, c = _ram(tmp_path, opened, 8, _policy())  # saved before the cap is set
    keys = [_put(s, c, ns, f"k{i}", A) for i in range(4)]
    s.set_policy(pol)
    got = s.pin(ns, keys, tenant=A, ttl_s=60)
    assert got["pinned"] == 2 and s.stats()["pins"]["refused_tenant"] == 1


def test_pinning_takes_over_the_charge_as_a_load_does(tmp_path: Path, opened: list[Any]) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, _policy())
    k = _put(s, c, ns, "k", A)
    assert s.stats()["by_tenant"][A.hex()]["ram_bytes"] == SLOT
    s.pin(ns, [k], tenant=B, ttl_s=60)
    by = s.stats()["by_tenant"]
    assert by[B.hex()]["ram_bytes"] == SLOT and by.get(A.hex(), {}).get("ram_bytes", 0) == 0


def test_a_missing_block_stops_the_walk_and_is_counted(tmp_path: Path, opened: list[Any]) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, _policy())
    k1, k2 = _put(s, c, ns, "k1", A), _put(s, c, ns, "k2", A)
    got = s.pin(ns, [k1, _k("never"), k2], tenant=A, ttl_s=60)
    assert got["pinned"] == 1 and got["missing"] == 2
    assert s.pin(b"\x00" * 32, [k1], tenant=A, ttl_s=60)["missing"] == 1  # unknown namespace


def test_a_block_gone_by_another_path_leaves_no_stale_pin(
    tmp_path: Path, opened: list[Any]
) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, _policy())
    k = _put(s, c, ns, "k", A)
    s.pin(ns, [k], tenant=A, ttl_s=60)
    with s._cond:  # a path that ignores pins (an owner released, a scope retired)
        b = s._ram.pop((ns, k))
        s._pinbook.get("ram", (ns, k)).block = b  # type: ignore[union-attr]
    st = s.stats()["pins"]
    assert st["ram_blocks"] == 0 and st["stale"] == 1


# ---- NVMe -----------------------------------------------------------------------------

SEG = HEADER_LEN + 4 * BLOCK_ON_DISK


@pytest.fixture
def _small_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", SEG)


def _fill(s: Store, ns: bytes, name: str) -> list[bytes]:
    keys = [_k(f"{name}{i}") for i in range(4)]
    for key in keys:
        _w(s, ns, key, X)
    return keys


def _on_nvme(s: Store, ns: bytes, keys: list[bytes]) -> int:
    with s._cond:
        return sum((ns, k) in s._nv for k in keys)


def _restart(
    tmp_path: Path, opened: list[Any], s: Store, pct: int = 50, mode: str = "lru"
) -> tuple[Store, bytes]:
    """Close ``s`` and open its files again: RAM is empty, every block is NVMe-only. The
    segment files get ages in the order they were written (the first is the oldest)."""
    import os
    import time

    cfg = _nv_cfg(tmp_path, segs=8)
    s.close()
    files = sorted(cfg.nvme_dir.rglob("*.seg"), key=lambda p: p.name)  # type: ignore[union-attr]
    for i, f in enumerate(files):
        t = time.time() - 1000 + i * 100
        os.utime(f, (t, t))
    opened.remove(s)
    s2 = _nv_store(opened, cfg, _policy(mode=mode, pct=pct))
    return s2, _nv_reg(s2)


@pytest.mark.usefixtures("_small_segments")
@pytest.mark.parametrize("mode", ["lru", "fair"])
def test_a_pinned_segment_is_reclaimed_after_every_unpinned_one(
    tmp_path: Path, opened: list[Any], mode: str
) -> None:
    s = _nv_store(opened, _nv_cfg(tmp_path, segs=8), _policy(mode=mode))
    ns = _nv_reg(s)
    a, b, c = _fill(s, ns, "a"), _fill(s, ns, "b"), _fill(s, ns, "c")
    s, ns = _restart(tmp_path, opened, s, mode=mode)
    assert s.pin(ns, a[:1], tenant=X, ttl_s=600)["nvme"] == 1  # the oldest segment
    freed, _ = s.reclaim_nvme(SEG)
    assert freed >= SEG
    assert _on_nvme(s, ns, b) == 0 and _on_nvme(s, ns, a) == 4  # b went first, not the oldest
    assert _on_nvme(s, ns, c) == 4


@pytest.mark.usefixtures("_small_segments")
def test_an_expired_nvme_pin_no_longer_protects_its_segment(
    tmp_path: Path, opened: list[Any]
) -> None:
    clock = _Clock()
    cfg = _nv_cfg(tmp_path, segs=8, clock=clock)
    s = _nv_store(opened, cfg, _policy(mode="lru"))
    ns = _nv_reg(s)
    a, b = _fill(s, ns, "a"), _fill(s, ns, "b")
    s.close()
    opened.remove(s)
    s = _nv_store(opened, cfg, _policy(mode="lru"))
    ns = _nv_reg(s)
    s.pin(ns, a[:1], tenant=X, ttl_s=60)
    clock.now += 61
    s.stats()  # the sweep
    assert not s._pin_segs
    freed, _ = s.reclaim_nvme(SEG)
    assert freed >= SEG and _on_nvme(s, ns, a) == 0 and _on_nvme(s, ns, b) == 4


@pytest.mark.usefixtures("_small_segments")
def test_pins_never_stop_a_reclaim_when_nothing_else_is_left(
    tmp_path: Path, opened: list[Any]
) -> None:
    s = _nv_store(opened, _nv_cfg(tmp_path, segs=8), _policy(mode="lru", pct=50))
    ns = _nv_reg(s)
    a = _fill(s, ns, "a")
    s, ns = _restart(tmp_path, opened, s)
    assert s.pin(ns, a, tenant=X, ttl_s=600)["pinned"] == 4
    freed, _ = s.reclaim_nvme(SEG)
    assert freed >= SEG and _on_nvme(s, ns, a) == 0  # it went: pins are a preference there
    assert s.stats()["pins"]["nvme_blocks"] == 0  # the sweep forgot the records that are gone
    assert not s._pin_segs


@pytest.mark.usefixtures("_small_segments")
def test_an_nvme_only_block_is_pinned_on_disk_and_counted_to_the_tenant(
    tmp_path: Path, opened: list[Any]
) -> None:
    cfg = _nv_cfg(tmp_path, segs=8)
    s = _nv_store(opened, cfg, _policy(mode="lru", pct=50))
    ns = _nv_reg(s)
    keys = _fill(s, ns, "a")
    s.close()
    opened.remove(s)
    s2 = _nv_store(opened, cfg, _policy(mode="lru", pct=50))  # a restart: RAM is empty
    ns2 = _nv_reg(s2)
    got = s2.pin(ns2, keys, tenant=Y, ttl_s=60)
    assert got["nvme"] == 4 and got["ram"] == 0
    st = s2.stats()
    assert st["pins"]["nvme_bytes"] == 4 * BLOCK_ON_DISK
    assert st["by_tenant"][Y.hex()]["nvme_bytes"] == 4 * BLOCK_ON_DISK  # last user pays
    assert any(v > 0 for v in s2._pin_segs.values())
    s2.pin(ns2, keys, tenant=Y, ttl_s=0)
    assert not s2._pin_segs and s2.stats()["pins"]["nvme_blocks"] == 0


@pytest.mark.usefixtures("_small_segments")
def test_preload_promotes_nvme_only_blocks_into_ram(tmp_path: Path, opened: list[Any]) -> None:
    import time

    cfg = _nv_cfg(tmp_path, segs=8)
    s = _nv_store(opened, cfg, _policy(mode="lru", pct=50))
    ns = _nv_reg(s)
    keys = _fill(s, ns, "a")
    s.close()
    opened.remove(s)
    s2 = _nv_store(opened, cfg, _policy(mode="lru", pct=50))
    ns2 = _nv_reg(s2)
    got = s2.pin(ns2, keys, tenant=Y, ttl_s=60, preload=True)
    assert got["preload_queued"] == 4
    end = time.monotonic() + 10
    while time.monotonic() < end and s2.stats()["prefetch"]["promoted"] < 4:
        time.sleep(0.02)
    assert s2.lookup_tiers(ns2, keys)[3] == 0  # none is NVMe-only any more
    assert SLOT  # (the promoted blocks are plain RAM blocks, evictable like any)


# ---- the wire ---------------------------------------------------------------------------


def test_the_pin_op_over_the_socket(running: Any) -> None:
    from lmw_kv import protocol as p
    from tests.unit.lmw_kv.test_daemon import GROUPS as DG
    from tests.unit.lmw_kv.test_daemon import NS
    from tests.unit.lmw_kv.test_daemon import ROOT as DROOT

    assert p.MINOR >= 9 and "pin" in p.OPS
    c = running.client()
    ns = c.register_ns(NS, DG)
    assert ns is not None
    key = _k("a")
    assert c.begin_save(ns, key, DROOT, b"") is not None
    c.commit_save(ns, key)
    running.store.flush()
    off = c.pin(ns, [key], 60, tenant=A)
    assert off is not None and off["refused"] == 1 and off["pinned"] == 0  # pins are off
    running.store.set_policy(_policy(mode="lru", pct=50))
    got = c.pin(ns, [key], 60, tenant=A)
    assert got is not None and got["pinned"] == 1 and got["ram"] == 1
    assert running.store.stats()["pins"]["ram_blocks"] == 1
    again = c.pin(ns, [key], 0, tenant=A)
    assert again is not None and again["released"] == 1
    assert running.store.stats()["pins"]["ram_blocks"] == 0


def test_the_pin_op_checks_its_fields(running: Any) -> None:
    from tests.unit.lmw_kv.test_protocol_minor1 import _Raw

    raw = _Raw(running.sock)
    base = {"op": "pin", "id": 1, "ns": "00" * 32, "keys": [], "ttl_s": 5}
    assert raw.ask(base)["ok"] is True
    for bad in ({"ttl_s": -1}, {"ttl_s": "x"}, {"ttl_s": 10**9}, {"keys": "zz"},
                {"tenant": "01"}, {"preload": "yes"}):  # fmt: skip
        r = raw.ask({**base, **bad})
        assert r["ok"] is False and r["error"].startswith("bad_request"), bad


def test_a_daemon_that_does_not_know_the_pin_op_is_a_failed_call(
    running: Any, monkeypatch: Any
) -> None:
    from lmw_kv import protocol as p

    monkeypatch.delitem(p.OPS, "pin")
    assert running.client().pin(b"\x02" * 32, [b"\x01" * 32], 60) is None


# ---- positions and sessions ---------------------------------------------------------------


def _chain_put(s: Store, c: Conn, ns: bytes, names: list[str], tenant: bytes = b"") -> list[bytes]:
    keys, parent = [], ROOT
    for n in names:
        key = _k(n)
        offs = s.begin_save(ns, key, parent, SCOPE, tenant=tenant)
        assert offs is not None
        c.write(key, offs)
        s.commit_save(ns, key)
        keys.append(key)
        parent = key
    return keys


def test_pinning_a_block_pins_the_same_position_in_the_other_groups(
    tmp_path: Path, opened: list[Any]
) -> None:
    cfg = _nv_cfg(tmp_path, segs=4)
    s = _nv_store(opened, cfg, _policy(mode="lru", pct=50))
    one, two = _nv_reg(s, "r1"), _nv_reg(s, "r2")  # two group namespaces of one model
    for ns in (one, two):
        _w(s, ns, _k("a"), X)
    got = s.pin(one, [_k("a")], tenant=X, ttl_s=60)
    assert got["pinned"] == 1  # the block asked for, counted once
    st = s.stats()["pins"]
    assert st["ram_blocks"] == 2  # both members of the position are held
    assert s._pinbook.get("ram", (two, _k("a"))) is not None
    s.pin(one, [_k("a")], tenant=X, ttl_s=0)
    assert s.stats()["pins"]["ram_blocks"] == 1  # only the named block is released


def test_a_session_is_pinned_from_its_noted_tip_back_to_the_first_block(
    tmp_path: Path, opened: list[Any]
) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, _policy(mode="lru", pct=50))
    keys = _chain_put(s, c, ns, ["a", "b", "c", "d"], A)
    tag = b"\x55" * 16
    s.note_session(tag, A, ns, [keys[1], keys[3]])
    got = s.pin_session(tag, b"", tenant=A, ttl_s=60)
    assert got["session_known"] is True and got["pinned"] == 4 and got["chain_blocks"] == 4
    assert s.stats()["pins"]["ram_blocks"] == 4
    # an unknown tag, and another tenant's use of this one, learn nothing and pin nothing
    assert s.pin_session(b"\x66" * 16, b"", tenant=A, ttl_s=60)["session_known"] is False
    other = s.pin_session(tag, b"", tenant=B, ttl_s=60)
    assert other["session_known"] is False and other["pinned"] == 0
    assert s.stats()["pins"]["ram_bytes"] == 4 * SLOT


def test_a_session_falls_back_to_a_shallower_tip_when_the_deepest_is_gone(
    tmp_path: Path, opened: list[Any]
) -> None:
    s, ns, c = _ram(tmp_path, opened, 8, _policy(mode="lru", pct=50))
    keys = _chain_put(s, c, ns, ["a", "b", "c", "d"], A)
    tag = b"\x55" * 16
    s.note_session(tag, A, ns, [keys[1], keys[3]])
    with s._cond:  # the tail went, as eviction takes leaves first
        for k in keys[2:]:
            s._remove((ns, k), s._ram[(ns, k)])
    got = s.pin_session(tag, b"", tenant=A, ttl_s=60)
    assert got["chain_blocks"] == 2 and got["pinned"] == 2
    gone = _chain_put(s, c, ns, ["z"], A)
    s.note_session(b"\x77" * 16, A, ns, [gone[0]])
    with s._cond:
        s._remove((ns, gone[0]), s._ram[(ns, gone[0])])
    assert s.pin_session(b"\x77" * 16, b"", tenant=A, ttl_s=60)["pinned"] == 0


def test_noted_sessions_are_bounded(
    tmp_path: Path, opened: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store_mod, "SESSIONS_MAX", 3)
    s, ns, _c = _ram(tmp_path, opened, 4, _policy())
    for i in range(5):
        s.note_session(bytes([i + 32]) * 16, A, ns, [_k("a")])
    assert list(s._sessions) == [bytes([i + 32]) * 16 for i in (2, 3, 4)]


def test_session_pins_over_the_socket(running: Any) -> None:
    from lmw_kv import protocol as p
    from lmw_kv.scopes import session_tag
    from tests.unit.lmw_kv.test_daemon import GROUPS as DG
    from tests.unit.lmw_kv.test_daemon import NS
    from tests.unit.lmw_kv.test_daemon import ROOT as DROOT

    assert "note_session" in p.OPS
    c = running.client()
    ns = c.register_ns(NS, DG)
    assert ns is not None
    keys, parent = [], DROOT
    for n in ("a", "b", "c"):
        key = _k(n)
        assert c.begin_save(ns, key, parent, b"", tenant=A) is not None
        c.commit_save(ns, key)
        keys.append(key)
        parent = key
    running.store.flush()
    running.store.set_policy(_policy(mode="lru", pct=50))
    tag = session_tag(A, "session-0001")
    assert c.pin(ns, [], 60, tenant=A, session=tag)["session_known"] is False  # type: ignore[index]
    assert c.note_session(tag, A, ns, [keys[-1]]) is True
    got = c.pin(ns, [], 60, tenant=A, session=tag)
    assert got is not None and got["pinned"] == 3 and got["session_known"] is True
    assert session_tag(B, "session-0001") != tag  # bound to the tenant


def test_a_small_pool_gives_small_limits_and_the_refusal_says_so(
    tmp_path: Path, opened: list[Any]
) -> None:
    """A pool shrunk after a restart: the limit is a share of the pool as it is now, and a
    reply that pinned nothing names the limit and its size instead of just refusing."""
    s, ns, c = _ram(tmp_path, opened, 4, _policy(mode="lru", pct=10))  # 10% of 4 slots < 1 slot
    k = _put(s, c, ns, "k", A)
    got = s.pin(ns, [k], tenant=A, ttl_s=60)
    assert got["pinned"] == 0 and got["refused"] == 1 and got["refused_reason"] == "global"
    assert (
        0 < got["ram_limit_bytes"] < SLOT
        and got["tenant_ram_limit_bytes"] == got["ram_limit_bytes"]
    )
    s.set_policy(_policy(mode="lru", pct=50))  # the same pool, a larger share: it fits
    got = s.pin(ns, [k], tenant=A, ttl_s=60)
    assert got["pinned"] == 1 and got["ram_limit_bytes"] == 2 * SLOT
