# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""NVMe-only blocks are promoted into RAM before a load asks for them (minor 7 ``prefetch``)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from lmw_kv import calib
from lmw_kv import connector_logic as cl
from lmw_kv.fair import Policy, TenantPolicy
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_daemon import running  # noqa: F401  (fixture)
from tests.unit.lmw_kv.test_load_or_compute import (
    ATTN_NS,
    BS,
    TierClient,
    _keys,
    _sched,
)
from tests.unit.lmw_kv.test_store import (
    GROUPS,
    SLOT,
    Conn,
    _cfg,
    _chain,
    _open,
    _save,
    opened,  # noqa: F401  (fixture)
)

A = b"\xaa" * 16


def _until(cond: Callable[[], bool], limit_s: float = 10.0) -> None:
    end = time.monotonic() + limit_s
    while not cond():
        assert time.monotonic() < end, "condition not met in time"
        time.sleep(0.01)


def _stored_on_nvme(
    tmp_path: Path, opened: list[Any], names: Sequence[str], slots: int = 8
) -> tuple[Store, bytes, Conn, list[bytes]]:
    """A store that holds ``names`` on NVMe only (a restart emptied its RAM)."""
    cfg = _cfg(tmp_path, slots=slots)
    s, ns_id, c = _open(opened, cfg)
    chain = _chain(names)
    for key, parent in chain:
        assert _save(s, c, ns_id, key, parent)
    s.flush()
    c.close()
    s.close()
    opened.clear()
    s2, ns2, c2 = _open(opened, cfg)
    assert ns2 == ns_id
    return s2, ns_id, c2, [k for k, _ in chain]


def test_a_prefetched_block_is_a_ram_hit_with_the_right_bytes(tmp_path: Path, opened: list) -> None:
    s, ns_id, c, keys = _stored_on_nvme(tmp_path, opened, ["a", "b", "c"])
    assert s.stats()["ram_used"] == 0
    assert s.lookup_tiers(ns_id, keys)[3] == 3  # three NVMe-only blocks
    assert s.prefetch(ns_id, keys) == 3
    _until(lambda: s.stats()["prefetch"]["promoted"] == 3)
    assert s.stats()["ram_used"] == 3 * SLOT
    assert s.lookup_tiers(ns_id, keys)[3] == 0  # none NVMe-only any more
    h = s.begin_load(ns_id, keys)
    assert len(h.slots) == 3
    assert h.nvme_blocks == 0  # all RAM hits: the promotion is not repeated
    for key, offsets in zip(keys, h.slots, strict=True):
        assert c.matches(key, offsets)  # decrypted and checked like any promotion
    s.end_load(h.id)


def test_a_prefetch_leaves_nothing_pinned_and_a_repeat_queues_nothing(
    tmp_path: Path, opened: list
) -> None:
    s, ns_id, _c, keys = _stored_on_nvme(tmp_path, opened, ["a", "b"])
    s.prefetch(ns_id, keys)
    _until(lambda: s.stats()["prefetch"]["promoted"] == 2)
    assert s.prefetch(ns_id, keys) == 0  # already in RAM
    assert all(b.pins == 0 for b in s._ram.values())  # noqa: SLF001


def test_a_load_that_arrives_during_a_prefetch_gets_the_block(tmp_path: Path, opened: list) -> None:
    s, ns_id, c, keys = _stored_on_nvme(tmp_path, opened, ["a", "b", "c", "d"])
    s.prefetch(ns_id, keys)
    h = s.begin_load(ns_id, keys)  # waits for a promotion in flight or takes its own
    assert len(h.slots) == 4
    for key, offsets in zip(keys, h.slots, strict=True):
        assert c.matches(key, offsets)
    s.end_load(h.id)
    _until(lambda: not s._prefetching)  # noqa: SLF001


def test_a_prefetch_never_evicts(tmp_path: Path, opened: list) -> None:
    s, ns_id, c, keys = _stored_on_nvme(tmp_path, opened, ["a", "b", "c", "d"], slots=4)
    # fill the pool with other blocks that are in RAM only (a different chain on a new ns
    # is not needed: pin every free slot with loads of the first two, then ask for the rest)
    h = s.begin_load(ns_id, keys[:2])
    assert len(h.slots) == 2
    s.end_load(h.id)
    free = s._pool.slots_free()  # noqa: SLF001
    before = s.stats()["evictions"]
    # two slots are free: the rest are promoted into them, a prefetch of more is refused
    other = _chain(["w", "x", "y", "z"])
    for key, parent in other[:2]:
        assert _save(s, c, ns_id, key, parent)  # RAM now full
    assert s._pool.slots_free() == 0  # noqa: SLF001
    assert free == 2
    s.prefetch(ns_id, keys[2:])
    _until(lambda: not s._prefetching)  # noqa: SLF001
    st = s.stats()
    assert st["evictions"] == before  # nothing was evicted for it
    assert st["prefetch"]["promoted"] == 0 and st["prefetch"]["refused_no_room"] >= 1
    assert s.lookup_tiers(ns_id, keys)[3] == 2  # c and d are still NVMe only


def test_a_prefetch_keeps_a_tenth_of_the_pool_free(tmp_path: Path, opened: list) -> None:
    names = [f"k{i}" for i in range(12)]
    s, ns_id, _c, keys = _stored_on_nvme(tmp_path, opened, names, slots=20)
    s.prefetch(ns_id, keys)
    _until(lambda: not s._prefetching)  # noqa: SLF001
    assert s._pool.slots_free() >= 2  # noqa: SLF001  (10% of 20)


def test_a_tenant_at_its_ram_cap_gets_no_prefetch(tmp_path: Path, opened: list) -> None:
    cfg = _cfg(tmp_path, slots=10)
    s, ns_id, c = _open(opened, cfg)
    chain = _chain(["a", "b", "c", "d", "e"])
    for key, parent in chain:
        offsets = s.begin_save(ns_id, key, parent, b"", tenant=A)
        assert offsets is not None
        c.write(key, offsets)
        s.commit_save(ns_id, key)
    s.flush()
    keys = [k for k, _ in chain]
    c.close()
    s.close()
    opened.clear()
    s2, ns2, _c2 = _open(opened, cfg)
    s2.set_policy(Policy(mode="fair", tenants={A: TenantPolicy(max_ram_pct=20)}))  # 2 of 10 slots
    s2.prefetch(ns2, keys, tenant=A)
    _until(lambda: not s2._prefetching)  # noqa: SLF001
    promoted = s2.stats()["prefetch"]["promoted"]
    assert promoted == 2  # up to its cap, never past it
    assert s2.lookup_tiers(ns2, keys)[3] == 3


def test_a_ram_only_or_unknown_namespace_is_ignored(tmp_path: Path, opened: list) -> None:
    s, ns_id, _c, keys = _stored_on_nvme(tmp_path, opened, ["a"])
    assert s.prefetch(b"\x01" * 32, keys) == 0
    assert s.prefetch(ns_id, []) == 0
    assert s.prefetch(ns_id, [b"\x07" * 32]) == 0  # not stored: nothing to promote


def test_a_damaged_record_is_dropped_not_served(tmp_path: Path, opened: list) -> None:
    cfg = _cfg(tmp_path)
    s, ns_id, c = _open(opened, cfg)
    chain = _chain(["a", "b"])
    for key, parent in chain:
        assert _save(s, c, ns_id, key, parent)
    s.flush()
    c.close()
    s.close()
    opened.clear()
    segs = sorted((cfg.nvme_dir or tmp_path).rglob("*.seg"))
    data = bytearray(segs[0].read_bytes())
    data[len(data) // 2] ^= 0xFF  # one flipped byte inside a record
    segs[0].write_bytes(bytes(data))
    s2, ns2, _c2 = _open(opened, cfg)
    keys = [k for k, _ in chain]
    s2.prefetch(ns2, keys)
    _until(lambda: not s2._prefetching)  # noqa: SLF001
    assert s2.stats()["ram_used"] <= 2 * SLOT
    h = s2.begin_load(ns2, keys)  # whatever was promoted is intact; the damaged one is a miss
    assert len(h.slots) < 2
    s2.end_load(h.id)


# ---- the connector asks for it ----------------------------------------------------


class PrefetchClient(TierClient):
    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.asked: list[tuple[bytes, list[bytes], bytes]] = []
        self.fail = False
        self.got = threading.Event()

    def prefetch(self, ns_id: bytes, keys: Sequence[bytes], *, tenant: bytes = b"") -> int | None:
        self.asked.append((ns_id, list(keys), tenant))
        self.got.set()
        return None if self.fail else len(keys)


def _setup_p(stored: int, ram: int) -> tuple[PrefetchClient, list[int], list[bytes]]:
    toks = list(range(stored * BS + 3))
    keys = _keys(len(toks))
    fc = PrefetchClient(ram=set(keys[:ram]))
    fc.stored.update((ATTN_NS, k) for k in keys[:stored])
    return fc, toks, keys


def test_the_scheduler_asks_for_the_nvme_part_even_when_it_skips_loading_it() -> None:
    fc, toks, keys = _setup_p(stored=3000, ram=1000)
    s = _sched(fc, policy="calibrated")
    assert s.match("r", toks, {}, 0) == (4000, True)  # the NVMe tail is skipped (slow disk)
    assert fc.got.wait(5)
    ns, asked, _tenant = fc.asked[0]
    assert ns == ATTN_NS
    assert asked == keys[1000:1512]  # past the RAM head, at most 512 blocks


def test_no_prefetch_when_everything_is_in_ram_or_it_is_switched_off(
    monkeypatch: Any,
) -> None:
    fc, toks, _ = _setup_p(stored=500, ram=500)
    _sched(fc, policy="calibrated").match("r", toks, {}, 0)
    time.sleep(0.1)
    assert fc.asked == []
    fc, toks, _ = _setup_p(stored=500, ram=0)
    _sched(fc, policy="always", prefetch=False).match("r", toks, {}, 0)
    monkeypatch.setenv("LMW_KV_PREFETCH", "0")
    _sched(fc, policy="always").match("r2", toks, {}, 0)
    time.sleep(0.1)
    assert fc.asked == []


def test_a_failed_prefetch_pauses_asking_and_never_fails_the_match() -> None:
    fc, toks, _ = _setup_p(stored=500, ram=0)
    fc.fail = True
    s = _sched(fc, policy="always")
    assert s.match("r", toks, {}, 0) == (2000, True)
    assert fc.got.wait(5)
    _until(lambda: s._prefetch_pause_until > 0)  # noqa: SLF001
    n = len(fc.asked)
    assert s.match("r2", toks, {}, 0) == (2000, True)
    time.sleep(0.2)
    assert len(fc.asked) == n  # paused


def test_an_old_client_without_prefetch_is_fine() -> None:
    fc = TierClient()
    s = _sched(fc, policy="calibrated")
    assert s._prefetch is False  # noqa: SLF001
    assert isinstance(cl.PREFETCH_MAX_BLOCKS, int) and calib is not None
    assert GROUPS  # the shared fixtures import cleanly


# ---- the wire ----------------------------------------------------------------------


def test_the_prefetch_op_over_the_socket(running: Any) -> None:
    from lmw_kv import protocol as p
    from tests.unit.lmw_kv.test_daemon import GROUPS as DG
    from tests.unit.lmw_kv.test_daemon import NS, ROOT, _k

    assert p.MINOR >= 7 and "prefetch" in p.OPS
    cl_ = running.client()
    ns_id = cl_.register_ns(NS, DG)
    assert ns_id is not None
    key = _k("a")
    offsets = cl_.begin_save(ns_id, key, ROOT, b"")
    assert offsets is not None
    cl_.commit_save(ns_id, key)
    running.store.flush()
    assert cl_.prefetch(ns_id, [key]) == 0  # in RAM already: nothing to queue
    assert cl_.prefetch(b"\x02" * 32, [key]) == 0  # unknown namespace
    assert running.store.stats()["prefetch"]["queued"] == 0


def test_a_daemon_that_does_not_know_the_op_is_a_failed_call(
    running: Any, monkeypatch: Any
) -> None:
    from lmw_kv import protocol as p

    monkeypatch.delitem(p.OPS, "prefetch")  # what a minor 6 daemon would say
    assert running.client().prefetch(b"\x02" * 32, [b"\x01" * 32]) is None


def test_a_request_asked_about_again_is_prefetched_once() -> None:
    fc, toks, _ = _setup_p(stored=3000, ram=1000)
    s = _sched(fc, policy="calibrated")
    s.match("r", toks, {}, 0)
    assert fc.got.wait(5)
    s._resolved.clear()  # noqa: SLF001  (past the reuse window: a fresh lookup)
    s.match("r", toks, {}, 0)  # vLLM asks again: it could not schedule it
    time.sleep(0.2)
    assert len(fc.asked) == 1
    s.finished("r")
    fc.got.clear()
    s.match("r", toks, {}, 0)  # a new request with the same id asks again
    assert fc.got.wait(5)
