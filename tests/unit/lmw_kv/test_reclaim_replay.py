"""A small replay of a multi-tenant chat workload against the real ``Store`` (the same idea as
``tools/kv_sim.py``, which replays recorded runs at full scale and is too slow for CI).

Several tenants each run a few growing chat sessions. A turn saves the prompt's new attention
blocks (a parent chain) and one anchor at the prompt's end (what a state or window group
saves), and a flood from one more tenant keeps the NVMe over its cap, so segments are
reclaimed all the time. What the replay checks is what the benchmark showed:

* a reclaim never takes a segment that still holds a live record because of its garbage (a
  segment is first in line for its dead bytes only once nothing live is left in it), and
* the chain of every session that is still going stays whole and matchable (the same
  ``matched_blocks`` the engine's connector uses) on its next turn.

``SEGMENT_BYTES`` is shrunk so one segment file holds exactly four blocks of ``GROUPS``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from lmw_kv import connector_logic as cl
from lmw_kv import store as store_mod
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    ROOT,
    SCOPE,
    Conn,
    opened,  # noqa: F401  (fixture)
)
from tests.unit.lmw_kv.test_store_fair_nvme import (
    SEG,
    _cfg,
    _Clock,
    _reg,
    _store,
)

TENANTS = [bytes([0x31 + i]) * 16 for i in range(3)]
FLOOD = b"\x0f" * 16
SESSIONS_PER_TENANT = 2
TURNS = 14
GROW = 3  # new prompt blocks per turn
SEGS = 130  # NVMe cap in segments: the flood overruns it, the sessions alone do not
FLOODN = 6  # flood prompts per round
START = 6  # blocks of a session's first prompt


@pytest.fixture(autouse=True)
def _small_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "SEGMENT_BYTES", SEG)


def _key(*parts: object) -> bytes:
    return hashlib.sha256("/".join(map(str, parts)).encode()).digest()


def _chain(session: str, n: int) -> list[bytes]:
    """The keys of a session's first ``n`` prompt blocks: a turn's chain is a prefix of the
    next turn's, as with real token ids."""
    return [_key(session, i) for i in range(n)]


def _save_blocks(s: Store, ns_id: bytes, keys: list[bytes], lo: int, tenant: bytes) -> None:
    for i in range(lo, len(keys)):
        parent = keys[i - 1] if i else ROOT
        if s.begin_save(ns_id, keys[i], parent, SCOPE, tenant=tenant, pos=keys[i]) is not None:
            s.commit_save(ns_id, keys[i])
    s.flush()


def _watch_reclaims(s: Store) -> list[tuple[int, float]]:
    """Every reclaim of a segment with live records whose score says "dead bytes" (no scope
    is retired here, so those bytes are garbage): the old rule's mistake. ``(live records,
    dead bytes)`` of each; the list must stay empty."""
    garbage_led: list[tuple[int, float]] = []
    real = s._apply_reclaim

    def apply(ns_id: bytes, seg: int, plan: object) -> None:
        live = len(s._seg_bytes.get((ns_id, seg), ()))
        dead = s._segment_score(ns_id, seg)[0]
        if live and dead:
            garbage_led.append((live, dead))
        real(ns_id, seg, plan)  # type: ignore[arg-type]

    s._apply_reclaim = apply  # type: ignore[method-assign]
    return garbage_led


def _matched(s: Store, attn: bytes, anchor: bytes, keys: list[bytes]) -> int:
    return cl.matched_blocks(
        lambda ns, ks: s.lookup(ns, ks),
        [attn],
        [anchor],
        keys,
        cl.STATE_PROBES,
        (),
        16,
        lookup_many=s.lookup_many,
    )


def test_returning_chains_stay_matchable_and_no_live_record_is_dropped_for_garbage(
    tmp_path: Path,
    opened: list[Store | Conn],  # noqa: F811
) -> None:
    clock = _Clock()
    s = _store(opened, _cfg(tmp_path, segs=SEGS, slots=64, clock=clock))
    attn = _reg(s, "attn")
    anchor = _reg(s, "anchor")
    garbage_led = _watch_reclaims(s)
    sessions = [
        (f"t{t}s{i}", tenant)
        for t, tenant in enumerate(TENANTS)
        for i in range(SESSIONS_PER_TENANT)
    ]
    lengths = dict.fromkeys((name for name, _ in sessions), 0)
    returned = 0
    flood_n = 0
    for turn in range(TURNS):
        for name, tenant in sessions:
            clock.now += 10
            keys = _chain(name, START + GROW * turn)
            if turn:  # a returning turn: everything the last turn saved is matchable
                got = _matched(s, attn, anchor, keys[: lengths[name]])
                assert (
                    got == lengths[name]
                ), f"{name} turn {turn}: {got} of {lengths[name]} {s.stats()['losses']} {s.stats()['reclaim']} {s.stats()['nvme_used']}"
                returned += 1
            _save_blocks(s, attn, keys, lengths[name], tenant)
            _save_blocks(s, anchor, keys[-1:], 0, tenant)  # the anchor at the prompt's end
            lengths[name] = len(keys)
        for _ in range(FLOODN):  # the flood: unrelated one-shot prompts of another tenant
            flood = [_key("flood", flood_n, i) for i in range(2)]
            flood_n += 1
            clock.now += 1
            _save_blocks(s, attn, flood, 0, FLOOD)
            _save_blocks(s, anchor, flood[-1:], 0, FLOOD)  # its anchor: the peer of its last block
    assert returned == len(sessions) * (TURNS - 1)
    st = s.stats()
    assert st["reclaim"]["reclaims"] > 20  # the cap was hit again and again
    assert garbage_led == []
    assert st["losses"]["reclaim_garbage_live_dropped"] == 0
    assert st["losses"]["evicted_not_durable"] == 0
    for name, _ in sessions:  # and after the last turn
        keys = _chain(name, lengths[name])
        assert _matched(s, attn, anchor, keys) == len(keys)
