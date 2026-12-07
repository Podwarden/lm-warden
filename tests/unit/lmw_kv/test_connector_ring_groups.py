"""Ring-buffer groups (vLLM's ``CircularBufferManager``) take no part in the store.

Qwen4's QSA indexer keeps the raw keys of its open compression group in a ring of a few
tokens. The ring's capacity divides the block size, so at every block boundary the open
group is empty: a prefix restored to a block boundary needs nothing from it. Treated as
an attention prefix, its few live entries capped every match at a block or less.
"""

from __future__ import annotations

from lmw_kv import connector_logic as cl
from lmw_kv.keys import namespace_id
from tests.unit.lmw_kv.test_connector_logic import BS, CFG, MODEL_NS, SECRET, FakeClient, _keys

GROUPS = [
    cl.GroupDesc(gid=0, kind="MambaSpec", n_layers=8, page_bytes=100, is_state=True),
    cl.GroupDesc(gid=1, kind="FullAttentionSpec", n_layers=8, page_bytes=100, is_state=False),
    cl.GroupDesc(
        gid=2, kind="AttentionSpec/ring", n_layers=8, page_bytes=100, is_state=False, ring=True
    ),
]
MODEL_ID = namespace_id(MODEL_NS)
STORE_IDS = {g.gid: namespace_id(cl.store_namespace(MODEL_NS, g, 0)) for g in GROUPS}


def _sched(fc: FakeClient) -> cl.SchedulerLogic:
    return cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, GROUPS, STORE_IDS, BS)


def _store(fc: FakeClient, gid: int, keys: list[bytes]) -> None:
    fc.stored.update((STORE_IDS[gid], k) for k in keys)


def test_a_ring_group_does_not_cap_the_match() -> None:
    fc = FakeClient()
    s = _sched(fc)
    keys = _keys(21)
    _store(fc, 1, keys[:4])
    _store(fc, 0, [keys[3]])  # nothing stored for the ring
    assert s.match("r", list(range(21)), {}, 4) == (12, True)
    assert all(c[1] != STORE_IDS[2] for c in fc.calls if c[0] == "lookup")


def test_a_ring_group_is_never_saved() -> None:
    fc = FakeClient()
    s = _sched(fc)
    s.match("r", list(range(18)), {}, 0)
    blocks = [[None, None, 10, None, None], [20, 21, 22, 23, 24], [30, 31, 32, 33, 34]]
    plan = s.build([("r", 0, 12)], lambda rid: blocks)
    assert {e.gid for e in plan.saves} == {0, 1}


def test_a_ring_group_is_never_loaded() -> None:
    fc = FakeClient()
    s = _sched(fc)
    keys = _keys(21)
    _store(fc, 1, keys[:4])
    _store(fc, 0, [keys[3]])
    assert s.match("r", list(range(21)), {}, 4) == (12, True)
    blocks = [[None, None, None, 40, None, None], [50, 51, 52, 53, 54, 55], [None] * 6]
    s.after_alloc("r", blocks, 12)
    job = s.build([], lambda rid: blocks).loads[0]
    assert job.doomed is False  # the ring's null blocks do not doom the load
    assert {e.gid for e in job.entries} == {0, 1}


def test_ring_is_part_of_the_group_identity() -> None:
    plain = cl.GroupDesc(gid=2, kind="AttentionSpec", n_layers=8, page_bytes=100, is_state=False)
    assert namespace_id(cl.store_namespace(MODEL_NS, plain, 0)) != STORE_IDS[2]
