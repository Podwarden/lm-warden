"""State groups saved from vLLM's exact boundary-state hand-off.

Some vLLM builds keep Mamba / GDN states sparsely and relocate them inside the block
table, so the state at a block position cannot be read positionally. Those builds hand
the connector each retained boundary state with its exact block id
(``SchedulerOutput.kv_connector_block_state.boundary_state_offloads``). With that hand-off
the connector saves states only from it; without it, the positional rule stays.
"""

from __future__ import annotations

from lmw_kv.keys import root_key
from tests.unit.lmw_kv.test_connector_logic import MODEL_ID, SECRET, FakeClient, _keys, _sched

BLOCKS = [[None, None, 10, None, None], [20, 21, 22, 23, 24]]  # gid 0 state, gid 1 attention


def _admit(s, rid: str = "r", n: int = 18) -> None:
    assert s.match(rid, list(range(n)), {"lmw_scope": "aa"}, 0) == (0, False)


def _states(plan) -> set[tuple[int, int, bytes, bytes]]:
    return {(e.gid, e.block_id, e.key, e.parent) for e in plan.saves if e.gid == 0}


def test_a_handed_off_state_is_saved_at_its_block_and_boundary() -> None:
    s = _sched(FakeClient())
    _admit(s)
    keys = _keys(18, b"\xaa")
    # the whole prompt in one step that does not end on a block: the positional rule saves
    # no state, the hand-off names the state vLLM kept for the 16-token boundary
    plan = s.build([("r", 0, 18)], lambda rid: BLOCKS, {"r": [(0, 77, 16)]})
    assert _states(plan) == {(0, 77, keys[3], keys[2])}
    attn = [(e.gid, e.block_id) for e in plan.saves if e.gid == 1]
    assert attn == [(1, 20), (1, 21), (1, 22), (1, 23)]


def test_with_the_hand_off_no_state_is_read_positionally() -> None:
    s = _sched(FakeClient())
    _admit(s)
    # an aligned step end would save block 10 positionally; with the hand-off present
    # (here: nothing retained this step) the positional block is never trusted
    plan = s.build([("r", 0, 12)], lambda rid: BLOCKS, {})
    assert _states(plan) == set()
    assert [e.block_id for e in plan.saves] == [20, 21, 22]


def test_without_the_hand_off_the_positional_rule_is_unchanged() -> None:
    s = _sched(FakeClient())
    _admit(s)
    keys = _keys(18, b"\xaa")
    plan = s.build([("r", 0, 12)], lambda rid: BLOCKS)
    assert _states(plan) == {(0, 10, keys[2], keys[1])}


def test_a_hand_off_for_a_request_not_scheduled_this_step_is_saved() -> None:
    s = _sched(FakeClient())
    _admit(s)
    keys = _keys(18, b"\xaa")
    s.build([("r", 0, 18)], lambda rid: BLOCKS, {})
    plan = s.build([], lambda rid: BLOCKS, {"r": [(0, 78, 8)]})
    assert _states(plan) == {(0, 78, keys[1], keys[0])}


def test_unusable_hand_offs_are_skipped() -> None:
    s = _sched(FakeClient())
    _admit(s)
    offers = {
        "r": [
            (0, 5, 10),  # not on a block boundary: the store is block-keyed
            (0, 6, 24),  # past the prompt's whole blocks
            (0, 7, 0),  # no tokens
            (1, 8, 8),  # an attention group: saved from its own chain
            (9, 9, 8),  # a group this connector does not have
        ],
        "unknown": [(0, 11, 8)],  # a request the connector never admitted
    }
    plan = s.build([], lambda rid: BLOCKS, offers)
    assert plan.saves == []


def test_each_state_position_is_saved_once() -> None:
    s = _sched(FakeClient())
    _admit(s)
    first = s.build([("r", 0, 18)], lambda rid: BLOCKS, {"r": [(0, 77, 16)]})
    assert len(_states(first)) == 1
    again = s.build([("r", 18, 1)], lambda rid: BLOCKS, {"r": [(0, 77, 16), (0, 79, 16)]})
    assert _states(again) == set()


def test_a_bad_entry_fails_open_for_that_request_only() -> None:
    s = _sched(FakeClient())
    _admit(s, "r")
    _admit(s, "q")
    keys = _keys(18, b"\xaa")
    plan = s.build([], lambda rid: BLOCKS, {"r": [("x",)], "q": [(0, 70, 4)]})  # type: ignore[list-item]
    assert _states(plan) == {(0, 70, keys[0], root_key(SECRET, b"\xaa", MODEL_ID))}
