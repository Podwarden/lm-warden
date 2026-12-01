"""Sliding-window groups (Inkling on vLLM 0.34 nightlies): only the blocks covering a
group's window are kept, saved once at a prompt's end, without a chain depth, and a
lookup needs that window at the matched block. vLLM-free, like test_connector_logic."""

from __future__ import annotations

from typing import Any

from lmw_kv import connector_logic as cl
from lmw_kv.keys import namespace_id
from tests.unit.lmw_kv.test_connector_logic import CFG, SECRET, FakeClient

BS = 4
WGROUPS = [
    cl.GroupDesc(gid=0, kind="AttentionSpec", n_layers=8, page_bytes=100, is_state=False),
    # window of 8 tokens: with 4-token blocks, the window ending at block e is [e-2, e)
    cl.GroupDesc(
        gid=1,
        kind="AttentionSpec/w8k3of1",
        n_layers=8,
        page_bytes=100,
        is_state=False,
        window=True,
        window_tokens=8,
    ),
]
NS = cl.model_namespace(
    model_repo="org/model",
    revision="r1",
    tokenizer="org/model@r1",
    kv_dtype="auto/bfloat16",
    block_size=BS,
    groups=WGROUPS,
    tp=1,
    pp=1,
    engine_family="vllm-0.34.0",
)
MODEL_ID = namespace_id(NS)
IDS = {g.gid: namespace_id(cl.store_namespace(NS, g, 0)) for g in WGROUPS}
WIN = [(IDS[1], WGROUPS[1])]


def _keys(n_tokens: int) -> list[bytes]:
    return cl.block_keys_for(SECRET, b"", MODEL_ID, list(range(n_tokens)), BS)


def _put(fc: FakeClient, gid: int, keys: list[bytes]) -> None:
    fc.stored.update((IDS[gid], k) for k in keys)


def _sched(fc: Any) -> cl.SchedulerLogic:
    return cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, WGROUPS, IDS, BS)


def test_window_positions_cover_the_last_window_tokens() -> None:
    g = WGROUPS[1]
    assert list(cl.window_positions(g, 10, BS)) == [8, 9]
    assert list(cl.window_positions(g, 1, BS)) == [0]
    wide = cl.GroupDesc(
        gid=2, kind="w", n_layers=1, page_bytes=1, is_state=False, window_tokens=1024
    )
    assert list(cl.window_positions(wide, 142, 64)) == list(range(126, 142))


def test_a_match_needs_the_window_at_the_matched_block() -> None:
    fc = FakeClient()
    keys = _keys(48)  # 12 blocks
    _put(fc, 0, keys[:10])
    assert cl.matched_blocks(fc.lookup, [IDS[0]], [], keys, 16, WIN, BS) == 0
    _put(fc, 1, keys[8:10])  # the window ending at block 10
    assert cl.matched_blocks(fc.lookup, [IDS[0]], [], keys, 16, WIN, BS) == 10
    # a window with a hole is not a match there
    fc.stored.discard((IDS[1], keys[8]))
    assert cl.matched_blocks(fc.lookup, [IDS[0]], [], keys, 16, WIN, BS) == 0


def test_window_groups_save_only_their_window_at_the_prompt_end_without_depth() -> None:
    fc = FakeClient()
    s = _sched(fc)
    toks = list(range(40))  # 10 blocks
    s.match("r", toks, {}, 0)
    blocks = [list(range(100, 110)), [None] * 6 + [206, 207, 208, 209]]
    mid = s.build([("r", 0, 24)], lambda rid: blocks)  # not the prompt end yet
    assert {e.gid for e in mid.saves} == {0}
    end = s.build([("r", 24, 16)], lambda rid: blocks)
    win = [(e.block_id, e.depth) for e in end.saves if e.gid == 1]
    assert win == [(208, None), (209, None)]
    assert all(e.depth is not None for e in end.saves if e.gid == 0)


def test_a_load_skips_null_slots_outside_the_window_and_is_not_doomed() -> None:
    fc = FakeClient()
    s = _sched(fc)
    toks = list(range(41))  # at most 10 loadable blocks
    keys = _keys(41)
    _put(fc, 0, keys[:10])
    _put(fc, 1, keys[8:10])
    assert s.match("r", toks, {}, 0) == (40, True)
    blocks = [list(range(300, 311)), [None] * 8 + [408, 409, 410]]
    s.after_alloc("r", blocks, 40)
    job = s.build([], lambda rid: blocks).loads[0]
    assert job.doomed is False
    by_gid = {e.gid: e.block_ids for e in job.entries}
    assert by_gid[0] == list(range(300, 310))
    assert by_gid[1] == [408, 409]


def _async_sched(fc: Any, lookup: Any, max_s: float = 1.0) -> cl.SchedulerLogic:
    return cl.SchedulerLogic(
        fc, SECRET, CFG, MODEL_ID, WGROUPS, IDS, BS, async_lookup=lookup, async_max_s=max_s
    )


def test_async_lookup_answers_ask_again_then_the_match() -> None:
    import threading

    fc = FakeClient()
    keys = _keys(41)
    _put(fc, 0, keys[:10])
    _put(fc, 1, keys[8:10])
    gate = threading.Event()

    def slow(ns: bytes, ks: list[bytes]) -> int:
        gate.wait(5)
        return fc.lookup(ns, ks)

    s = _async_sched(fc, slow)
    toks = list(range(41))
    assert s.match("r", toks, {}, 0) == (None, False)
    assert s.match("r", toks, {}, 0) == (None, False)  # still running: ask again
    gate.set()
    for _ in range(100):  # the worker finishes promptly once released
        got = s.match("r", toks, {}, 0)
        if got != (None, False):
            break
        threading.Event().wait(0.01)
    assert got == (40, True)


def test_async_lookup_past_its_deadline_is_computed() -> None:
    import threading
    import time

    fc = FakeClient()
    keys = _keys(41)
    _put(fc, 0, keys[:10])
    _put(fc, 1, keys[8:10])
    gate = threading.Event()
    s = _async_sched(fc, lambda ns, ks: gate.wait(5) and 0, max_s=0.05)
    toks = list(range(41))
    assert s.match("r", toks, {}, 0) == (None, False)
    time.sleep(0.08)
    assert s.match("r", toks, {}, 0) == (0, False)
    gate.set()
