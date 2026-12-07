# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""Per-chunk window storage (``LMW_KV_WINDOW_CHUNK_TOKENS``) and the always-on shadow counters.

A sliding-window group is stored once per prompt, at its end (the "anchor"). With per-chunk
storage its trailing window is also stored at every chunk boundary, so a later prompt that
shares only the first part of an earlier one can resume there. The shadow counters estimate,
with the feature off, how many tokens that would have bought.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import connector_logic as cl
from lmw_kv.keys import namespace_id
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_connector_logic import FakeClient
from tests.unit.lmw_kv.test_store import (
    Conn,
    _cfg,
    _ns,
    opened,  # noqa: F401  (fixture)
)

SECRET = bytes(range(32))
BS = 4
WIN_TOK = 8  # the window group keeps the last 2 blocks
CHUNK_TOK = 16  # a chunk is 4 blocks
GROUPS = [
    cl.GroupDesc(gid=0, kind="FullAttentionSpec", n_layers=4, page_bytes=100, is_state=False),
    cl.GroupDesc(
        gid=1,
        kind="SlidingWindowSpec",
        n_layers=4,
        page_bytes=100,
        is_state=False,
        window=True,
        window_tokens=WIN_TOK,
    ),
]
MODEL_NS = cl.model_namespace(
    model_repo="org/model",
    revision="r1",
    tokenizer="org/model@r1",
    kv_dtype="auto/bfloat16",
    block_size=BS,
    groups=GROUPS,
    tp=1,
    pp=1,
    engine_family="vllm-0.32.0",
)
MODEL_ID = namespace_id(MODEL_NS)
IDS = {g.gid: namespace_id(cl.store_namespace(MODEL_NS, g, 0)) for g in GROUPS}
CFG = cl.ConnectorConfig(socket="/x.sock", tiers="ram", min_tokens=8)
TENANT = b"\x07" * 16


class Client(FakeClient):
    """The fake with the batched lookup the connector uses on a real daemon, and a record of
    the shadow counts it is sent."""

    def __init__(self) -> None:
        super().__init__()
        self.shadow: list[tuple[Any, ...]] = []
        self.shadow_ok = True

    def lookup_many(self, queries: Sequence[tuple[bytes, Sequence[bytes]]]) -> list[int]:
        return [self.lookup(ns, list(ks)) for ns, ks in queries]

    def record_shadow(self, *args: Any) -> bool | None:
        self.shadow.append(args)
        return True if self.shadow_ok else None


def _sched(fc: Client, chunk: int = 0, shadow: int = CHUNK_TOK) -> cl.SchedulerLogic:
    return cl.SchedulerLogic(
        fc,
        SECRET,
        CFG,
        MODEL_ID,
        GROUPS,
        IDS,
        BS,
        window_chunk_tokens=chunk,
        shadow_chunk_tokens=shadow,
    )


def _blocks(nct: int, n_blocks: int) -> list[list[int | None]]:
    """What vLLM holds for a request that has computed ``nct`` tokens: every attention block;
    window blocks only where they still overlap the window (the rest are null)."""
    attn: list[int | None] = [1000 + j for j in range(n_blocks)]
    win: list[int | None] = [
        2000 + j if (j + 1) * BS > nct - WIN_TOK else None for j in range(n_blocks)
    ]
    return [attn, win]


def _prompt(shared: int, total: int, tail: int) -> list[int]:
    """``shared`` tokens of a common prefix, then ``total - shared`` tokens unique to ``tail``."""
    return list(range(shared)) + [100_000 * tail + i for i in range(total - shared)]


def _run(
    s: cl.SchedulerLogic, fc: Client, rid: str, toks: list[int], step: int
) -> list[cl.SaveEntry]:
    """Prefill ``toks`` in steps of ``step`` tokens, committing every save into ``fc``."""
    s.match(rid, toks, {"lmw_tenant": TENANT.hex()}, 0)
    saved: list[cl.SaveEntry] = []
    n_blocks = len(toks) // BS
    nct = 0
    while nct < len(toks):
        n = min(step, len(toks) - nct)
        plan = s.build([(rid, nct, n)], lambda _r, nct=nct, n=n: _blocks(nct, n_blocks))
        for e in plan.saves:
            fc.stored.add((IDS[e.gid], e.key))
        saved += plan.saves
        nct += n
    s.finished(rid)
    return saved


def _match(s: cl.SchedulerLogic, rid: str, toks: list[int]) -> int:
    got = s.match(rid, toks, {"lmw_tenant": TENANT.hex()}, 0)
    assert got[0] is not None
    return got[0]


def _wait_shadow(fc: Client, n: int = 1) -> None:
    end = time.monotonic() + 5
    while len(fc.shadow) < n and time.monotonic() < end:
        time.sleep(0.01)
    assert len(fc.shadow) >= n


# ---- the feature --------------------------------------------------------------------


def test_off_by_default_is_the_anchor_only_behaviour() -> None:
    fc = Client()
    s = _sched(fc)  # no chunk
    saved = _run(s, fc, "a", _prompt(64, 64, 1), step=16)
    win = sorted(e.block_id for e in saved if e.gid == 1)
    assert win == [2000 + 14, 2000 + 15]  # the last two blocks, once, at the prompt's end
    # a prompt that shares 40 of the 64 tokens finds the attention prefix but no anchor
    assert _match(s, "b", _prompt(40, 64, 2)) == 0


def test_a_match_resumes_part_way_through_a_prompt_with_the_feature_on() -> None:
    fc = Client()
    s = _sched(fc, chunk=CHUNK_TOK)
    saved = _run(s, fc, "a", _prompt(64, 64, 1), step=16)
    win = sorted({e.block_id - 2000 for e in saved if e.gid == 1})
    # the window ends at blocks 4, 8, 12 and 16: positions 2-3, 6-7, 10-11 and 14-15
    assert win == [2, 3, 6, 7, 10, 11, 14, 15]
    # 40 shared tokens = 10 whole blocks; the deepest boundary within them is block 8
    ext = _match(s, "b", _prompt(40, 64, 2))
    assert ext == 8 * BS
    # a request that shares everything still matches at the prompt's end, as before
    assert _match(s, "c", _prompt(64, 64, 1) + [7, 8, 9, 10]) == 16 * BS


def test_only_the_prompt_end_window_is_kept_for_good_the_boundaries_are_speculative() -> None:
    fc = Client()
    s = _sched(fc, chunk=CHUNK_TOK)
    saved = _run(s, fc, "a", _prompt(64, 64, 1), step=16)
    spec = sorted({e.block_id - 2000 for e in saved if e.gid == 1 and e.spec})
    kept = sorted({e.block_id - 2000 for e in saved if e.gid == 1 and not e.spec})
    assert spec == [2, 3, 6, 7, 10, 11]  # the chunk boundaries: spare RAM only, dropped first
    assert kept == [14, 15]  # the prompt's end: stored as before
    assert not any(e.spec for e in saved if e.gid == 0)  # attention blocks never are
    # with the feature off nothing is speculative
    fc2 = Client()
    assert not any(e.spec for e in _run(_sched(fc2), fc2, "a", _prompt(64, 64, 1), step=16))


def test_the_boundary_windows_are_found_beyond_the_consecutive_probes() -> None:
    fc = Client()
    s = _sched(fc, chunk=CHUNK_TOK)
    n_tok = 4 * BS * 400  # 400 chunks-worth of blocks: far past the 16 + 240 probes
    _run(s, fc, "a", _prompt(n_tok, n_tok, 1), step=n_tok)
    # share all but a few blocks of it: the anchor at the end is 5 blocks away
    ext = _match(s, "b", _prompt(n_tok - 5 * BS, n_tok, 2))
    assert ext == (n_tok // BS - 8) * BS  # the boundary at 4 blocks below, 395 -> 392
    # and with only the first 300 blocks shared the boundary is past the 256 probes
    ext = _match(s, "c", _prompt(300 * BS, n_tok, 3))
    assert ext == 300 * BS


def test_a_boundary_whose_window_is_incomplete_is_skipped() -> None:
    fc = Client()
    s = _sched(fc, chunk=CHUNK_TOK)
    toks = _prompt(64, 64, 1)
    s.match("a", toks, {}, 0)

    def blocks(_r: str) -> list[list[int | None]]:
        b = _blocks(0, 16)
        b[1][7] = None  # position 7 is gone: the boundary at block 8 has no whole window
        return b

    plan = s.build([("a", 0, 64)], blocks)
    win = sorted(e.block_id - 2000 for e in plan.saves if e.gid == 1)
    assert win == [2, 3, 10, 11, 14, 15]


def test_a_window_block_is_offered_once_when_chunks_are_shorter_than_the_window() -> None:
    fc = Client()
    s = _sched(fc, chunk=BS)  # a chunk of one block: windows of two blocks overlap
    saved = _run(s, fc, "a", _prompt(64, 64, 1), step=16)
    ids = [e.block_id for e in saved if e.gid == 1]
    assert len(ids) == len(set(ids))
    assert sorted(set(ids)) == [2000 + j for j in range(16)]  # every block ends up stored


def test_a_bad_value_for_the_chunk_is_off() -> None:
    assert cl.chunk_blocks_for(0, BS) == 0
    assert cl.chunk_blocks_for(-5, BS) == 0
    assert cl.chunk_blocks_for(1, BS) == 1
    assert cl.chunk_blocks_for(10, BS) == 3  # rounded up to whole blocks


def test_the_setting_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    fc = Client()
    monkeypatch.setenv(cl.WINDOW_CHUNK_ENV, str(CHUNK_TOK))
    s = cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, GROUPS, IDS, BS)
    saved = _run(s, fc, "a", _prompt(64, 64, 1), step=64)
    assert len({e.block_id for e in saved if e.gid == 1}) == 8
    monkeypatch.setenv(cl.WINDOW_CHUNK_ENV, "garbage")
    s = cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, GROUPS, IDS, BS)
    saved = _run(s, fc, "b", _prompt(64, 64, 2), step=64)
    assert len({e.block_id for e in saved if e.gid == 1}) == 2  # off


# ---- the shadow counters -------------------------------------------------------------


def test_shadow_counts_what_per_chunk_windows_would_have_matched() -> None:
    fc = Client()
    s = _sched(fc, shadow=CHUNK_TOK)  # feature off
    _run(s, fc, "a", _prompt(64, 64, 1), step=64)
    assert _match(s, "b", _prompt(40, 64, 2)) == 0  # attention matches 10 blocks, no anchor
    assert _match(s, "c", _prompt(64, 64, 1) + [1, 2, 3, 4]) == 64  # a full anchor match
    s._flush_shadow(force=True)
    _wait_shadow(fc)
    lookups, missed, matched, hypothetical, chunk, on = fc.shadow[0]
    # b: 10 attention blocks, boundary 8 -> 32 tokens would match against 0; c: 64 against 64.
    # The "a" lookup found nothing at all (0 against 0).
    assert (lookups, missed, matched, hypothetical, chunk, on) == (3, 1, 64, 96, CHUNK_TOK, False)


def test_shadow_counts_only_past_the_gpu_prefix() -> None:
    fc = Client()
    s = _sched(fc, shadow=CHUNK_TOK)
    _run(s, fc, "a", _prompt(64, 64, 1), step=64)
    s.match("b", _prompt(40, 64, 2), {}, 16)  # the GPU already holds 16 tokens
    s._flush_shadow(force=True)
    _wait_shadow(fc)
    _, missed, matched, hypothetical, _, _ = fc.shadow[-1][:6]
    assert (missed, matched, hypothetical) == (1, 0, 32 - 16)


def test_shadow_is_quiet_for_a_model_without_window_groups() -> None:
    fc = Client()
    only_attn = cl.SchedulerLogic(
        fc, SECRET, CFG, MODEL_ID, GROUPS[:1], {0: IDS[0]}, BS, shadow_chunk_tokens=CHUNK_TOK
    )
    only_attn.match("a", list(range(64)), {}, 0)
    only_attn._flush_shadow(force=True)
    time.sleep(0.05)
    assert fc.shadow == []


def test_shadow_with_the_feature_on_reports_nothing_missed() -> None:
    fc = Client()
    s = _sched(fc, chunk=CHUNK_TOK)
    _run(s, fc, "a", _prompt(64, 64, 1), step=64)
    assert _match(s, "b", _prompt(40, 64, 2)) == 32
    s._flush_shadow(force=True)
    _wait_shadow(fc)
    lookups, missed, matched, hypothetical, chunk, on = fc.shadow[0]
    assert missed == 0 and matched == hypothetical == 32 and on is True and chunk == CHUNK_TOK


def test_an_older_daemon_pauses_the_shadow_counts() -> None:
    fc = Client()
    fc.shadow_ok = False  # unknown_op
    s = _sched(fc)
    _run(s, fc, "a", _prompt(64, 64, 1), step=64)
    _match(s, "b", _prompt(40, 64, 2))
    s._flush_shadow(force=True)
    _wait_shadow(fc)
    time.sleep(0.05)
    assert s._shadow_pause_until > time.monotonic()
    _match(s, "c", _prompt(40, 64, 3))
    s._flush_shadow(force=True)
    time.sleep(0.05)
    assert len(fc.shadow) == 1  # not asked again


def test_the_counters_are_flushed_at_most_every_few_seconds() -> None:
    fc = Client()
    s = _sched(fc)
    _run(s, fc, "a", _prompt(64, 64, 1), step=64)
    for i in range(5):
        _match(s, f"b{i}", _prompt(40, 64, 10 + i))
    time.sleep(0.05)
    assert fc.shadow == []  # all inside one flush period


# ---- the store's side -----------------------------------------------------------------


def test_the_store_adds_the_counts_up_and_reports_what_was_missed(
    tmp_path: Path,
    opened: list[Any],
) -> None:
    store = Store(_cfg(tmp_path, slots=4, nvme=False))
    opened.append(store)
    assert store.stats()["shadow"]["resumable_tokens_missed"] == 0
    store.record_shadow(3, 1, 100, 164, 256, False)
    store.record_shadow(2, 0, 50, 50, 256, False)
    store.record_shadow(-4, -1, -9, -9, 512, True)  # negatives are ignored, the rest is kept
    sh = store.stats()["shadow"]
    assert sh == {
        "lookups": 5,
        "lookups_missed": 1,
        "matched_tokens": 150,
        "hypothetical_tokens": 214,
        "chunk_tokens": 512,
        "feature_on": True,
        "resumable_tokens_missed": 64,
    }


# ---- bytes ------------------------------------------------------------------------------


def _store_saves(
    tmp_path: Path, opened: list[Any], saves: Sequence[cl.SaveEntry]
) -> tuple[Store, int]:
    """Save ``saves`` into a real store (one namespace per group), return it and the
    bytes its tenant is charged in RAM."""
    store = Store(_cfg(tmp_path, slots=64, nvme=False))
    opened.append(store)
    groups = {"g": 1000}
    ids = {
        g.gid: store.register_namespace(_ns(groups=(f"g{g.gid}",)), {f"g{g.gid}": 1000})
        for g in GROUPS
    }
    conn = Conn(tmp_path / "ram.pool", {"g0": 1000, "g1": 1000})
    opened.append(conn)
    del groups
    n = 0
    for e in saves:
        offs = store.begin_save(
            ids[e.gid], e.key, e.parent, e.scope, tenant=e.tenant, depth=e.depth
        )
        if offs is None:
            continue
        conn.write(e.key, offs)
        store.commit_save(ids[e.gid], e.key)
        n += 1
    assert n == len(saves)
    return store, n


def test_the_extra_window_bytes_are_charged_to_the_tenant_and_counted(
    tmp_path: Path,
    opened: list[Any],
) -> None:
    off_dir, on_dir = tmp_path / "off", tmp_path / "on"
    off_dir.mkdir()
    on_dir.mkdir()
    toks = _prompt(64, 64, 1)
    fc = Client()
    off = _run(_sched(fc), fc, "a", toks, step=16)
    fc = Client()
    on = _run(_sched(fc, chunk=CHUNK_TOK), fc, "a", toks, step=16)
    assert len(on) - len(off) == 6  # 8 window blocks against the anchor's 2
    s_off, _ = _store_saves(off_dir, opened, off)
    s_on, _ = _store_saves(on_dir, opened, on)
    slot = s_on._pool.slot_bytes  # type: ignore[union-attr]
    a, b = s_off.stats(), s_on.stats()
    charged = lambda st: st["by_tenant"][TENANT.hex()]["ram_bytes"]  # noqa: E731
    assert charged(b) - charged(a) == 6 * slot
    assert b["ram_used"] - a["ram_used"] == 6 * slot
    assert b["blocks"] - a["blocks"] == 6
