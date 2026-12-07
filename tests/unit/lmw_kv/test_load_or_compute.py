"""Load or recompute: the decision, the scheduler's use of it, and minor 6 back-compat."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import pytest

from lmw_kv import calib
from lmw_kv import connector_logic as cl
from lmw_kv.client import Client
from tests.unit.lmw_kv import test_daemon
from tests.unit.lmw_kv.test_connector_logic import (
    BS,
    CFG,
    GROUPS,
    MODEL_ID,
    SECRET,
    STORE_IDS,
    FakeClient,
)
from tests.unit.lmw_kv.test_daemon import NS, Running, _k

running = test_daemon.running  # the daemon fixture

ATTN = [GROUPS[1]]  # attention only: any prefix length is loadable
ATTN_NS = STORE_IDS[1]

# seconds = a + b * tokens, all fitted; recompute d = 3e-4. RAM loads win above ~250 tokens,
# this (slow) NVMe never.
LINES = {
    "ram": calib.Line(0.05, 5e-5, 50, True),
    "nvme": calib.Line(0.9, 3.7e-4, 50, True),
    "compute": calib.Line(0.05, 3e-4, 50, True),
}
FAST_NVME = {**LINES, "nvme": calib.Line(0.3, 1e-4, 50, True)}  # wins above 1.5k tokens


# ---- the decision ---------------------------------------------------------------


def _d(lines: Any, n: int, lead: int | None, nvme: int | None, computed: int = 0, floor: int = 0):
    return cl.decide_load(lines, BS, computed, n, lead, nvme, floor)


def test_all_in_ram_and_big_enough_loads_everything() -> None:
    d = _d(LINES, 1000, 1000, 0)  # 4000 tokens: 0.25 s to load, 1.2 s to compute
    assert (d.blocks, d.loaded_ram, d.loaded_nvme, d.skipped) == (1000, 4000, 0, 0)


def test_a_ram_prefix_loads_and_the_nvme_tail_is_recomputed() -> None:
    d = _d(LINES, 10_000, 3_000, 7_000)  # 12k in RAM, 28k only on NVMe (loses at any size)
    assert d.partial and d.blocks == 3_000
    assert (d.loaded_ram, d.loaded_nvme, d.skipped_ram, d.skipped_nvme) == (12_000, 0, 0, 28_000)
    assert "skipped NVMe 28000" in d.why


def test_a_fast_nvme_tail_is_loaded_too() -> None:
    d = _d(FAST_NVME, 10_000, 3_000, 7_000)
    assert not d.partial and d.blocks == 10_000
    assert (d.loaded_ram, d.loaded_nvme, d.skipped) == (12_000, 28_000, 0)


def test_all_nvme_that_loses_loads_nothing() -> None:
    d = _d(LINES, 500, 0, 500)  # 2k tokens: 1.64 s to load, 0.6 s to compute
    assert d.blocks == 0 and (d.loaded_ram, d.loaded_nvme) == (0, 0)
    assert d.skipped_nvme == 2000 and "recompute cheaper" in d.why


def test_the_gpu_prefix_is_not_a_candidate() -> None:
    d = _d(LINES, 1000, 1000, 0, computed=3996)  # one block past the GPU's: not worth a call
    assert d.blocks == 999 and (d.loaded_ram, d.skipped_ram) == (0, 4)
    d = _d(LINES, 500, 0, 500, computed=2000)  # everything stored is on the GPU already
    assert d.blocks == 500 and d.skipped == 0


def test_nothing_past_the_gpu_prefix_loads_nothing() -> None:
    d = _d(LINES, 100, 100, 0, computed=400)
    assert d.blocks == 100 and d.skipped == 0 and d.loaded_ram == 0


def test_a_small_ram_load_is_not_worth_its_call() -> None:
    assert _d(LINES, 100, 100, 0).blocks == 100  # 400 tokens: 0.07 vs 0.12 s, a (small) win
    d = _d(LINES, 100, 100, 0, floor=1000)
    assert d.blocks == 0 and "floor" in d.why and d.skipped_ram == 400


def test_unknown_tiers_load_everything_as_before() -> None:
    d = _d(LINES, 500, None, None)
    assert d.blocks == 500 and d.loaded_ram == 2000 and not d.partial and d.skipped == 0


def test_a_ram_head_that_does_not_pay_alone_can_still_pay_with_its_tail() -> None:
    cheap_nvme = {**LINES, "nvme": calib.Line(0.0, 1e-4, 50, True)}  # no setup cost
    d = _d(cheap_nvme, 3000, 10, 2990)
    assert d.blocks == 3000  # 40 RAM tokens are not worth a call, the whole prefix is


def test_recompute_wins_when_loads_are_slower_than_the_gpu() -> None:
    slow = {**LINES, "ram": calib.Line(0.05, 5e-4, 50, True)}
    d = _d(slow, 1000, 1000, 0)
    assert d.blocks == 0 and d.skipped_ram == 4000


# ---- the scheduler ----------------------------------------------------------------


class TierClient(FakeClient):
    """A daemon that speaks minor 6: ``ram`` is the set of stored keys held in RAM."""

    def __init__(self, ram: set[bytes] | None = None, *, tiers: bool = True, lines: Any = LINES):
        super().__init__()
        self.ram = ram if ram is not None else set()
        self.tiers, self.lines = tiers, lines
        self.decisions: list[tuple[Any, ...]] = []

    def lookup_many(self, queries: Sequence[tuple[bytes, Sequence[bytes]]]) -> calib.TieredCounts:
        out = calib.TieredCounts()
        rows: list[list[int]] = []
        for ns, keys in queries:
            n = lead = in_ram = 0
            run = True
            for k in keys:
                if (ns, k) not in self.stored:
                    break
                if k in self.ram:
                    in_ram += 1
                    lead += run
                else:
                    run = False
                n += 1
            out.append(n)
            rows.append([lead, in_ram, n - in_ram, in_ram * 100, (n - in_ram) * 100])
        if self.tiers:
            out.tiers, out.lines = rows, self.lines
        return out

    def record_decision(self, *args: Any) -> None:
        self.decisions.append(args)


def _keys(n_tokens: int) -> list[bytes]:
    return cl.block_keys_for(SECRET, b"", MODEL_ID, list(range(n_tokens)), BS)


def _sched(fc: Any, **kw: Any) -> cl.SchedulerLogic:
    return cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, ATTN, STORE_IDS, BS, **kw)


def _setup(stored_blocks: int, ram_blocks: int, **kw: Any) -> tuple[TierClient, list[int]]:
    toks = list(range(stored_blocks * BS + 3))  # whole blocks + 3, vLLM computes the last tokens
    keys = _keys(len(toks))
    fc = TierClient(ram=set(keys[:ram_blocks]), **kw)
    fc.stored.update((ATTN_NS, k) for k in keys[:stored_blocks])
    return fc, toks


def test_the_scheduler_loads_the_ram_head_and_skips_the_nvme_tail() -> None:
    fc, toks = _setup(stored_blocks=3000, ram_blocks=1000)  # 4k tokens in RAM, 8k on NVMe
    s = _sched(fc, policy="calibrated")
    assert s.match("r", toks, {}, 0) == (4000, True)
    assert fc.decisions == [
        (4000, 0, 0, 8000, "loaded RAM 4000, skipped NVMe 8000: recompute cheaper")
    ]
    # asking again (a step that could not schedule it) does not count it twice
    assert s.match("r", toks, {}, 0) == (4000, True)
    assert len(fc.decisions) == 1
    # and the blocks it loads are planned like any load (the stored 3000 stay "saved")
    s.after_alloc("r", [[], list(range(1, 3004))], 4000)
    job = s.build([], lambda rid: None).loads[0]
    assert not job.doomed and job.tokens == 4000
    assert s._reqs["r"].saved_upto == 3000  # noqa: SLF001


def test_all_skipped_returns_zero_external_tokens() -> None:
    fc, toks = _setup(stored_blocks=500, ram_blocks=0)  # 2k tokens, all NVMe
    s = _sched(fc, policy="calibrated")
    assert s.match("r", toks, {}, 0) == (0, False)
    assert fc.decisions[0][:4] == (0, 0, 0, 2000)
    s.after_alloc("r", [[], []], 0)  # vLLM allocates nothing external
    assert s.build([], lambda rid: None).loads == []


def test_the_always_policy_loads_the_whole_stored_prefix() -> None:
    fc, toks = _setup(stored_blocks=500, ram_blocks=0)
    assert _sched(fc, policy="always").match("r", toks, {}, 0) == (2000, True)
    assert fc.decisions == []
    fc, toks = _setup(stored_blocks=3000, ram_blocks=1000)
    assert _sched(fc, policy="always").match("r", toks, {}, 0) == (12000, True)


def test_the_policy_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    fc, toks = _setup(stored_blocks=500, ram_blocks=0)
    monkeypatch.setenv("LMW_KV_LOAD_POLICY", "always")
    assert _sched(fc).match("r", toks, {}, 0) == (2000, True)
    monkeypatch.setenv("LMW_KV_LOAD_POLICY", "calibrated")
    assert _sched(fc).match("r", toks, {}, 0) == (0, False)
    monkeypatch.delenv("LMW_KV_LOAD_POLICY")
    assert _sched(fc).match("r", toks, {}, 0) == (0, False)  # the default is calibrated
    monkeypatch.setenv("LMW_KV_LOAD_POLICY", "bogus")
    assert _sched(fc)._policy == "calibrated"  # noqa: SLF001


def test_an_old_daemon_reply_means_the_current_behaviour() -> None:
    fc, toks = _setup(stored_blocks=500, ram_blocks=0, tiers=False)  # no tiers, no cost
    assert _sched(fc, policy="calibrated").match("r", toks, {}, 0) == (2000, True)
    assert fc.decisions == []


def test_a_reply_with_tiers_but_no_cost_uses_the_load_favouring_defaults() -> None:
    fc, toks = _setup(stored_blocks=500, ram_blocks=0, lines=None)  # 2k tokens on NVMe
    assert _sched(fc, policy="calibrated").match("r", toks, {}, 0) == (2000, True)  # unfitted: load
    fc, toks = _setup(stored_blocks=100, ram_blocks=0, lines=None)  # 400 tokens: tiny
    assert _sched(fc, policy="calibrated").match("r", toks, {}, 0) == (0, False)


def test_an_unfitted_line_skips_only_tiny_loads_and_a_fitted_one_follows_the_data() -> None:
    unfitted = {k: calib.Line(a, b, 0, False) for k, (a, b) in calib.DEFAULTS.items()}
    assert _d(unfitted, 1500, 0, 1500).blocks == 1500  # 6k NVMe tokens: load
    assert _d(unfitted, 200, 0, 200).blocks == 0  # 800 tokens: under the 1k floor, 0.68 s vs 0.22 s
    assert _d(unfitted, 100, 0, 100).blocks == 0
    fitted = {**unfitted, "nvme": calib.Line(0.9, 3.7e-4, 50, True)}  # 8+ real, slow samples
    assert _d(fitted, 1500, 0, 1500).blocks == 0  # the data says recompute
    assert _d(unfitted, 11_136, 0, 11_136).blocks == 11_136  # the 44.5k NVMe prod case


def test_a_failed_load_is_not_a_calibration_sample() -> None:
    jobs = [cl.LoadJob(f"r{i}", f"t{i}", 4000, [], False) for i in range(3)]
    q = iter([*jobs, None])
    recorded: list[str] = []
    finished: list[tuple[str, bool]] = []

    class Tracker:
        def finish(self, rid: str, ok: bool) -> None:
            finished.append((rid, ok))

    def run(job: cl.LoadJob, ctx: Any) -> list[int] | None:
        if job.req_id == "r1":
            return None  # "load failed (incomplete); vLLM recomputes it"
        if job.req_id == "r2":
            raise TimeoutError("begin_load: timed out")
        return [0]

    class Jobs:
        def get(self) -> cl.LoadJob | None:
            return next(q)

    cl.serve_loads(
        Jobs(), Tracker(), lambda: None, run,  # type: ignore[arg-type]
        lambda job, nvme, s: recorded.append(job.req_id), lambda exc: None,
    )  # fmt: skip
    assert recorded == ["r0"]  # only the load that completed
    assert finished == [("r0", True), ("r1", False), ("r2", False)]


def test_the_floor_is_configurable() -> None:
    fc, toks = _setup(stored_blocks=100, ram_blocks=100)  # 400 tokens in RAM: a small win
    assert _sched(fc, policy="calibrated").match("r", toks, {}, 0) == (400, True)
    assert _sched(fc, policy="calibrated", min_load_tokens=1000).match("r2", toks, {}, 0) == (
        0,
        False,
    )


def test_a_failing_decision_loads_everything(monkeypatch: pytest.MonkeyPatch) -> None:
    fc, toks = _setup(stored_blocks=500, ram_blocks=0)

    def boom(*a: Any, **k: Any) -> None:
        raise RuntimeError("model broke")

    monkeypatch.setattr(cl, "decide_load", boom)
    assert _sched(fc, policy="calibrated").match("r", toks, {}, 0) == (2000, True)


def test_the_async_lookup_path_decides_too() -> None:
    fc, toks = _setup(stored_blocks=3000, ram_blocks=1000)
    s2 = cl.SchedulerLogic(
        fc, SECRET, CFG, MODEL_ID, ATTN, STORE_IDS, BS, async_lookup=fc.lookup, policy="calibrated"
    )
    assert s2.match("r", toks, {}, 0) == (None, False)
    for _ in range(100):
        got = s2.match("r", toks, {}, 0)
        if got[0] is not None:
            break
        time.sleep(0.01)
    assert got == (4000, True)


def test_a_hybrid_model_loads_a_partial_prefix_only_where_state_is_whole() -> None:
    state_ns, attn_ns = STORE_IDS[0], STORE_IDS[1]
    toks = list(range(3000 * BS + 3))
    keys = _keys(len(toks))
    fc = TierClient(ram=set(keys[:1000]))
    fc.stored.update((attn_ns, k) for k in keys[:3000])
    fc.stored.update({(state_ns, keys[2999])})  # a snapshot at the end only
    s = cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, GROUPS, STORE_IDS, BS, policy="calibrated")
    # the full prefix is loadable, but the RAM head ends where there is no snapshot
    got = s.match("r", toks, {}, 0)
    assert got == (0, False)
    assert "no state snapshot" in fc.decisions[0][4]
    fc.stored.add((state_ns, keys[999]))  # now the RAM head ends on a snapshot
    assert s.match("r2", toks, {}, 0) == (4000, True)


# ---- minor 6 against a real daemon ------------------------------------------------


def _client(r: Running) -> Client:
    return Client(r.sock, timeout_s=30.0, slow_timeout_s=30.0)


def test_lookup_many_reports_tiers_and_the_cost_model(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, test_daemon.GROUPS)
    assert ns is not None
    keys = [_k(f"k{i}") for i in range(4)]
    blocks = [
        {
            "ns": ns,
            "key": k,
            "parent": keys[i - 1] if i else test_daemon.ROOT,
            "scope": b"",
            "depth": i,
        }
        for i, k in enumerate(keys)
    ]
    assert c.begin_saves(blocks) is not None and c.commit_saves([(ns, k) for k in keys])
    got = c.lookup_many([(ns, keys), (ns, keys[:2]), (ns, [_k("nope")])])
    assert got == [4, 2, 0] and isinstance(got, calib.TieredCounts)
    assert got.tiers is not None and got.tiers[0][:3] == [4, 4, 0]  # lead, RAM, NVMe-only
    assert got.tiers[0][3] > 0 and got.tiers[0][4] == 0 and got.tiers[2] == [0, 0, 0, 0, 0]
    assert got.lines is not None and got.lines["compute"].b == pytest.approx(2.8e-4)
    assert not got.lines["compute"].fitted  # no samples yet: the daemon says so


def test_samples_and_decisions_reach_the_daemon_stats(running: Running) -> None:
    c = _client(running)
    for i in range(10):
        assert c.record_compute(2000 + 4000 * i, 0.05 + 3e-4 * (2000 + 4000 * i)) is True
    assert c.record_compute(10, 1.0) is False  # the op answers, the model refuses the sample
    assert c.record_decision(100, 0, 0, 900, "why") is True
    st = c.stats()
    cal = st["calibration"]
    assert cal["tiers"]["compute"]["fitted"] and cal["tiers"]["compute"]["samples"] == 10
    assert cal["skipped"]["nvme"] == {"decisions": 1, "tokens": 900}
    assert cal["recent"][-1]["why"] == "why"
    ns = c.register_ns(NS, test_daemon.GROUPS)
    assert ns is not None
    c.record_hits("t", 5000, 0, 0.3)
    assert c.stats()["calibration"]["tiers"]["ram"]["samples"] == 1
    lines = c.lookup_many([(ns, [_k("x")])]).lines  # type: ignore[union-attr]
    assert lines is not None and lines["compute"].b == pytest.approx(3e-4, rel=0.01)


def test_a_minor_5_daemon_reply_reads_as_tier_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    c = Client("/nonexistent")
    monkeypatch.setattr(c, "_call_bin", lambda *a, **k: {"id": 1, "ok": True, "counts": [3, 2]})
    got = c.lookup_many([(b"n" * 32, [b"k" * 32]), (b"m" * 32, [b"k" * 32])])
    assert got == [3, 2] and getattr(got, "tiers", None) is None
    for bad in ([[0, 0, 0, 0, 0]], [[0, 0], [0, 0]], [[-1, 0, 0, 0, 0]] * 2, "x"):
        monkeypatch.setattr(
            c, "_call_bin", lambda *a, bad=bad, **k: {"ok": True, "counts": [3, 2], "tiers": bad}
        )
        assert getattr(c.lookup_many([(b"n" * 32, [b"k" * 32])] * 2), "tiers", None) is None


def test_an_old_connector_still_reads_a_minor_6_reply(running: Running) -> None:
    got = _client(running).lookup_many([(b"\x01" * 32, [b"\x02" * 32])])
    assert list(got or []) == [0] and isinstance(got, list)  # a list of ints, as ever


class CountingClient(TierClient):
    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.lookups = 0

    def lookup_many(self, queries: Sequence[tuple[bytes, Sequence[bytes]]]) -> calib.TieredCounts:
        self.lookups += 1
        return super().lookup_many(queries)


def test_asking_again_within_the_reuse_window_does_not_ask_the_daemon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toks = list(range(500 * BS + 3))
    keys = _keys(len(toks))
    fc = CountingClient(ram=set(keys[:500]))
    fc.stored.update((ATTN_NS, k) for k in keys[:500])
    s = _sched(fc, policy="calibrated")
    first = s.match("r", toks, {}, 0)
    n = fc.lookups
    assert s.match("r", toks, {}, 0) == first  # vLLM asks again on the next step
    assert fc.lookups == n
    monkeypatch.setattr(cl, "RESOLVE_REUSE_S", 0.0)
    assert s.match("r", toks, {}, 0) == first
    assert fc.lookups > n  # past the window it looks again


def test_every_eighth_skipped_nvme_load_is_taken_to_measure_the_disk_again() -> None:
    fc, toks = _setup(stored_blocks=3000, ram_blocks=1000)  # NVMe tail is "too slow"
    s = _sched(fc, policy="calibrated")
    got = [s.match(f"r{i}", toks, {}, 0) for i in range(cl.EXPLORE_EVERY * 2)]
    full = [i for i, g in enumerate(got) if g == (12000, True)]
    assert full == [cl.EXPLORE_EVERY - 1, 2 * cl.EXPLORE_EVERY - 1]
    assert all(g == (4000, True) for i, g in enumerate(got) if i not in full)
    # the exploring loads skip nothing, so only the others are reported as skips
    assert len(fc.decisions) == 2 * cl.EXPLORE_EVERY - 2


# ---- minor 13: one cost model per model -------------------------------------------


def _fit(c: Client, slope: float, owner: str = "") -> None:
    for i in range(10):
        t = 2000 + 4000 * i
        assert c.record_compute(t, 0.05 + slope * t, owner=owner) is True


def test_each_model_learns_and_reads_its_own_cost_lines(running: Running) -> None:
    """Two models on one daemon: one model's speed never steers the other's decisions."""
    from dataclasses import replace

    c = _client(running)
    ink = c.register_ns(NS, test_daemon.GROUPS, owner="ink")
    qwen = c.register_ns(replace(NS, model_repo="org/other"), test_daemon.GROUPS, owner="qwen")
    assert ink is not None and qwen is not None and ink != qwen
    _fit(c, 3e-4, owner="ink")
    _fit(c, 1e-4, owner="qwen")
    li = c.lookup_many([(ink, [_k("x")])]).lines  # type: ignore[union-attr]
    lq = c.lookup_many([(qwen, [_k("x")])]).lines  # type: ignore[union-attr]
    assert li is not None and li["compute"].b == pytest.approx(3e-4, rel=0.01)
    assert lq is not None and lq["compute"].b == pytest.approx(1e-4, rel=0.01)
    c.record_hits("t", 5000, 0, 0.3, owner="qwen")
    by = c.stats()["calibration"]["by_owner"]
    assert by["qwen"]["tiers"]["ram"]["samples"] == 1 and by["ink"]["tiers"]["ram"]["samples"] == 0
    # two models live: a sample that names none goes to the shared model only
    assert c.record_compute(5000, 2.0) is True
    by = c.stats()["calibration"]["by_owner"]
    assert by[""]["tiers"]["compute"]["samples"] == 1
    assert by["ink"]["tiers"]["compute"]["samples"] == 10


def test_with_one_model_served_an_older_clients_samples_reach_its_line(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, test_daemon.GROUPS, owner="ink")
    assert ns is not None
    _fit(c, 3e-4)  # no owner named (an older LM Warden)
    cal = c.stats()["calibration"]
    assert cal["owner"] == "ink" and cal["tiers"]["compute"]["fitted"]
    assert cal["by_owner"][""]["tiers"]["compute"]["samples"] == 0
