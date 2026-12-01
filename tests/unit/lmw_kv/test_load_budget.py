"""The calibrated give-up budget of a load waiting for RAM slots (pure logic, no daemon)."""

from __future__ import annotations

from typing import Any

import pytest

from lmw_kv import calib
from lmw_kv import connector_logic as cl
from tests.unit.lmw_kv.test_load_or_compute import LINES

# ---- the calibrated give-up -------------------------------------------------------------


def test_the_slot_wait_is_what_loading_still_saves_over_recomputing() -> None:
    # 44.5k tokens from RAM: recompute 13.4 s - load 2.3 s -> capped at 8 s
    assert cl.slot_wait_budget(LINES, 44_544, 0) == cl.LOAD_SLOT_WAIT_S
    # 10k tokens from NVMe with this slow-NVMe model: recompute 3.05 s - load 4.6 s -> 0
    assert cl.slot_wait_budget(LINES, 0, 10_000) == 0.0
    # 20k RAM tokens: recompute 6.05 - 1.05 = 5.0 s
    assert cl.slot_wait_budget(LINES, 20_000, 0) == pytest.approx(5.0)
    assert cl.slot_wait_budget(LINES, 0, 0) == 0.0
    fast = {**LINES, "compute": calib.Line(0.3, 1e-3, 50, True)}
    assert cl.slot_wait_budget(fast, 20_000, 0) == cl.LOAD_SLOT_WAIT_S  # cap


def test_a_load_waits_no_longer_than_its_budget() -> None:
    from tests.unit.lmw_kv.test_connector_chunked import (
        SlotFake,
    )
    from tests.unit.lmw_kv.test_connector_chunked import (
        _job as fake_job,
    )
    from tests.unit.lmw_kv.test_connector_chunked import (
        _run as fake_run,
    )

    for budget in (0.0, 0.3, 2.0):
        job = fake_job(20)
        job.slot_wait_s = budget
        got, _copies, sleeps = fake_run(SlotFake(always_empty=True), job, window=6)
        assert got is None and sum(sleeps) <= budget + 1e-9


def test_the_scheduler_gives_each_load_its_budget_from_the_model() -> None:
    from tests.unit.lmw_kv.test_load_or_compute import (
        ATTN,
        ATTN_NS,
        BS,
        CFG,
        MODEL_ID,
        SECRET,
        TierClient,
        _keys,
    )

    toks = list(range(1500 * BS + 3))
    keys = _keys(len(toks))
    fc = TierClient(ram=set(keys[:1500]))  # 6k tokens in RAM
    fc.stored.update((ATTN_NS, k) for k in keys[:1500])
    s = cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, ATTN, cl_ids(), BS, policy="calibrated")
    assert s.match("r", toks, {}, 0) == (6000, True)
    s.after_alloc("r", [[], list(range(1, 1505))], 6000)
    job = s.build([], lambda rid: None).loads[0]
    want = cl.slot_wait_budget(LINES, 6000, 0)
    assert job.slot_wait_s == pytest.approx(want) and 0 < want < cl.LOAD_SLOT_WAIT_S


def cl_ids() -> Any:
    from tests.unit.lmw_kv.test_connector_logic import STORE_IDS

    return STORE_IDS
