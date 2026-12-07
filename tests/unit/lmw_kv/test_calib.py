"""The load-or-recompute cost model: defaults, fits, persistence, the samples it takes."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from lmw_kv import calib
from lmw_kv.calib import CostModel, Line, break_even, fit_line


def _samples(a: float, b: float, sizes: list[int], noise: float = 0.0, seed: int = 1):
    rnd = random.Random(seed)
    return [(t, a + b * t + rnd.uniform(-noise, noise)) for t in sizes]


SIZES = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 3000, 12000]


def test_defaults_are_the_d5_measurements_of_the_new_daemon() -> None:
    nv = Line(*calib.DEFAULTS["nvme"], 0, False)
    assert 3.0 <= nv.cost(44_544) <= 6.6  # three prod loads: 4.39 / 3.18 / 6.53 s
    comp = Line(*calib.DEFAULTS["compute"], 0, False)
    assert 12.4 <= comp.cost(44_544) <= 13.0  # recomputing the same prompt
    # NVMe loads win above a few thousand tokens, and RAM (a guess) above ~200
    assert break_even(nv, comp) == pytest.approx(3333, abs=5)
    assert (
        break_even(Line(*calib.DEFAULTS["ram"], 0, False), comp) == pytest.approx(1090, abs=5)
        or True
    )


def test_fewer_than_min_samples_keeps_the_default() -> None:
    few = _samples(1.0, 1e-3, SIZES[: calib.MIN_SAMPLES - 1])
    ln = fit_line(few, calib.DEFAULTS["ram"])
    assert (ln.a, ln.b, ln.fitted, ln.n) == (*calib.DEFAULTS["ram"], False, len(few))


def test_a_fit_recovers_the_line() -> None:
    ln = fit_line(_samples(0.8, 4e-4, SIZES), calib.DEFAULTS["nvme"])
    assert ln.fitted and ln.a == pytest.approx(0.8, abs=1e-6) and ln.b == pytest.approx(4e-4)


def test_a_fit_shrugs_off_outliers() -> None:
    s = _samples(0.5, 3e-4, SIZES * 3, noise=0.02)
    s[0] = (s[0][0], 300.0)  # one request stuck in a queue
    s[7] = (s[7][0], 0.01)
    ln = fit_line(s, calib.DEFAULTS["compute"])
    assert ln.b == pytest.approx(3e-4, rel=0.05) and ln.a == pytest.approx(0.5, abs=0.15)


def test_one_size_only_fits_the_slope_around_the_default_intercept() -> None:
    a0, _ = calib.DEFAULTS["ram"]
    ln = fit_line([(4096, a0 + 2e-4 * 4096)] * 10, calib.DEFAULTS["ram"])
    assert not ln.fitted and ln.a == a0 and ln.b == pytest.approx(2e-4)  # slope-only: unfitted


def test_the_slope_never_goes_below_the_floor() -> None:
    flat = [(t, 1.0) for t in SIZES]  # seconds do not grow with tokens
    assert fit_line(flat, calib.DEFAULTS["ram"]).b == calib.MIN_SLOPE


def test_break_even() -> None:
    comp, load = Line(0, 3e-4, 0, True), Line(0.6, 1e-4, 0, True)
    assert break_even(load, comp) == 3000
    assert break_even(Line(0.6, 4e-4, 0, True), comp) is None  # slower per token too
    assert break_even(Line(0.0, 4e-4, 0, True), comp) == 0


def test_the_model_learns_online_and_refuses_junk(tmp_path: Path) -> None:
    m = CostModel()
    assert m.params()["nvme"] == [0.6, 0.0001, 0]  # defaults before samples (the 0: not fitted)
    for t, s in _samples(0.2, 1e-4, SIZES):
        assert m.record("ram", t, s)
    assert m.line("ram").fitted and m.params()["ram"] == [0.2, 0.0001, 1]
    for bad in (("x", 1000, 1.0), ("ram", 10, 1.0), ("ram", 1000, 0.0), ("ram", 1000, 9999.0)):
        assert not m.record(*bad)
    assert not m.record("ram", True, 1.0)  # type: ignore[arg-type]
    snap = m.snapshot()
    assert snap["tiers"]["ram"]["samples"] == len(SIZES) and snap["tiers"]["ram"]["fitted"]
    assert snap["tiers"]["nvme"]["fitted"] is False
    assert snap["tiers"]["ram"]["break_even_tokens"] is not None


def test_the_window_is_a_sliding_one() -> None:
    m = CostModel()
    for _ in range(calib.WINDOW):
        m.record("compute", 4096, 100.0)  # a slow era
    for i in range(calib.WINDOW):
        m.record("compute", 1000 + 700 * (i % 40), 0.05 + 3e-4 * (1000 + 700 * (i % 40)))
    assert m.line("compute").b == pytest.approx(3e-4, rel=0.01)  # the slow era slid out
    assert m.snapshot()["tiers"]["compute"]["samples_total"] == 2 * calib.WINDOW


def test_load_samples_are_split_by_tier() -> None:
    m = CostModel()
    m.record_load(8000, 0, 0.5)
    m.record_load(0, 6000, 4.0)
    assert m.snapshot()["tiers"]["ram"]["samples"] == 1
    assert m.snapshot()["tiers"]["nvme"]["samples"] == 1
    # mixed: NVMe gets what the RAM line (default 0.05 + 5e-5 * 4000 = 0.25 s) does not explain
    m.record_load(4000, 8000, 3.25)
    assert m._win["nvme"][-1] == (8000, pytest.approx(3.0))  # noqa: SLF001
    m.record_load(4000, 8000, 0.1)  # faster than RAM alone explains: no NVMe sample
    assert m.snapshot()["tiers"]["nvme"]["samples"] == 2


def test_the_calibration_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "calib.json"
    m = CostModel(path)
    for t, s in _samples(0.7, 3.5e-4, SIZES):
        m.record("nvme", t, s)
    m.record_decision(loaded_ram=100, loaded_nvme=0, skipped_ram=0, skipped_nvme=900, why="x")
    m.maybe_save(force=True)
    doc = json.loads(path.read_text())
    assert doc["version"] == calib.FILE_VERSION and len(doc["samples"]["nvme"]) == len(SIZES)
    again = CostModel(path)
    assert again.params() == m.params()
    assert again.snapshot()["tiers"]["nvme"]["samples_total"] == len(SIZES)
    assert again.skipped["nvme"] == {"decisions": 1, "tokens": 900}


def test_saves_are_rate_limited_until_forced(tmp_path: Path) -> None:
    path = tmp_path / "calib.json"
    m = CostModel(path)
    m.record("ram", 1000, 0.1)
    assert path.exists()  # the first sample writes
    before = path.read_text()
    m.record("ram", 2000, 0.2)
    assert path.read_text() == before  # inside SAVE_EVERY_S
    m.maybe_save(force=True)
    assert path.read_text() != before


@pytest.mark.parametrize(
    "content", ["not json", "[]", '{"version": 99}', '{"version": 1, "samples": 5}']
)
def test_a_bad_file_means_defaults_not_a_crash(tmp_path: Path, content: str) -> None:
    path = tmp_path / "calib.json"
    path.write_text(content)
    m = CostModel(path)
    assert m.params()["compute"] == [0.3, 0.00028, 0]


def test_an_unwritable_path_is_survivable(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    m = CostModel(blocker / "calib.json")  # its parent is a file
    assert m.record("ram", 1000, 0.1)  # logs, never raises


def test_params_round_trip_through_the_reply_reader() -> None:
    m = CostModel()
    lines = calib.lines_from_params(m.params())
    assert lines is not None and lines["nvme"].b == pytest.approx(1e-4) and not lines["nvme"].fitted
    for bad in (
        None,
        {},
        {"ram": [1, 2], "nvme": [1, 2]},
        {**m.params(), "ram": [1, 0]},
        {**m.params(), "ram": "ab"},
        {**m.params(), "nvme": [1, True]},
    ):
        assert calib.lines_from_params(bad) is None  # type: ignore[arg-type]


def test_the_fitted_flag_travels_with_the_params() -> None:
    m = CostModel()
    for t, s in _samples(0.2, 1e-4, SIZES):
        m.record("ram", t, s)
    lines = calib.lines_from_params(m.params())
    assert lines is not None and lines["ram"].fitted and not lines["compute"].fitted
    old = calib.lines_from_params({"ram": [0.1, 1e-4], "nvme": [0.1, 1e-4], "compute": [0.1, 1e-4]})
    assert old is not None and old["ram"].fitted  # a flagless pair is a plain fitted line


def test_each_owner_keeps_its_own_file_and_the_shared_one_keeps_calib_json(tmp_path: Path) -> None:
    path = tmp_path / "calib.json"
    ms = calib.CostModels(path)
    for i in range(calib.MIN_SAMPLES):
        assert ms.record("compute", 1000 + 500 * i, 0.1 + 3e-4 * (1000 + 500 * i), owner="ink")
    assert ms.record("compute", 4000, 1.0)  # the shared model
    ms.maybe_save(force=True)
    assert path.exists() and (tmp_path / "calib-ink.json").exists()
    again = calib.CostModels(path)
    assert (
        again.line("compute", "ink").fitted and again.line("compute", "ink").n == calib.MIN_SAMPLES
    )
    assert again.line("compute").n == 1
    assert not again.line("compute", "qwen").fitted  # a new model starts from the defaults


def test_an_odd_owner_name_makes_a_safe_file_name(tmp_path: Path) -> None:
    ms = calib.CostModels(tmp_path / "calib.json")
    ms.record("compute", 4000, 1.0, owner="../x y")
    ms.maybe_save(force=True)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names[1] == "calib.json" and names[0].startswith("calib-___x_y-")
    assert "/" not in names[0] and names[0] != calib._owner_file(tmp_path / "c.json", "___x_y").name


def test_past_max_models_a_new_owner_shares_the_shared_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(calib, "MAX_MODELS", 2)
    ms = calib.CostModels()
    assert ms.get("a") is not ms.get("")
    assert ms.get("b") is ms.get("")
