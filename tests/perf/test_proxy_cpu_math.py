"""The perf harness's pure helpers (tests/perf/proxy_cpu.py): no server, no /proc of this host."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.perf.proxy_cpu import (
    ProcessSetChanged,
    check_window,
    main,
    percentile,
    sample,
    summarise,
    tree_cpu_s,
)


def test_percentile_nearest_rank() -> None:
    values = [5.0, 1.0, 4.0, 2.0, 3.0, 10.0, 9.0, 8.0, 7.0, 6.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 5.0  # rank ceil(0.5 * 10) = 5
    assert percentile(values, 90) == 9.0
    assert percentile(values, 99) == 10.0  # rank ceil(9.9) = 10
    assert percentile(values, 100) == 10.0
    assert percentile([7.0], 99) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarise_overhead_is_via_minus_direct() -> None:
    via = [0.010 + i * 0.001 for i in range(100)]
    direct = [0.004 + i * 0.0005 for i in range(100)]
    out = summarise(1.6, 100, via, direct)
    assert out["cpu_ms_per_request"] == pytest.approx(16.0)
    t = out["ttfb_ms"]
    for q in ("p50", "p99"):
        assert t["overhead"][q] == pytest.approx(t["via"][q] - t["direct"][q])
    assert t["via"]["p50"] == pytest.approx(percentile(via, 50) * 1000)
    assert t["direct"]["p99"] == pytest.approx(percentile(direct, 99) * 1000)


def _proc(root: Path, pid: int, ppid: int, utime: int, stime: int, comm: str = "x") -> None:
    d = root / str(pid)
    d.mkdir()
    # pid (comm) state ppid ... utime(14) stime(15) ...; comm may hold spaces and parens.
    rest = ["S", str(ppid)] + ["0"] * 9 + [str(utime), str(stime)] + ["0"] * 20
    (d / "stat").write_text(f"{pid} ({comm}) " + " ".join(rest) + "\n")


def test_tree_cpu_excludes_pids(tmp_path: Path) -> None:
    _proc(tmp_path, 10, 1, 100, 50, comm="lmw")  # root: 150
    _proc(tmp_path, 11, 10, 200, 0, comm="python (child)")  # 200
    _proc(tmp_path, 12, 11, 1000, 1000, comm="fake engine")  # excluded
    _proc(tmp_path, 13, 12, 500, 500)  # the excluded engine's child: excluded too
    _proc(tmp_path, 20, 1, 9999, 9999)  # not in the tree
    (tmp_path / "self").mkdir()  # a non-pid entry
    total = tree_cpu_s(10, {12}, proc_root=tmp_path, clk_tck=100)
    assert total == pytest.approx((150 + 200) / 100)
    assert tree_cpu_s(10, set(), proc_root=tmp_path, clk_tck=100) == pytest.approx(
        (150 + 200 + 2000 + 1000) / 100
    )


def test_tree_cpu_of_a_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(ProcessSetChanged, match="root"):
        tree_cpu_s(10, set(), proc_root=tmp_path, clk_tck=100)


def _window(tmp_path: Path) -> tuple[float, set[int]]:
    return sample(10, {12}, proc_root=tmp_path, clk_tck=100)


def test_window_fails_on_a_vanished_pid(tmp_path: Path) -> None:
    _proc(tmp_path, 10, 1, 100, 0)
    _proc(tmp_path, 11, 10, 200, 0)
    _proc(tmp_path, 12, 11, 1, 1)
    before = _window(tmp_path)
    check_window(before[1], {12}, before[1], {12})  # unchanged: fine
    (tmp_path / "11" / "stat").unlink()
    (tmp_path / "11").rmdir()
    after = _window(tmp_path)
    with pytest.raises(ProcessSetChanged, match="11"):
        check_window(before[1], {12}, after[1], {12})


def test_window_fails_on_a_new_pid_or_a_changed_engine(tmp_path: Path) -> None:
    _proc(tmp_path, 10, 1, 100, 0)
    _proc(tmp_path, 12, 10, 1, 1)
    before = _window(tmp_path)
    _proc(tmp_path, 14, 10, 5, 5)  # a respawned child
    after = _window(tmp_path)
    with pytest.raises(ProcessSetChanged, match="14"):
        check_window(before[1], {12}, after[1], {12})
    with pytest.raises(ProcessSetChanged, match="engine"):
        check_window(before[1], {12}, before[1], {12, 99})


def test_main_exits_2_without_proc(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--out", str(tmp_path / "o.json")], proc_root=tmp_path / "no-proc")
    assert rc == 2
    assert "CPU sampling needs /proc" in capsys.readouterr().err
