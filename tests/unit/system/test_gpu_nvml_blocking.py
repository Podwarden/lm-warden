"""The synchronous NVML callers: ``gpu_nvml.snapshot_blocking()`` and the two
places that used to run nvidia-smi themselves, the watchdog's orphan reaper
(``_gpu_compute_apps``) and ``/api/system/info`` (``collect_gpus``).

The extension is a fake module, as in test_gpu_nvml.py.
"""

import asyncio
import logging
import threading

import pytest

from app.runtime import watchdog as wd
from app.system import gpu_nvml
from app.system import system_info as info
from tests.unit.system.test_gpu_nvml import UUID1, _fake_ext, _raw, _Unavailable


@pytest.fixture
def _hermetic_nvml(monkeypatch):
    """Override the conftest fixture: each test installs its own fake."""
    monkeypatch.delenv(gpu_nvml.PROBE_ENV, raising=False)
    yield
    gpu_nvml.reset()


def _install(snapshot) -> None:
    gpu_nvml.reset(_fake_ext(snapshot), loaded=True)


def _raw_with_cuda() -> dict[str, object]:
    raw = _raw()
    raw["cuda_version"] = "13.3"
    raw["apps"] = [
        *raw["apps"],  # type: ignore[list-item]
        {"pid": 5151, "gpu_uuid": UUID1, "process_name": "VLLM::Worker", "memory_mib": 24604},
    ]
    return raw


@pytest.fixture
def no_smi(monkeypatch):
    """Fail the test if either caller shells out to nvidia-smi."""
    calls: list[object] = []

    def watchdog_smi():
        calls.append("watchdog")
        return [(1, 1)]

    def info_run(args):
        calls.append(args)
        return None

    monkeypatch.setattr(wd, "_gpu_compute_apps_nvidia_smi", watchdog_smi)
    monkeypatch.setattr(info, "_run_subprocess", info_run)
    return calls


# --- snapshot_blocking -------------------------------------------------------


def test_blocking_snapshot_returns_the_extension_dict():
    _install(_raw_with_cuda)
    snap = gpu_nvml.snapshot_blocking()
    assert snap is not None
    assert snap["cuda_version"] == "13.3"
    assert [g["index"] for g in snap["gpus"]] == [0, 1]


def test_blocking_snapshot_runs_on_a_daemon_thread():
    seen: list[threading.Thread] = []

    def snapshot():
        seen.append(threading.current_thread())
        return _raw()

    _install(snapshot)
    gpu_nvml.snapshot_blocking()
    assert seen and seen[0].name == "lmw-gpu-nvml" and seen[0].daemon


def test_blocking_snapshot_none_when_not_installed_or_forced_off(monkeypatch):
    gpu_nvml.reset(None, loaded=True)
    assert gpu_nvml.snapshot_blocking() is None

    called = []
    _install(lambda: called.append(1) or _raw())
    monkeypatch.setenv(gpu_nvml.PROBE_ENV, "nvidia-smi")
    assert gpu_nvml.snapshot_blocking() is None
    assert called == []


def test_blocking_snapshot_failure_is_none_and_warns_once(caplog):
    def snapshot():
        raise RuntimeError("NVML: GPU 1: GPU is lost")

    _install(snapshot)
    with caplog.at_level(logging.WARNING, logger="app.system.gpu_nvml"):
        assert gpu_nvml.snapshot_blocking() is None
        assert gpu_nvml.snapshot_blocking() is None
    warned = [r for r in caplog.records if "GPU is lost" in r.getMessage()]
    assert len(warned) == 1


def test_blocking_snapshot_unavailable_is_quiet(caplog):
    def snapshot():
        raise _Unavailable("NVML init failed: DriverNotLoaded")

    _install(snapshot)
    with caplog.at_level(logging.WARNING, logger="app.system.gpu_nvml"):
        assert gpu_nvml.snapshot_blocking() is None
    assert not caplog.records


def test_blocking_stuck_call_is_not_repeated_until_it_returns(monkeypatch):
    release = threading.Event()
    calls: list[int] = []

    def snapshot():
        calls.append(1)
        release.wait(5)
        return _raw()

    _install(snapshot)
    monkeypatch.setattr(gpu_nvml, "PROBE_TIMEOUT_S", 0.05)

    assert gpu_nvml.snapshot_blocking() is None  # timed out
    assert gpu_nvml.snapshot_blocking() is None  # still stuck: no new call
    assert calls == [1]

    release.set()
    stuck = gpu_nvml._probe._blocking_stuck
    assert stuck is not None
    stuck.join(5)
    monkeypatch.setattr(gpu_nvml, "PROBE_TIMEOUT_S", 5.0)
    assert gpu_nvml.snapshot_blocking() is not None
    assert calls == [1, 1]


async def test_a_stuck_async_call_also_stops_the_blocking_path(monkeypatch):
    """The extension serialises NVML behind one lock: while the async path's
    call is stuck, a blocking call would only queue behind it."""
    release = threading.Event()
    calls: list[int] = []

    def snapshot():
        calls.append(1)
        release.wait(5)
        return _raw()

    _install(snapshot)
    monkeypatch.setattr(gpu_nvml, "PROBE_TIMEOUT_S", 0.05)
    assert await gpu_nvml.snapshot() is None
    assert await asyncio.to_thread(gpu_nvml.snapshot_blocking) is None
    assert calls == [1]
    release.set()


async def test_a_stuck_blocking_call_also_stops_the_async_path(monkeypatch):
    release = threading.Event()
    calls: list[int] = []

    def snapshot():
        calls.append(1)
        release.wait(5)
        return _raw()

    _install(snapshot)
    monkeypatch.setattr(gpu_nvml, "PROBE_TIMEOUT_S", 0.05)
    assert await asyncio.to_thread(gpu_nvml.snapshot_blocking) is None
    assert await gpu_nvml.snapshot() is None
    assert calls == [1]
    release.set()


# --- the watchdog's orphan reaper ---------------------------------------------


def test_reaper_reads_compute_apps_from_nvml(no_smi):
    _install(_raw_with_cuda)
    assert wd._gpu_compute_apps() == [(4242, 160), (5151, 24604)]
    assert no_smi == []


def test_reaper_falls_back_to_nvidia_smi(no_smi):
    gpu_nvml.reset(None, loaded=True)
    assert wd._gpu_compute_apps() == [(1, 1)]
    assert no_smi == ["watchdog"]


def test_reaper_with_no_compute_apps_does_not_fall_back(no_smi):
    raw = _raw()
    raw["apps"] = []
    _install(lambda: raw)
    assert wd._gpu_compute_apps() == []
    assert no_smi == []


# --- /api/system/info ----------------------------------------------------------


def test_system_info_gpus_come_from_nvml(no_smi):
    _install(_raw_with_cuda)
    assert info.collect_gpus() == [
        {
            "index": 0,
            "name": "NVIDIA RTX A4000",
            "vram_total_mb": 16376,
            "driver_version": "610.43.02",
            "cuda_version": "13.3",
        },
        {
            "index": 1,
            "name": "Quadro RTX 5000",
            "vram_total_mb": 16376,
            "driver_version": "610.43.02",
            "cuda_version": "13.3",
        },
    ]
    assert no_smi == []


def test_system_info_matches_the_nvidia_smi_parse_of_the_same_cards():
    """Same cards, both paths: the payload must not change with the source."""
    smi = info.parse_nvidia_smi_gpus(
        "0, NVIDIA RTX A4000, 16376, 610.43.02\n1, Quadro RTX 5000, 16376, 610.43.02\n",
        info.parse_cuda_version("CUDA UMD version : 13.3\n"),
    )
    assert info.gpus_from_nvml(_raw_with_cuda()) == smi


def test_system_info_without_cuda_version_reports_none(no_smi):
    _install(_raw)  # a driver that reports no CUDA version
    assert {g["cuda_version"] for g in info.collect_gpus()} == {None}


def test_system_info_falls_back_to_nvidia_smi(no_smi):
    gpu_nvml.reset(None, loaded=True)
    assert info.collect_gpus() == []
    assert no_smi and no_smi[0] == info._NVIDIA_SMI_QUERY
