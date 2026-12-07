"""The NVML probe path (app/system/gpu_nvml.py + the NVML arm of gpu.py).

The ``lmw_gpu`` extension is replaced by a fake module whose ``snapshot()``
returns the dict shape the Rust side builds (native/lmw_gpu/src/lib.rs), so
what is pinned here is the Python contract: dict -> dataclasses, fallback to
nvidia-smi, and the timeout / stuck-driver rules.
"""

import asyncio
import dataclasses
import json
import logging
import threading
import types
from pathlib import Path

import pytest

from app.system import gpu as mod
from app.system import gpu_nvml
from app.system.gpu import (
    NVIDIA_SMI_PCIE_CAPS_CMD,
    gpu_probe_health,
    query_gpu_snapshot,
    query_gpus,
    reset_gpu_probe_health,
    reset_static_facts_cache,
)

UUID0 = "GPU-00000000-0000-0000-0000-000000000000"
UUID1 = "GPU-11111111-1111-1111-1111-111111111111"


def _gpu(index: int, uuid: str, name: str, **over: object) -> dict[str, object]:
    g: dict[str, object] = {
        "index": index,
        "uuid": uuid,
        "name": name,
        "memory_total_mib": 16376,
        "memory_used_mib": 169,
        "memory_free_mib": 15805,
        "utilization_pct": 0,
        "compute_cap": 8.6,
        "bus_id": f"00000000:0{4 + index * 4}:00.0",
        "temperature_c": 34,
        "fan_pct": 41,
        "power_w": 12.5,
        "power_limit_w": 140.0,
        "ecc_enabled": False,
        "pstate": "P8",
        "sm_clock_mhz": 210,
        "sm_clock_max_mhz": 2100,
        "mem_clock_mhz": 405,
        "mem_clock_max_mhz": 7001,
        "pcie_gen_current": 1,
        "pcie_gen_max": 3,
        "pcie_width_current": 4,
        "pcie_width_max": 16,
        "pcie_gen_gpu_max": 4,
        "temp_slowdown_c": 100,
        "temp_shutdown_c": 103,
        "temp_max_operating_c": 98,
        "nvlink": {"state": "unsupported", "active_links": 0, "total_links": 0},
        "throttle": {
            "mask": 1,
            "sw_thermal": False,
            "hw_thermal": False,
            "sw_power_cap": False,
            "hw_slowdown": False,
            "hw_power_brake": False,
            "idle": True,
        },
    }
    g.update(over)
    return g


def _raw() -> dict[str, object]:
    return {
        "driver_version": "610.43.02",
        "gpus": [
            _gpu(0, UUID0, "NVIDIA RTX A4000"),
            _gpu(
                1,
                UUID1,
                "Quadro RTX 5000",
                compute_cap=7.5,
                ecc_enabled=True,
                fan_pct=None,
                nvlink={"state": "inactive", "active_links": 0, "total_links": 1},
                pcie_gen_gpu_max=3,
            ),
        ],
        "apps": [{"pid": 4242, "gpu_uuid": UUID0, "process_name": "python", "memory_mib": 160}],
        "topology": {"indices": [0, 1], "matrix": [["X", "PHB"], ["PHB", "X"]]},
    }


class _Unavailable(Exception):
    pass


def _fake_ext(snapshot) -> types.ModuleType:
    m = types.ModuleType("lmw_gpu")
    m.snapshot = snapshot  # type: ignore[attr-defined]
    m.NvmlUnavailable = _Unavailable  # type: ignore[attr-defined]
    return m


@pytest.fixture
def _hermetic_nvml():
    """Override the conftest fixture: each test installs its own fake."""
    yield
    gpu_nvml.reset()


@pytest.fixture
def smi_calls(monkeypatch):
    """Record every nvidia-smi invocation; answer only the PCIe caps query."""
    calls: list[list[str]] = []

    async def fake(args, *, timeout=5.0):  # noqa: ASYNC109
        calls.append(args)
        if args is NVIDIA_SMI_PCIE_CAPS_CMD:
            return "0, 4, 4\n1, 3, 4\n"
        if args is mod.NVIDIA_SMI_NVLINK_CMD:
            return (
                "GPU 0: NVIDIA RTX A4000 (UUID: x)\n"
                "Device does not have or support Nvlink\n"
                "GPU 1: Quadro RTX 5000 (UUID: y)\n"
                "\t Link 0: 25.781 GB/s\n"
            )
        if args is mod.NVIDIA_SMI_CMD or args is mod.NVIDIA_SMI_LIVE_CMD:
            mod._record_primary_probe("absent", "nvidia-smi not found")
        return None

    reset_gpu_probe_health()
    reset_static_facts_cache()
    monkeypatch.setattr(mod, "_run_nvidia_smi", fake)
    monkeypatch.delenv(gpu_nvml.PROBE_ENV, raising=False)
    yield calls
    reset_gpu_probe_health()
    reset_static_facts_cache()


def _install(snapshot) -> None:
    gpu_nvml.reset(_fake_ext(snapshot), loaded=True)


async def test_snapshot_comes_from_nvml(smi_calls):
    _install(_raw)
    snap = await query_gpu_snapshot()

    assert snap.probe_error is None
    assert [g.index for g in snap.gpus] == [0, 1]
    a4000, quadro = snap.gpus
    assert a4000.uuid == UUID0
    assert a4000.memory_used_mib == 169
    assert a4000.compute_cap == 8.6
    assert a4000.pstate == "P8"
    assert a4000.nvlink is not None and a4000.nvlink.state == "unsupported"
    assert a4000.nvlink.link_speed_gbs is None
    assert a4000.throttle is not None and a4000.throttle.idle is True
    assert a4000.throttle.sw_thermal is False
    assert quadro.fan_pct is None  # not reported, never 0
    assert quadro.ecc_enabled is True
    assert quadro.nvlink is not None
    assert (quadro.nvlink.state, quadro.nvlink.total_links) == ("inactive", 1)
    assert snap.topology is not None
    assert snap.topology.matrix == [["X", "PHB"], ["PHB", "X"]]
    assert [(a.pid, a.gpu_uuid, a.memory_mib) for a in snap.apps] == [(4242, UUID0, 160)]
    assert gpu_probe_health().state == "ok"


async def test_host_pcie_max_is_the_only_nvidia_smi_call(smi_calls):
    _install(_raw)
    snap = await query_gpu_snapshot()

    assert smi_calls == [NVIDIA_SMI_PCIE_CAPS_CMD]
    assert [(g.pcie_gen_gpu_max, g.pcie_gen_host_max) for g in snap.gpus] == [(4, 4), (3, 4)]
    # 60 s cache: a second probe runs no nvidia-smi at all.
    await query_gpu_snapshot()
    assert smi_calls == [NVIDIA_SMI_PCIE_CAPS_CMD]


async def test_query_gpus_comes_from_nvml(smi_calls):
    _install(_raw)
    gpus = await query_gpus()

    assert [(g.index, g.name, g.memory_used_mib, g.power_w) for g in gpus] == [
        (0, "NVIDIA RTX A4000", 169, 12.5),
        (1, "Quadro RTX 5000", 169, 12.5),
    ]
    assert smi_calls == []
    assert gpu_probe_health().state == "ok"


async def test_row_without_utilization_is_skipped_like_the_csv_parser(smi_calls):
    raw = _raw()
    raw["gpus"][1]["utilization_pct"] = None  # type: ignore[index]
    _install(lambda: raw)
    snap = await query_gpu_snapshot()
    assert [g.index for g in snap.gpus] == [0]


async def test_extension_not_installed_uses_nvidia_smi(smi_calls):
    gpu_nvml.reset(None, loaded=True)
    snap = await query_gpu_snapshot()
    assert smi_calls[0] is mod.NVIDIA_SMI_LIVE_CMD
    assert snap.gpus == []
    assert gpu_probe_health().state == "absent"


async def test_nvml_unavailable_falls_back_quietly(smi_calls, caplog):
    def snapshot():
        raise _Unavailable("NVML init failed: DriverNotLoaded")

    _install(snapshot)
    with caplog.at_level(logging.WARNING, logger="app.system.gpu_nvml"):
        await query_gpus()
    assert smi_calls == [mod.NVIDIA_SMI_CMD]
    assert caplog.records == []


async def test_nvml_error_falls_back_and_warns_once(smi_calls, caplog):
    def snapshot():
        raise RuntimeError("NVML: Unknown")

    _install(snapshot)
    with caplog.at_level(logging.WARNING, logger="app.system.gpu_nvml"):
        await query_gpus()
        await query_gpus()
    assert smi_calls == [mod.NVIDIA_SMI_CMD, mod.NVIDIA_SMI_CMD]
    assert [r.getMessage() for r in caplog.records] == [
        "GPU probe: NVML probe failed: NVML: Unknown; using nvidia-smi"
    ]


async def test_forced_nvidia_smi_never_calls_nvml(smi_calls, monkeypatch):
    called = []
    _install(lambda: called.append(1) or _raw())
    monkeypatch.setenv(gpu_nvml.PROBE_ENV, "nvidia-smi")
    await query_gpus()
    assert called == []
    assert smi_calls == [mod.NVIDIA_SMI_CMD]


async def test_unknown_probe_mode_uses_nvidia_smi_and_says_so(smi_calls, monkeypatch, caplog):
    called = []
    _install(lambda: called.append(1) or _raw())
    monkeypatch.setenv(gpu_nvml.PROBE_ENV, "nvml-please")
    with caplog.at_level(logging.WARNING, logger="app.system.gpu_nvml"):
        await query_gpus()
    assert called == []
    assert "VW_GPU_PROBE='nvml-please'" in caplog.text


async def test_nvlink_speed_comes_from_nvlink_s_only_when_a_link_is_up(smi_calls):
    raw = _raw()
    raw["gpus"][1]["nvlink"] = {"state": "active", "active_links": 1, "total_links": 1}  # type: ignore[index]
    _install(lambda: raw)
    snap = await query_gpu_snapshot()
    quadro = snap.gpus[1]
    assert quadro.nvlink is not None and quadro.nvlink.link_speed_gbs == 25.781
    assert snap.gpus[0].nvlink is not None and snap.gpus[0].nvlink.link_speed_gbs is None
    assert smi_calls.count(mod.NVIDIA_SMI_NVLINK_CMD) == 1
    await query_gpu_snapshot()  # 60 s cache
    assert smi_calls.count(mod.NVIDIA_SMI_NVLINK_CMD) == 1


async def test_no_active_link_runs_no_nvlink_query(smi_calls):
    _install(_raw)  # one unsupported, one inactive
    await query_gpu_snapshot()
    assert mod.NVIDIA_SMI_NVLINK_CMD not in smi_calls


async def test_card_without_utilization_warns_once_and_leaves_the_topology(smi_calls, caplog):
    raw = _raw()
    raw["gpus"][1]["utilization_pct"] = None  # type: ignore[index]
    _install(lambda: raw)
    with caplog.at_level(logging.WARNING, logger="app.system.gpu"):
        await query_gpu_snapshot()
        snap = await query_gpu_snapshot()
    assert [g.index for g in snap.gpus] == [0]
    assert snap.topology is not None
    assert (snap.topology.indices, snap.topology.matrix) == ([0], [["X"]])
    assert [r.getMessage() for r in caplog.records if "utilization" in r.getMessage()] == [
        "NVML: GPU 1 reports no utilization; it is left out"
    ]


async def test_a_card_nvml_cannot_read_falls_back_to_nvidia_smi(smi_calls):
    class _ProbeError(Exception):
        pass

    def snapshot():
        raise _ProbeError("NVML: GPU 1: the GPU has fallen off the bus")

    _install(snapshot)
    snap = await query_gpu_snapshot()
    assert smi_calls[0] is mod.NVIDIA_SMI_LIVE_CMD  # handed to nvidia-smi, which reports it
    assert snap.gpus == []


async def test_stuck_driver_times_out_and_is_not_called_again(smi_calls, monkeypatch):
    release = threading.Event()
    calls = []

    def snapshot():
        calls.append(1)
        release.wait(5)
        return _raw()

    _install(snapshot)
    monkeypatch.setattr(gpu_nvml, "PROBE_TIMEOUT_S", 0.05)

    assert await query_gpus() == []  # fell back to nvidia-smi, absent here
    assert calls == [1]
    stuck = [t for t in threading.enumerate() if t.name == "lmw-gpu-nvml"]
    assert stuck and all(t.daemon for t in stuck), "a stuck call must not block interpreter exit"
    assert smi_calls == [mod.NVIDIA_SMI_CMD]

    # Still stuck: no second thread, straight to nvidia-smi.
    await query_gpus()
    assert calls == [1]
    assert smi_calls == [mod.NVIDIA_SMI_CMD, mod.NVIDIA_SMI_CMD]

    # The driver recovers: the next probe starts a fresh NVML call.
    release.set()
    for _ in range(100):
        if gpu_nvml._probe._inflight is not None and gpu_nvml._probe._inflight.done():
            break
        await asyncio.sleep(0.01)
    monkeypatch.setattr(gpu_nvml, "PROBE_TIMEOUT_S", 5.0)
    gpus = await query_gpus()
    assert calls == [1, 1]
    assert [g.index for g in gpus] == [0, 1]


async def test_concurrent_callers_share_one_nvml_call(smi_calls):
    gate = threading.Event()
    calls = []

    def snapshot():
        calls.append(1)
        gate.wait(5)
        return _raw()

    _install(snapshot)
    tasks = [asyncio.create_task(query_gpus()) for _ in range(3)]
    await asyncio.sleep(0.05)
    gate.set()
    results = await asyncio.gather(*tasks)
    assert calls == [1]
    assert all(len(r) == 2 for r in results)


# ---- parity with the nvidia-smi parsers, on a real two-card capture --------

_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "nvml_vs_nvidia_smi_two_cards.json"

# Readings that move between two back-to-back reads; everything else is a
# property of the card or its slot and must be identical.
_LIVE_FIELDS = {
    "utilization_pct",
    "temperature_c",
    "fan_pct",
    "power_w",
    "sm_clock_mhz",
    "mem_clock_mhz",
    "pstate",
    "memory_used_mib",
    "memory_free_mib",
    "pcie_gen_current",
    "throttle",
}


def test_nvml_rows_match_the_nvidia_smi_parse_of_the_same_cards():
    data = json.loads(_FIXTURE.read_text())
    raw = data["raw"]
    smi = mod.parse_nvidia_smi_live_csv(raw["live"])
    facts = mod.StaticGpuFacts(
        nvlink=mod.parse_nvlink_status(raw["nvlink"]),
        temps=mod.parse_temperature_limits(raw["temp"]),
        pcie_caps=mod.parse_pcie_caps_csv(raw["caps"]),
        topology=mod.parse_topology_matrix(raw["topo"]),
    )
    mod.merge_static_facts(smi, facts)
    nvml = mod._gpus_from_nvml(data["nvml"])
    for g in nvml:
        g.pcie_gen_host_max = facts.pcie_caps[g.index].host_max_gen

    assert len(nvml) == len(smi) == 2
    for a, b in zip(smi, nvml, strict=True):
        da, db = dataclasses.asdict(a), dataclasses.asdict(b)
        for field_name in da.keys() - _LIVE_FIELDS - {"nvlink"}:
            assert da[field_name] == db[field_name], (a.index, field_name)
        assert db["memory_used_mib"] == da["memory_used_mib"]  # v2 + rounding

    # NVLink is the one deliberate difference: `nvlink -s` only says "all links
    # are inactive" for a bridgeless Quadro; NVML counts the link it has.
    assert smi[1].nvlink is not None and nvml[1].nvlink is not None
    assert smi[1].nvlink.state == nvml[1].nvlink.state == "inactive"
    assert (smi[1].nvlink.total_links, nvml[1].nvlink.total_links) == (0, 1)
    assert smi[0].nvlink == nvml[0].nvlink

    assert mod._topology_from_nvml(data["nvml"]) == facts.topology
    assert mod._apps_from_nvml(data["nvml"]) == mod.parse_compute_apps_csv(raw["apps"])
