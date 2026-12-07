"""GPU probe and system facts, on both targets (LMW_CONTRACT_TARGET=python|lmw).

Behind lmw the probe runs in lmw and Python asks it over the loopback internal API;
standalone, Python probes itself. The public answers must be the same either way, so
each server here runs against a golden case (tests/fixtures/gpu_probe/cases) through the
fake nvidia-smi (tests/contract/bin), and the expectations are read from what Python
answers for that case (expected/<case>.json) or computed by Python's own code in this
process. NVML is never faked: the cases used are nvidia-smi ones, or ``smi_absent``,
where NVML is tried for real and is not there (no libnvidia-ml on a CI host).
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.contract.conftest import (
    GpuServerFactory,
    Server,
    admin_headers,
    contract_target,
    fake_gpu_callers,
    gpu_case_env,
    gpu_expected,
)

TWO_CARDS = "two_cards_smi"
TIMEOUT_S = 60.0


def _get(server: Server, path: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.get(f"{server.base_url}{path}", headers=headers, timeout=TIMEOUT_S)


def _healthz_gpu(server: Server) -> dict[str, Any]:
    r = _get(server, "/healthz")
    assert r.status_code == 200, r.text
    gpu: dict[str, Any] = r.json()["gpu"]
    return gpu


def _assert_probed_by_the_server(server: Server) -> None:
    """Every nvidia-smi run so far was started by the server process itself: lmw on the
    lmw target (so never its Python child, which must ask lmw instead), the uvicorn
    process on the python target."""
    callers = fake_gpu_callers(server)
    assert callers, "the fake nvidia-smi never ran"
    assert set(callers) == {server.proc.pid}, (server.which, server.proc.pid, callers)


def _system_gpus_from_snapshot(snapshot: dict[str, Any], allowed: list[int]) -> dict[str, Any]:
    """The /api/system/gpus body (without ``probed_at``) that the Python route builds from
    ``snapshot`` (a ``gpu/snapshot`` result) on a server that runs no model: every holder
    is ``external``. Built with the route's own helpers."""
    from app.system.gpu import architecture_for, snapshot_from_json
    from app.system.routes_gpus import _telemetry_payload, _topology_payload

    snap = snapshot_from_json(snapshot)
    index_of = {g.uuid: g.index for g in snap.gpus}
    holders: dict[int, list[dict[str, Any]]] = {g.index: [] for g in snap.gpus}
    for app in snap.apps:
        holders[index_of[app.gpu_uuid]].append(
            {
                "pid": app.pid,
                "memory_mib": app.memory_mib,
                "process": app.process_name,
                "kind": "external",
                "model_id": None,
                "label": None,
            }
        )
    return {
        "probe_error": snap.probe_error,
        "gpus": [
            {
                "index": g.index,
                "name": g.name,
                "memory_total_mib": g.memory_total_mib,
                "memory_used_mib": g.memory_used_mib,
                "memory_free_mib": g.memory_free_mib,
                "utilization_pct": g.utilization_pct,
                "compute_cap": g.compute_cap,
                "architecture": architecture_for(g.compute_cap),
                "telemetry": _telemetry_payload(g),
                "holders": sorted(holders[g.index], key=lambda h: h["memory_mib"], reverse=True),
            }
            for g in snap.gpus
        ],
        "topology": _topology_payload(snap.topology),
        "allowed_indices": allowed,
    }


def test_setup_gpus_two_cards(gpu_server: GpuServerFactory) -> None:
    server = gpu_server(TWO_CARDS)
    r = _get(server, "/api/setup/gpus")
    assert r.status_code == 200, r.text
    # The route's response_model (GpuInfoOut) drops the fields it does not declare
    # (power_w), so the body is gpu/gpus cut down to its fields.
    from app.setup.routes_api import GpuInfoOut

    fields = set(GpuInfoOut.model_fields)
    expected = [
        {k: v for k, v in g.items() if k in fields} for g in gpu_expected(TWO_CARDS)["gpu/gpus"]
    ]
    assert len(expected) == 2
    assert r.json() == expected


def test_healthz_gpu_after_probe(gpu_server: GpuServerFactory) -> None:
    server = gpu_server(TWO_CARDS)
    # The probe that records the health (and what the test above already ran).
    assert _get(server, "/api/setup/gpus").status_code == 200
    gpu = _healthz_gpu(server)
    assert gpu["state"] == "ok"
    assert gpu["error"] is None
    assert isinstance(gpu["since"], int | float), gpu
    assert isinstance(gpu["checked_at"], int | float), gpu
    _assert_probed_by_the_server(server)


def test_system_gpus_two_cards(gpu_server: GpuServerFactory) -> None:
    server = gpu_server(TWO_CARDS)
    r = _get(server, "/api/system/gpus", admin_headers(server))
    assert r.status_code == 200, r.text
    body = r.json()
    assert isinstance(body.pop("probed_at"), str)
    # Holder pid 4242 is no model's, so "external"; setup allowed both cards.
    expected = _system_gpus_from_snapshot(gpu_expected(TWO_CARDS)["gpu/snapshot"], [0, 1])
    assert expected["gpus"][0]["holders"][0]["pid"] == 4242
    assert body == expected
    _assert_probed_by_the_server(server)


def test_system_info_matches_python_on_this_host(
    gpu_server: GpuServerFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cpu/ram/os/docker slots are this host's, so the oracle is Python's own collector
    run here, standalone, with the server's PATH and case (same fake nvidia-smi)."""
    server = gpu_server(TWO_CARDS)
    body = _get(server, "/api/system/info", admin_headers(server))
    assert body.status_code == 200, body.text
    _assert_probed_by_the_server(server)

    monkeypatch.delenv("VW_BEHIND_LMW", raising=False)
    for key, value in gpu_case_env(TWO_CARDS).items():
        monkeypatch.setenv(key, value)
    from app.system.system_info import collect_system_info

    expected = collect_system_info()
    assert len(expected["gpus"]) == 2, expected
    assert body.json() == expected


def test_starts_and_reports_absent_without_nvidia(gpu_server: GpuServerFactory) -> None:
    """Review Focus 1: no nvidia-smi on PATH and no libnvidia-ml (VW_GPU_PROBE=auto, so NVML
    is tried first): the server is up and says so instead of failing."""
    fresh = gpu_server("smi_absent")
    r = _get(fresh, "/api/setup/gpus")
    assert r.status_code == 200, r.text
    assert r.json() == []
    gpu = _healthz_gpu(fresh)
    assert (gpu["state"], gpu["error"]) == ("absent", "nvidia-smi not found")
    if fresh.which == "lmw":
        # lmw probed, not its child: the operators' log line is lmw's.
        line = "lmw: GPU telemetry absent: nvidia-smi not found (CPU-only host?)"
        assert line in fresh.log.read_text(errors="replace")

    # The wizard cannot pass its GPU step on this host, so the admin comes from the env.
    server = gpu_server("smi_absent", bootstrap_admin=True)
    r = _get(server, "/api/system/gpus", admin_headers(server))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["probe_error"] == "nvidia-smi not found"
    assert body["gpus"] == []
    assert body["topology"] is None


def test_failing_driver_reported(gpu_server: GpuServerFactory) -> None:
    error = gpu_expected("smi_exit_255")["health"]["error"]
    assert error == "nvidia-smi exit 255: Failed to initialize NVML: Unknown Error"
    server = gpu_server("smi_exit_255", bootstrap_admin=True)
    r = _get(server, "/api/system/gpus", admin_headers(server))
    assert r.status_code == 200, r.text
    assert r.json()["probe_error"] == error
    assert r.json()["gpus"] == []
    gpu = _healthz_gpu(server)
    assert (gpu["state"], gpu["error"]) == ("failing", error)
    _assert_probed_by_the_server(server)


def test_internal_api_not_on_public_port(server: Server) -> None:
    """The internal API has a listener of its own (127.0.0.1:0); on the public port
    /internal/... is an unknown path that goes to Python and gets Python's 404."""
    if contract_target() != "lmw":
        pytest.skip("lmw target only")
    unknown = _get(server, "/no-such-path/internal-contract")
    assert unknown.status_code == 404
    for headers in (None, {"Authorization": "Bearer " + "0" * 64}):
        r = _get(server, "/internal/v1/gpu/snapshot", headers)
        assert r.status_code == 404, r.text
        assert r.json() == unknown.json() == {"detail": "Not Found"}
        assert r.headers["content-type"] == unknown.headers["content-type"]
