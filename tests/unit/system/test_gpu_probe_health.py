"""GPU telemetry loss is reported, not rendered as an idle card (#255).

When a systemd reload revokes a container's GPU grant (#254), nvidia-smi in
the container fails with "Failed to initialize NVML: Unknown Error" while the
engine that already had the GPUs open keeps serving. lmw runs the probe and
records that state (lmw/src/gpu/health.rs); every answer of its internal API
carries it, and the app mirrors it for /healthz.
"""

import httpx
import pytest

from app.system import lmw_internal, system_info

FAILING = {
    "state": "failing",
    "error": "nvidia-smi exit 255: Failed to initialize NVML: Unknown Error",
    "since": 10.0,
    "checked_at": 20.0,
}


@pytest.fixture
def behind_failing_lmw(monkeypatch: pytest.MonkeyPatch) -> None:
    """lmw's internal API, answering every call with no cards and a failing probe."""
    monkeypatch.setenv("LMW_INTERNAL_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("LMW_INTERNAL_SECRET", "cd" * 32)
    lmw_internal.take_env()
    monkeypatch.setattr(
        lmw_internal,
        "_transport",
        httpx.MockTransport(
            lambda req: httpx.Response(200, json={"result": [], "gpu_probe_health": FAILING})
        ),
    )


def test_healthz_stays_200_and_carries_the_gpu_state(behind_failing_lmw, client):
    # The mirror is fed by the envelope of an answered call.
    assert system_info.collect_gpus() == []
    r = client.get("/healthz")
    # Liveness must not fail over telemetry: a restart would kill a
    # still-serving engine.
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["gpu"]["state"] == "failing"
    assert body["gpu"]["error"] == "nvidia-smi exit 255: Failed to initialize NVML: Unknown Error"
