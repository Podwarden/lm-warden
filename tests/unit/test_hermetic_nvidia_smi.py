"""The GPU probe never reaches the host from a unit test.

A host with /usr/bin/nvidia-smi but no working driver (a CPU-only build host: it
exits 9, "Failed to initialize NVML") once made the probe report 'failing' and
nulled vram/util/power in the stats tests. lmw is now the only GPU reader: the
app runs no nvidia-smi itself, and the unit suite has no lmw, so every GPU read
degrades and the probe state is the autouse fixture's 'unknown' (tests/conftest.py).

These tests pin that without trusting the autouse fixture itself: a
PATH-installed nvidia-smi that fails must NOT change what a test observes.
"""

import asyncio
import os
import stat


def test_a_failing_nvidia_smi_on_path_does_not_reach_a_test(tmp_path, monkeypatch):
    # A fake nvidia-smi that answers like a driverless host's: NVML error on stdout,
    # exit 9, and a mark left behind. Whatever PATH is, no GPU read runs it.
    import app.system.gpu as gpu

    bindir = tmp_path / "bin"
    bindir.mkdir()
    mark = tmp_path / "ran"
    fake = bindir / "nvidia-smi"
    fake.write_text(
        f'#!/bin/sh\ntouch "{mark}"\necho "Failed to initialize NVML: Unknown Error"\nexit 9\n'
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")

    assert asyncio.run(gpu.query_gpus()) == []
    snap = asyncio.run(gpu.query_gpu_snapshot())
    assert snap.gpus == []
    assert snap.probe_error == "GPU probe unavailable: LMW_INTERNAL_URL not set"
    assert not mark.exists()
    h = gpu.gpu_probe_health()
    assert h.state == "unknown"
    assert h.error is None


def test_the_probe_state_starts_unknown_in_every_test():
    # The fixture resets the tracker before and after each test, so no test
    # inherits another test's probe result.
    import app.system.gpu as gpu

    h = gpu.gpu_probe_health()
    assert h.state == "unknown"
    assert h.checked_at is None


def test_an_optional_probe_leaves_the_state_alone():
    # A read lmw did not answer leaves the tracker as it was: only an answer's
    # envelope moves it (app/system/lmw_internal.py).
    import app.system.gpu as gpu

    gpu._gpu_probe_health = gpu.GpuProbeHealth(state="ok", since=1.0, checked_at=2.0)
    assert asyncio.run(gpu.query_gpus()) == []
    h = gpu.gpu_probe_health()
    assert (h.state, h.since, h.checked_at) == ("ok", 1.0, 2.0)
