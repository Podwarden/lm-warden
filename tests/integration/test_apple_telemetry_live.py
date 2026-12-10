"""Live Apple telemetry on a real Apple Silicon host (Metal design s8).

The unit tests feed the parsers fixture text; this runs the *same* reader
against the real host so the M1 actually gets proven, not just the format. The
memory and ioreg readings are lmw's now, and their live tests are Rust
(lmw/src/gpu/apple/tests.rs: ``memory_pressure_reads_the_real_host``,
``ioreg_agx_parses_the_real_host``).

No model is loaded — no live-model lock is needed. Skips (not fails) off
darwin/arm64, where libproc does not exist.

All imports sit inside the test functions: a module-level import of a name
that predates p6b-p6d would ImportError the whole file on such a base and
collect nothing, red for the wrong reason.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time

import pytest

pytestmark = [
    pytest.mark.macos,
    pytest.mark.skipif(
        platform.system() != "Darwin" or platform.machine() != "arm64",
        reason="live Apple telemetry needs a darwin/arm64 host (libproc proc_pid_rusage)",
    ),
]


def test_phys_footprint_self_and_dead_child():
    from app.system.apple import proc

    me = proc.phys_footprint(os.getpid())
    assert (
        isinstance(me, int) and me > 0
    ), f"own footprint should be a positive byte count on darwin, got {me!r}"

    # Cross-check against the OS's own `footprint` tool on an idle child (a
    # stable footprint, unlike this test process): the same counter, so the
    # two agree closely; a wrong struct field or offset would not.
    footprint_tool = shutil.which("footprint")
    assert footprint_tool is not None, "footprint not found on a darwin/arm64 host"
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        time.sleep(0.3)
        ours = proc.phys_footprint(sleeper.pid)
        report = subprocess.run(
            [footprint_tool, "-p", str(sleeper.pid)], capture_output=True, text=True
        ).stdout
    finally:
        sleeper.kill()
        sleeper.wait()
    m = re.search(r"Footprint: ([\d.]+) (B|KB|MB|GB)\b", report)
    assert m is not None, f"unparseable footprint output: {report[:200]!r}"
    theirs = float(m.group(1)) * {"B": 1, "KB": 2**10, "MB": 2**20, "GB": 2**30}[m.group(2)]
    assert isinstance(ours, int) and ours > 0
    assert 0.75 * theirs <= ours <= 1.25 * theirs, f"phys_footprint {ours} vs footprint {theirs}"

    # A process that exited: the pid is valid but proc_pid_rusage must fail,
    # so the contract's None (never a stale number, never a raise) is what a
    # just-exited child returns. (subprocess.Popen, not run(): we need the
    # child's pid, and CompletedProcess does not keep it.)
    child = subprocess.Popen(["true"], stdout=subprocess.DEVNULL)
    assert child.wait() == 0
    dead = proc.phys_footprint(child.pid)
    assert dead is None, f"exited pid {child.pid} should read None, got {dead!r}"

    # The boundary just below the dead-pid arm: a non-positive pid is refused
    # before any libproc call, and so is pid 0.
    assert proc.phys_footprint(0) is None
    assert proc.phys_footprint(-1) is None
