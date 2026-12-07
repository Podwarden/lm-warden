"""lmw as a process: it lives and dies with the Python app, and adds no measurable latency.

The child-death, shutdown and overhead tests are about lmw itself and skip under the python
target; the keep-alive pin holds for both.
"""

from __future__ import annotations

import http.client
import inspect
import os
import re
import signal
import statistics
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import uvicorn

if TYPE_CHECKING:
    from tests.contract.conftest import Server

REPO = Path(__file__).resolve().parents[2]
STARTUP_LINE = re.compile(rb"lmw: python app on 127\.0\.0\.1:(\d+)")


def _require_lmw() -> None:
    if os.environ.get("LMW_CONTRACT_TARGET", "python") != "lmw":
        pytest.skip("lmw target only")


def _children(pid: int) -> list[int]:
    """The pids whose parent is `pid` (from /proc: the deps image has no procps)."""
    found = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        # pid (comm) state ppid ...: comm may hold spaces and parentheses.
        fields = text[text.rindex(")") + 2 :].split()
        if int(fields[1]) == pid:
            found.append(int(stat.parent.name))
    return found


def _the_child(server: Server) -> int:
    kids = _children(server.proc.pid)
    assert len(kids) == 1, f"lmw {server.proc.pid} has children {kids}"
    return kids[0]


def test_child_death_exits_lmw(own_lmw: Server) -> None:
    # Review Focus 4: lmw exits with the app's status, it never answers 502 forever.
    child = _the_child(own_lmw)
    os.kill(child, signal.SIGKILL)
    killed = time.monotonic()
    code = own_lmw.proc.wait(timeout=5)
    took = time.monotonic() - killed
    assert took < 1.0, f"lmw took {took:.2f}s to exit"
    assert code != 0
    assert code == 128 + signal.SIGKILL, own_lmw.log.read_text()[-2000:]


def test_sigterm_stops_the_app_and_lmw(own_lmw: Server) -> None:
    child = _the_child(own_lmw)
    own_lmw.proc.send_signal(signal.SIGTERM)
    # uvicorn shuts down gracefully, then re-raises the SIGTERM to die of it (older
    # uvicorns exited 0). lmw asked for that stop, so it exits 0, as Docker saw from
    # uvicorn as PID 1.
    code = own_lmw.proc.wait(timeout=30)
    assert code == 0, own_lmw.log.read_text()[-2000:]
    assert b"Application shutdown complete" in own_lmw.log.read_bytes()
    # lmw waited for (and so reaped) the app before it exited.
    assert not Path(f"/proc/{child}").exists()


def _ttfb_ms(conn: http.client.HTTPConnection) -> float:
    start = time.perf_counter()
    conn.request("GET", "/healthz")
    resp = conn.getresponse()  # returns once the status line and headers are in
    took = (time.perf_counter() - start) * 1000
    assert resp.status == 200
    resp.read()
    return took


def test_front_door_overhead(server: Server) -> None:
    # The front door adds under 1 ms to the median time to first byte.
    _require_lmw()
    match = STARTUP_LINE.search(server.log.read_bytes())
    assert match, "lmw did not log the python app's port"
    child_port = int(match.group(1))
    front_port = int(server.base_url.rsplit(":", 1)[1])

    front = http.client.HTTPConnection("127.0.0.1", front_port, timeout=10)
    direct = http.client.HTTPConnection("127.0.0.1", child_port, timeout=10)
    try:
        for _ in range(20):  # warm both connections and both code paths
            _ttfb_ms(front)
            _ttfb_ms(direct)
        via_lmw, straight = [], []
        for _ in range(200):  # interleaved, so drift in the app hits both alike
            via_lmw.append(_ttfb_ms(front))
            straight.append(_ttfb_ms(direct))
    finally:
        front.close()
        direct.close()
    added = statistics.median(via_lmw) - statistics.median(straight)
    assert added < 1.0, (
        f"median TTFB via lmw {statistics.median(via_lmw):.3f} ms, "
        f"direct {statistics.median(straight):.3f} ms"
    )


def test_pool_idle_is_under_uvicorns_keep_alive() -> None:
    # lmw/src/forward.rs drops an idle upstream connection after POOL_IDLE so it never
    # reuses one uvicorn is about to close (default --timeout-keep-alive). lmw passes no
    # override (lmw/src/child.rs); this pins the two numbers together.
    source = (REPO / "lmw" / "src" / "forward.rs").read_text()
    match = re.search(r"const POOL_IDLE: Duration = Duration::from_secs\((\d+)\);", source)
    assert match, "POOL_IDLE not found in lmw/src/forward.rs"
    keep_alive = inspect.signature(uvicorn.Config).parameters["timeout_keep_alive"].default
    assert int(match.group(1)) < keep_alive


def test_version() -> None:
    _require_lmw()
    lmw_bin = os.environ.get("LMW_BIN")
    if not lmw_bin:
        pytest.skip("LMW_BIN is unset")
    out = subprocess.run([lmw_bin, "--version"], capture_output=True, text=True, check=True)
    assert re.fullmatch(r"lmw \d+\.\d+\.\d+ \(\S+\)\n", out.stdout), out.stdout
