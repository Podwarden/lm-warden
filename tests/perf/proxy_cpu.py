#!/usr/bin/env python3
"""CPU per request and TTFB overhead of the /v1 data plane: the baseline harness.

Starts its own engine server (tests/contract/v1/harness.py: ``open_dataplane``) with the fake
engine in script mode, plays one scripted stream per request (a ~300 KB prompt, an SSE reply of
``--reply-kb``) and records two numbers:

* CPU per request: utime+stime of ``lmw`` and its descendants (the Python child included, the
  engines excluded), before and after the measured requests, over N. Needs /proc (Linux).
* TTFB overhead: time to the first body byte through the server, minus the same request sent
  straight to the engine port with the same script. One client, keep-alive, the two alternate so
  drift hits both alike.

``VW_DATA_PLANE`` names the data plane in the output (default ``python``), so a later slice
re-runs this same command. No pass or fail bar, and not in CI. Run it in the deps image:

    LMW_CONTRACT_TARGET=lmw LMW_BIN=/app/lmw/target/release/lmw \\
    LMW_MIGRATE_BIN=/app/lmw/target/release/lmw-migrate \\
        python tests/perf/proxy_cpu.py --out tests/perf/baseline/python.json

(the variables ``make dataplane-goldens`` sets, inside the deps image).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: Frames per reply: each is one flushed write at the engine.
FRAME_BYTES = 1024
#: Request pairs (via + direct) per posted script: the fake refuses a request body over 1 MB.
BATCH = 5


def _read_stat(path: Path) -> tuple[int, int, int] | None:
    """``(ppid, utime, stime)`` from a /proc/<pid>/stat, or None if it is gone or unreadable."""
    try:
        text = path.read_text()
    except OSError:
        return None
    # The comm field is parenthesised and may hold spaces: split after the last ')'.
    fields = text[text.rindex(")") + 2 :].split()
    try:
        return int(fields[1]), int(fields[11]), int(fields[12])
    except (IndexError, ValueError):
        return None


def _process_table(proc_root: Path) -> dict[int, tuple[int, int, int]]:
    table: dict[int, tuple[int, int, int]] = {}
    for entry in proc_root.iterdir():
        if entry.name.isdigit():
            st = _read_stat(entry / "stat")
            if st is not None:
                table[int(entry.name)] = st
    return table


class ProcessSetChanged(RuntimeError):
    """The processes whose CPU is counted are not the ones the window began with."""


def sample(
    root_pid: int,
    exclude: set[int],
    proc_root: Path | str = "/proc",
    clk_tck: int | None = None,
) -> tuple[float, set[int]]:
    """``(cpu_s, pids)``: utime+stime, in seconds, of ``root_pid`` and its descendants minus the
    subtrees of ``exclude``, and the pids that sum covers. Only live processes count (a reaped
    child's time is not in the parent's utime), so a window must see the same pids at both ends:
    ``check_window``."""
    tck = clk_tck or os.sysconf("SC_CLK_TCK")
    table = _process_table(Path(proc_root))
    if root_pid not in table:
        raise ProcessSetChanged(f"root pid {root_pid} is not running")
    children: dict[int, list[int]] = {}
    for pid, (ppid, _, _) in table.items():
        children.setdefault(ppid, []).append(pid)
    ticks = 0
    pids: set[int] = set()
    stack = [root_pid]
    while stack:
        pid = stack.pop()
        if pid in exclude or pid not in table:
            continue
        pids.add(pid)
        ticks += table[pid][1] + table[pid][2]
        stack.extend(children.get(pid, []))
    return ticks / tck, pids


def tree_cpu_s(
    root_pid: int,
    exclude: set[int],
    proc_root: Path | str = "/proc",
    clk_tck: int | None = None,
) -> float:
    """``sample``'s CPU seconds. Raises ``ProcessSetChanged`` when the root is gone."""
    return sample(root_pid, exclude, proc_root, clk_tck)[0]


def check_window(pids0: set[int], engines0: set[int], pids1: set[int], engines1: set[int]) -> None:
    """Fails when a counted pid vanished or appeared, or the engine set changed, in the window."""
    if engines0 != engines1:
        raise ProcessSetChanged(
            f"the engine pids changed: {sorted(engines0)} -> {sorted(engines1)}"
        )
    gone, new = sorted(pids0 - pids1), sorted(pids1 - pids0)
    if gone or new:
        raise ProcessSetChanged(
            f"the counted processes changed during the window: vanished {gone}, new {new}; "
            "their CPU is not in the figure"
        )


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, ``q`` in [0, 100]."""
    if not values:
        raise ValueError("percentile of no values")
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def _pcts(values_s: list[float]) -> dict[str, float]:
    return {"p50": percentile(values_s, 50) * 1000, "p99": percentile(values_s, 99) * 1000}


def summarise(
    cpu_s: float, n: int, ttfb_via: list[float], ttfb_direct: list[float]
) -> dict[str, Any]:
    """The measured fields: CPU in ms per request, and TTFB (inputs in seconds) in ms."""
    via, direct = _pcts(ttfb_via), _pcts(ttfb_direct)
    return {
        "cpu_ms_per_request": cpu_s / n * 1000,
        "ttfb_ms": {
            "via": via,
            "direct": direct,
            "overhead": {q: via[q] - direct[q] for q in via},
        },
    }


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    # aarch64 /proc/cpuinfo has no model name: say what is known.
    return f"{platform.machine()} (no model name in /proc/cpuinfo)"


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _script(reply_kb: int) -> str:
    """One scripted SSE reply: ``reply_kb`` of content frames, a usage frame and [DONE]."""
    head = json.dumps({"status": 200, "headers": [["Content-Type", "text/event-stream"]]})
    pad = "x" * (FRAME_BYTES - 90)
    lines = [head]
    frames = max(1, reply_kb)
    for i in range(frames):
        chunk = {
            "id": "cmpl-perf",
            "object": "chat.completion.chunk",
            "model": "contract-v1",
            "choices": [{"index": 0, "delta": {"content": pad}, "finish_reason": None}],
        }
        if i == 0:
            chunk["choices"][0]["delta"] = {"role": "assistant", "content": pad}
        lines.append(json.dumps({"write": f"data: {json.dumps(chunk)}\n\n"}))
    usage = {
        "id": "cmpl-perf",
        "object": "chat.completion.chunk",
        "model": "contract-v1",
        "choices": [],
        "usage": {
            "prompt_tokens": 75000,
            "completion_tokens": frames,
            "total_tokens": 75000 + frames,
        },
    }
    lines.append(json.dumps({"write": f"data: {json.dumps(usage)}\n\n"}))
    lines.append(json.dumps({"write": "data: [DONE]\n\n"}))
    return "\n".join(lines) + "\n"


def _prompt(prompt_kb: int) -> str:
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
    return (words * (prompt_kb * 1024 // len(words) + 1))[: prompt_kb * 1024]


def _engine_pids(engine_port: int) -> set[int]:
    """The fake engine: the process started as ``<shim> serve ... --served-model-name ... --port
    <engine_port>`` (tests/contract/fake_engine_shim.py runs the fake in that process)."""
    out: set[int] = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"--served-model-name" in argv and str(engine_port).encode() in argv:
            out.add(int(entry.name))
    return out


def _first_byte_s(client: Any, url: str, headers: dict[str, str], content: bytes) -> float:
    """Seconds from sending the request to the first non-empty body chunk; the body is drained."""
    t0 = time.perf_counter()
    first: float | None = None
    with client.stream("POST", url, headers=headers, content=content) as r:
        if r.status_code != 200:
            raise RuntimeError(f"{url}: HTTP {r.status_code}: {r.read()[:300]!r}")
        for chunk in r.iter_raw():
            if chunk and first is None:
                first = time.perf_counter() - t0
    if first is None:
        raise RuntimeError(f"{url}: no body bytes")
    return first


def main(argv: list[str] | None = None, proc_root: Path | str = "/proc") -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--prompt-kb", type=int, default=300)
    ap.add_argument("--reply-kb", type=int, default=64)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--git-sha", default=None, help="when git cannot run here (a worktree in a container)"
    )
    args = ap.parse_args(argv)

    if not (Path(proc_root) / "self" / "stat").exists():
        print("CPU sampling needs /proc", file=sys.stderr)
        return 2

    import httpx

    from tests.contract.v1.harness import TempfileDirs, db_select, make_key, open_dataplane

    body = json.dumps(
        {
            "model": "contract-v1",
            "stream": True,
            "messages": [{"role": "user", "content": _prompt(args.prompt_kb)}],
        }
    ).encode()
    script = _script(args.reply_kb)
    json_h = {"Content-Type": "application/json"}

    with tempfile.TemporaryDirectory(prefix="perf-") as root:
        with open_dataplane(TempfileDirs(Path(root))) as dp:
            key = make_key(dp, "perf")
            via_url = f"{dp.base}/v1/chat/completions"
            direct_url = f"http://127.0.0.1:{dp.engine_port}/v1/chat/completions"
            lmw_pid = dp.es.server.proc.pid
            engines = _engine_pids(dp.engine_port)
            if not engines:
                raise RuntimeError("no fake engine process found to exclude from the CPU sample")

            def post_script(pairs: int) -> None:
                # The queue pops one response per request: one for each side of each pair.
                r = httpx.post(
                    f"http://127.0.0.1:{dp.engine_port}/_fake/script",
                    content=(script * (2 * pairs)).encode(),
                    timeout=60,
                )
                r.raise_for_status()

            via_s: list[float] = []
            direct_s: list[float] = []
            pair_no = 0

            def settle(rows: int) -> None:
                """Waits until the history writer (a 1 s batch) has ``rows`` rows: the via
                requests so far, so no flush lands on the wrong side of a sample."""
                deadline = time.monotonic() + 30.0
                n = -1
                while time.monotonic() < deadline:
                    n = db_select(dp.db, "SELECT COUNT(*) FROM request_history", ())[0][0]
                    if n >= rows:
                        return
                    time.sleep(0.2)
                raise RuntimeError(f"history has {n} rows, want {rows}, after 30 s")

            with httpx.Client(timeout=120) as client:

                def run(pairs: int, record: bool) -> None:
                    nonlocal pair_no
                    done = 0
                    while done < pairs:
                        k = min(BATCH, pairs - done)
                        post_script(k)
                        for _ in range(k):
                            # Alternate which side goes first, so a position effect hits both.
                            if pair_no % 2 == 0:
                                v = _first_byte_s(client, via_url, {**key.headers, **json_h}, body)
                                d = _first_byte_s(client, direct_url, json_h, body)
                            else:
                                d = _first_byte_s(client, direct_url, json_h, body)
                                v = _first_byte_s(client, via_url, {**key.headers, **json_h}, body)
                            pair_no += 1
                            if record:
                                via_s.append(v)
                                direct_s.append(d)
                        done += k

                run(args.warmup, record=False)
                settle(args.warmup)
                try:
                    cpu0, pids0 = sample(lmw_pid, engines)
                    run(args.requests, record=True)
                    settle(args.warmup + args.requests)
                    cpu1, pids1 = sample(lmw_pid, engines)
                    check_window(pids0, engines, pids1, _engine_pids(dp.engine_port))
                except ProcessSetChanged as e:
                    print(f"perf run invalid: {e}", file=sys.stderr)
                    return 3

    # CPU covers the via requests only (the direct ones never touch lmw).
    result = {
        "data_plane": os.environ.get("VW_DATA_PLANE", "python"),
        # The checkout the run started from: the base of the commit that adds this harness.
        "git_sha": args.git_sha or _git_sha(),
        "provisional": True,
        "host": {
            "cpu": _cpu_model(),
            "nproc": os.cpu_count(),
            "kernel": platform.release(),
            "load_avg": [round(x, 2) for x in os.getloadavg()],
        },
        "requests": args.requests,
        "prompt_kb": args.prompt_kb,
        "reply_kb": args.reply_kb,
        **summarise(cpu1 - cpu0, args.requests, via_s, direct_s),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
