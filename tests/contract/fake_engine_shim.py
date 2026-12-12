"""A fake ``vllm`` for the engine contract tests: tests/fakes/fake_vllm.py behind a shim.

The engine's environment is curated (``build_subprocess_env``: ``PATH`` is fixed to
``/usr/local/bin:/usr/bin:/bin``, ``VW_FAKE_*`` never passes), so the shim cannot be
found on ``PATH`` and cannot be tuned through the environment. Instead each test writes
a bundled engine install, ``<engines root>/<pin>/bin/vllm`` (``VW_ENGINES_ROOT``, see
app/runtime/backends/vllm/engines.py), and a model row pinned to it launches it by its
absolute path. The shim embeds the path of a JSON knob file the test writes before the
load, read at every start:

* ``ignore_term``: the engine ignores SIGTERM;
* ``spawn_worker``: the engine starts a worker in its process group;
* ``env_dump``: a path; the engine writes its environment and open fds there at start;
* ``identity``: what the engine's ``GET /_fake/identity`` answers (a per-server token);
* ``exit_code``: the code ``mode=exit`` exits with (``VW_FAKE_EXIT_CODE``);
* ``tokenize``: the engine answers ``POST /tokenize`` (``VW_FAKE_TOKENIZE``); off, it 404s;
* ``start_delay_s``: the engine sleeps this long before it listens (slow to come up);
* ``log_lines``: ``[[at_s, line], ...]``: each line is written to the engine's stdout (the
  engine log) ``at_s`` seconds after the start, in order, whatever else the engine is
  doing (also during ``start_delay_s``). Use real line shapes (tests/fixtures/engine_logs)
  so the load-progress parser recognises them;
* ``health_status``: what ``/health`` answers until ``healthy_after_s`` (503: never
  healthy when ``healthy_after_s`` is unset);
* ``healthy_after_s``: ``/health`` answers 200 from this many seconds after the start
  (with ``health_status`` 503 by default before then): listening, not yet healthy;
* ``exit_after_s``: the engine exits with ``exit_code`` (default 1) this many seconds
  after the start, whatever it is doing;
* ``orphan_worker``: ``{"apps_file": path, "tag": str}``: at start the engine forks a
  worker whose argv reads ``VLLM::Worker_TP0 <tag>``, in the engine's session but its
  own process group (a group kill of the engine misses it; only its session names the
  engine), and appends the worker's pid to ``apps_file`` (the fake nvidia-smi's
  ``LMW_FAKE_GPU_APPS``), so the worker is a GPU compute app. It outlives the engine.

The fake runs in the shim's own process (``runpy``, no exec), so the engine pid is the
pid the server spawned and its argv still names the shim. The test interpreter and its
``sys.path`` are embedded too: the engine has no ``HOME`` and no ``PYTHONPATH``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

FAKE_VLLM = Path(__file__).resolve().parents[1] / "fakes" / "fake_vllm.py"

_SHIM = """#!{python}
import json, os, runpy, sys, threading, time

sys.path[:0] = {paths!r}
knobs = {{}}
if os.path.exists({knobs!r}):
    with open({knobs!r}) as f:
        knobs = json.load(f)
argv = sys.argv[1:]


def flag(name):
    return argv[argv.index(name) + 1] if name in argv else None


args = ["--port", flag("--port"), "--served-model-name", flag("--served-model-name")]
if knobs.get("ignore_term"):
    args.append("--ignore-term")
if knobs.get("spawn_worker"):
    args.append("--spawn-worker")
if knobs.get("env_dump"):
    args += ["--env-dump", knobs["env_dump"]]
if knobs.get("identity"):
    args += ["--identity", knobs["identity"]]
if "exit_code" in knobs:
    os.environ["VW_FAKE_EXIT_CODE"] = str(knobs["exit_code"])
if "tokenize" in knobs:
    os.environ["VW_FAKE_TOKENIZE"] = "1" if knobs["tokenize"] else "0"
started = time.monotonic()
if knobs.get("orphan_worker"):
    import subprocess

    ow = knobs["orphan_worker"]
    w = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3600)", "VLLM::Worker_TP0", ow["tag"]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        process_group=0,
    )
    with open(ow["apps_file"], "a") as f:
        f.write("%d\\n" % w.pid)


def after(at_s, fn):
    def run():
        time.sleep(max(0.0, started + float(at_s) - time.monotonic()))
        fn()

    threading.Thread(target=run, daemon=True).start()


def write_lines():
    for at_s, line in knobs.get("log_lines", []):
        time.sleep(max(0.0, started + float(at_s) - time.monotonic()))
        os.write(1, (line + "\\n").encode())


def healthy():
    import urllib.request

    req = urllib.request.Request(
        "http://127.0.0.1:%s/_fake/knobs" % flag("--port"),
        data=json.dumps({{"health_status": 200}}).encode(),
        headers={{"Content-Type": "application/json"}},
    )
    for _ in range(100):
        try:
            urllib.request.urlopen(req, timeout=2).read()
            return
        except OSError:
            time.sleep(0.1)


if knobs.get("log_lines"):
    threading.Thread(target=write_lines, daemon=True).start()
if "health_status" in knobs or "healthy_after_s" in knobs:
    os.environ["VW_FAKE_HEALTH_STATUS"] = str(knobs.get("health_status", 503))
if "healthy_after_s" in knobs:
    after(knobs["healthy_after_s"], healthy)
if "exit_after_s" in knobs:
    after(knobs["exit_after_s"], lambda: os._exit(int(knobs.get("exit_code", 1))))
if knobs.get("start_delay_s"):
    time.sleep(float(knobs["start_delay_s"]))
sys.argv = [{fake!r}, *args]
runpy.run_path({fake!r}, run_name="__main__")
"""


def write_shim(engines_root: Path, pin: str) -> tuple[Path, Path]:
    """Writes ``<engines_root>/<pin>/bin/vllm``; returns (its path, its knob file path).
    The knob file is not written: an absent file means every knob off."""
    bin_dir = engines_root / pin / "bin"
    bin_dir.mkdir(parents=True)
    knobs = engines_root / pin / "knobs.json"
    shim = bin_dir / "vllm"
    shim.write_text(
        _SHIM.format(
            python=sys.executable,
            paths=[p for p in sys.path if p],
            knobs=str(knobs),
            fake=str(FAKE_VLLM),
        )
    )
    shim.chmod(0o755)
    return shim, knobs


def set_knobs(knob_file: Path, **knobs: Any) -> None:
    """The knobs the next start of the shim reads."""
    knob_file.write_text(json.dumps(knobs))
