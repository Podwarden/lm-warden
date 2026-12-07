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
* ``exit_code``: the code ``mode=exit`` exits with (``VW_FAKE_EXIT_CODE``).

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
import json, os, runpy, sys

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
if "exit_code" in knobs:
    os.environ["VW_FAKE_EXIT_CODE"] = str(knobs["exit_code"])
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
