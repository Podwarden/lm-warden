"""A broken MLX load fails in seconds, not load_stall_timeout_s (BACKLOG-macos P5).

mlx_lm.server does not exit when its model fails to load: the load runs on a
background generation thread, which logs one ``mlx_lm.server generation thread
died: ...`` line and dies, while the HTTP server keeps answering 503 on
/health. Before the fail-fast the warden waited the full stall timeout
(1200 s) to give such a load up.

This drives the REAL engine on a broken COPY of the smoke model (every file
copied except the weights, which are replaced by random bytes -- the source
dir is only read) and reads its log line by line through the Python matcher
``fatal_mlx_load_line``, the fatal-line rule lmw's load runner gives up on
(``lmw/tests/load_progress_golden.rs::fatal_give_up_verdict`` holds lmw to it
over the frozen ``expected/policy/fatal_verdict.json``). Then it builds
last_error the way the load path's give-up handler does. It proves, on Apple
silicon:

* the engine's real output carries a line the matcher accepts, within 60 s of
  spawn;
* the engine is still alive and still answering 503 at that point -- the
  engine would never have ended this load on its own;
* last_error carries the engine's own fatal line and the log tail.

Same prerequisites and skips as test_mlx_live_smoke.py (darwin/arm64, mlx_lm
importable, LMW_MLX_SMOKE_MODEL a directory of MLX weights). A SKIP is not
green.
"""

from __future__ import annotations

import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.integration.test_mlx_live_smoke import (
    _free_port,
    _launch,
    _log_tail,
    _skip_if_no_mlx,
    _SmokeModel,
    _terminate,
)

pytestmark = [pytest.mark.macos, pytest.mark.live]

_FAIL_FAST_BUDGET_S = 60.0


def _health_status(url: str) -> int:
    """The /health status code, 503 included (the smoke's _http_get folds
    every HTTPError into 0, and 503 is the very answer this test needs)."""
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0


def _broken_copy(src: Path, dst: Path) -> None:
    """Copy the model's top-level files into ``dst``, replacing every
    ``*.safetensors`` with 4 KiB of random bytes. Never writes under ``src``."""
    dst.mkdir()
    weights = 0
    for f in sorted(src.iterdir()):
        if not f.is_file():
            continue
        if f.suffix == ".safetensors":
            (dst / f.name).write_bytes(os.urandom(4096))
            weights += 1
        else:
            shutil.copy2(f, dst / f.name)
    assert weights, f"{src} has no *.safetensors to corrupt -- not an MLX model dir"


def _first_fatal_line(log_path: Path, proc, budget_s: float) -> tuple[str, float, bool] | None:
    """Poll the engine log until a line passes ``fatal_mlx_load_line``: that
    line's fatal words, the seconds since ``budget_s`` started, and whether the
    engine was still alive. None when the budget runs out first."""
    from app.runtime.backends.mlx.diagnostics import fatal_mlx_load_line

    t0 = time.monotonic()
    while time.monotonic() - t0 < budget_s:
        try:
            text = log_path.read_bytes().decode("utf-8", "replace")
        except OSError:
            text = ""
        for line in text.splitlines():
            found = fatal_mlx_load_line(line)
            if found is not None:
                return found, time.monotonic() - t0, proc.poll() is None
        time.sleep(0.5)
    return None


def test_corrupt_weights_fail_fast_with_the_tail(tmp_path, monkeypatch):
    _skip_if_no_mlx()
    from app.models.routes_api import _fatal_load_suffix
    from app.runtime.backends import registry
    from app.runtime.backends.mlx import MlxBackend
    from app.runtime.backends.paths import ResolvedModelPaths

    # The route resolves the diagnosis grammar through the registry; make sure
    # this process's registry serves the row's backend whatever the profile.
    monkeypatch.setitem(registry._BACKENDS, "mlx", MlxBackend())

    broken = tmp_path / "broken-model"
    _broken_copy(Path(os.environ["LMW_MLX_SMOKE_MODEL"]), broken)

    model = _SmokeModel(id="mlx-fail-fast")
    port = _free_port()
    backend = MlxBackend()
    resolved = ResolvedModelPaths(model_path=str(broken), snapshot_dir=str(broken))
    plan = backend.plan(model, port=port, bind_host="127.0.0.1", resolved=resolved)
    health = backend.health_url("127.0.0.1", port)

    settings = SimpleNamespace(logs_dir=tmp_path / "logs")
    settings.logs_dir.mkdir()
    log_path = settings.logs_dir / f"{model.id}.log"

    proc = _launch(plan.argv, plan.env, log_path)
    try:
        got = _first_fatal_line(log_path, proc, _FAIL_FAST_BUDGET_S)
        if got is None:
            pytest.fail(
                f"no fatal load line within {_FAIL_FAST_BUDGET_S:.0f}s of spawn "
                f"(exit={proc.poll()}):\n{_log_tail(log_path)}"
            )
        fatal, elapsed, alive = got
        assert "mlx_lm.server generation thread died:" in fatal
        assert elapsed < _FAIL_FAST_BUDGET_S
        assert alive, "the engine exited on its own -- the fail-fast proved nothing"
        # The fatal line lands before the HTTP server binds, so /health may not
        # answer yet AT the give-up. Teeth for "the engine would never have
        # ended this load itself": it comes up answering 503 and stays alive.
        code = 0
        deadline = time.monotonic() + 15.0
        while code != 503 and time.monotonic() < deadline:
            code = _health_status(health)
            if code != 503:
                time.sleep(0.5)
        assert code == 503, f"/health answered {code}, expected the load-failed 503"
        assert proc.poll() is None, "the engine exited on its own after the fatal line"

        # lmw's runner gives up with this reason (load_progress_golden.rs
        # fatal_give_up_verdict); the warden appends the fatal suffix.
        reason = f"engine load failed and the engine will not recover ({fatal})"
        last_error = f"{reason} — gave up; engine stopped and GPUs released" + _fatal_load_suffix(
            settings, model.id, "mlx"
        )
        assert "--- engine log tail ---" in last_error
        assert "load_safetensors" in last_error
        print(
            f"mlx fail-fast: pid={proc.pid} port={port} fatal_after={elapsed:.1f}s "
            f"alive={alive} health={code}\n"
            f"last_error:\n{last_error}"
        )
    finally:
        _terminate(proc)
