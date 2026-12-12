"""Under memory-only, a bundled vLLM install's request-logging flag comes from its own CLI.

A bundled pin names an install, not a version: lmwarden.com's ``qwen4`` runs a vLLM main
build whose version (``0.1.dev26393+g...``) means nothing. So under memory-only and the local
driver, ``<engines root>/<pin>/bin/vllm serve --help`` decides: ``--enable-log-requests``
listed means logging is off by default (nothing added); only ``--disable-log-requests`` means
that flag is added; neither, a failure or a timeout refuses the load. The answer is cached per
binary path and mtime. Under ``stored`` nothing is probed and the argv is unchanged.
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.lens import text_policy
from app.runtime.backends import prompt_logging
from app.runtime.backends.prompt_logging import (
    VLLM_LOGGING_UNPROBED,
    PromptLoggingRefused,
    load_refusal,
    load_refusal_async,
)
from app.runtime.backends.vllm import engine_probe
from app.runtime.backends.vllm.args import build_vllm_args

MEMORY = "holder-memory:900"
QUIET = "--disable-log-requests"

ENABLE_HELP = "  --enable-log-requests, --no-enable-log-requests\n"
DISABLE_HELP = "  --disable-log-requests  Disable logging requests.\n"
NEITHER_HELP = "  --port PORT\n"
#: A recent vLLM: plain ``--help`` lists only the groups; ``--help=all`` lists every flag.
GROUPS_ONLY = "positional arguments:\n  Use --help=all to show all.\n  --port PORT\n"


def _engine(
    root: Path,
    pin: str,
    *,
    help_text: str = "",
    all_text: str | None = None,
    rc: int = 0,
    sleep: float = 0,
) -> tuple[Path, Path]:
    """A fake bundled install whose ``serve --help`` prints ``help_text`` (and ``serve
    --help=all`` prints ``all_text``, default the same). Every run appends a line to the
    returned counter file."""
    bin_dir = root / pin / "bin"
    bin_dir.mkdir(parents=True)
    calls = root / pin / "calls"
    (root / pin / "help").write_text(help_text)
    (root / pin / "help_all").write_text(help_text if all_text is None else all_text)
    script = bin_dir / "vllm"
    lines = [
        "#!/bin/sh",
        f'here="{root / pin}"',
        'echo "$*" >> "$here/calls"',
        f"sleep {sleep}" if sleep else ":",
        'if [ "$2" = "--help=all" ]; then cat "$here/help_all"; else cat "$here/help"; fi',
        f"exit {rc}",
    ]
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return script, calls


def _runs(calls: Path) -> list[str]:
    return calls.read_text().splitlines() if calls.exists() else []


def _row(pin: str, **over: Any) -> SimpleNamespace:
    base: dict[str, Any] = dict(
        id="qwen4",
        served_model_name="qwen4",
        hf_repo="Qwen/Qwen4",
        hf_revision=None,
        gpu_indices=[0],
        tensor_parallel_size=1,
        dtype=None,
        max_model_len=None,
        gpu_memory_utilization=0.9,
        trust_remote_code=False,
        extra_args=[],
        extra_env={},
        engine_vllm_version=pin,
        engine_channel=None,
        engine_image=None,
        backend="vllm",
    )
    base.update(over)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _fresh_cache():
    engine_probe.clear_cache()
    yield
    engine_probe.clear_cache()


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    r = tmp_path / "engines"
    monkeypatch.setenv("VW_ENGINES_ROOT", str(r))
    return r


@pytest.fixture
def memory(monkeypatch):
    monkeypatch.setenv(text_policy.ENV, MEMORY)


# ---- each outcome --------------------------------------------------------------


def test_enable_flag_means_nothing_added_and_qwen4_loads(root, memory):
    """The production regression: a pin named ``qwen4`` names no version, and loads."""
    _engine(root, "qwen4", help_text=ENABLE_HELP)
    model = _row("qwen4")
    assert load_refusal(model, "local") is None
    argv = build_vllm_args(model, port=10001, driver="local")
    assert QUIET not in argv
    assert "--enable-log-requests" not in argv


def test_disable_flag_only_adds_it(root, memory):
    _engine(root, "qwen4", help_text=DISABLE_HELP)
    model = _row("qwen4")
    assert load_refusal(model, "local") is None
    assert QUIET in build_vllm_args(model, port=10001, driver="local")


def test_recent_vllm_lists_flags_under_help_all(root, memory):
    script, calls = _engine(root, "qwen4", help_text=GROUPS_ONLY, all_text=ENABLE_HELP)
    model = _row("qwen4")
    assert load_refusal(model, "local") is None
    assert QUIET not in build_vllm_args(model, port=10001, driver="local")
    assert _runs(calls) == ["serve --help", "serve --help=all"]


def test_neither_flag_refuses(root, memory):
    script, _ = _engine(root, "qwen4", help_text=NEITHER_HELP)
    model = _row("qwen4")
    why = load_refusal(model, "local")
    assert why is not None
    assert "could not determine whether this engine logs requests" in why
    assert why.startswith(VLLM_LOGGING_UNPROBED.split("{", 1)[0])
    assert str(script) in why
    with pytest.raises(PromptLoggingRefused) as exc:
        build_vllm_args(model, port=10001, driver="local")
    assert str(exc.value) == why


def test_both_flags_listed_means_nothing_added(root, memory):
    _engine(root, "qwen4", help_text=DISABLE_HELP + ENABLE_HELP)
    assert QUIET not in build_vllm_args(_row("qwen4"), port=10001, driver="local")


def test_negated_enable_flag_alone_is_not_the_enable_flag(root, memory):
    _engine(root, "qwen4", help_text="  --no-enable-log-requests\n")
    assert load_refusal(_row("qwen4"), "local") is not None


def test_failing_probe_refuses(root, memory):
    _engine(root, "qwen4", help_text=ENABLE_HELP, rc=3)
    why = load_refusal(_row("qwen4"), "local")
    assert why is not None
    assert "could not determine whether this engine logs requests" in why
    assert "exited 3" in why


def test_timeout_refuses(root, memory, monkeypatch):
    monkeypatch.setattr(engine_probe, "PROBE_TIMEOUT_S", 0.5)
    _engine(root, "qwen4", help_text=ENABLE_HELP, sleep=10)
    why = load_refusal(_row("qwen4"), "local")
    assert why is not None
    assert "could not determine whether this engine logs requests" in why
    assert "timed out" in why


def test_version_named_pin_follows_the_version_rule_without_a_probe(root, memory):
    """A pin whose name is a version keeps the version rule: 0.32.0 logs requests only when
    asked (opt-in), so no flag is added, and the install's CLI is never run (its help may not
    even answer)."""
    pin = "0.32.0"
    _, calls = _engine(root, pin, help_text=ENABLE_HELP, rc=2)
    assert QUIET not in build_vllm_args(_row(pin), port=10001, driver="local")
    assert load_refusal(_row(pin), "local") is None
    assert _runs(calls) == []


# ---- the cache -------------------------------------------------------------------


def test_cache_hit_runs_no_second_probe(root, memory):
    _, calls = _engine(root, "qwen4", help_text=ENABLE_HELP)
    model = _row("qwen4")
    assert load_refusal(model, "local") is None
    build_vllm_args(model, port=10001, driver="local")
    assert load_refusal(model, "local") is None
    assert _runs(calls) == ["serve --help"]


def test_changed_binary_is_probed_again(root, memory):
    script, calls = _engine(root, "qwen4", help_text=ENABLE_HELP)
    model = _row("qwen4")
    assert load_refusal(model, "local") is None
    (root / "qwen4" / "help").write_text(DISABLE_HELP)
    st = script.stat()
    os.utime(script, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    assert QUIET in build_vllm_args(model, port=10001, driver="local")
    assert len(_runs(calls)) == 2


def test_failure_is_not_cached(root, memory):
    _, calls = _engine(root, "qwen4", help_text=ENABLE_HELP, rc=1)
    model = _row("qwen4")
    assert load_refusal(model, "local") is not None
    first = len(_runs(calls))
    assert first >= 1
    assert load_refusal(model, "local") is not None
    assert len(_runs(calls)) == 2 * first


# ---- where no probe runs ---------------------------------------------------------


def test_stored_runs_no_probe_and_argv_is_unchanged(root, monkeypatch, tmp_path):
    _, calls = _engine(root, "qwen4", help_text=DISABLE_HELP)
    monkeypatch.setenv(text_policy.ENV, "stored")
    model = _row("qwen4")
    with_engine = build_vllm_args(model, port=10001, driver="local")
    assert load_refusal(model, "local") is None
    monkeypatch.setenv("VW_ENGINES_ROOT", str(tmp_path / "none"))
    assert build_vllm_args(model, port=10001, driver="local") == with_engine
    assert _runs(calls) == []


def test_docker_driver_runs_no_probe(root, memory, monkeypatch):
    _, calls = _engine(root, "qwen4", help_text=DISABLE_HELP)
    monkeypatch.setenv("VLLM_ENGINE_IMAGE", "vllm/vllm-openai:v0.32.0")
    argv = build_vllm_args(_row("qwen4"), port=10001, driver="docker")
    assert QUIET not in argv
    assert _runs(calls) == []


def test_channel_pin_runs_no_probe(root, memory):
    _, calls = _engine(root, "0.9.2", help_text=ENABLE_HELP)
    argv = build_vllm_args(_row("0.9.2", engine_channel="upstream"), port=10001, driver="local")
    assert QUIET in argv
    assert _runs(calls) == []


# ---- off the event loop ----------------------------------------------------------


def test_async_load_refusal_probes_off_the_loop_thread(root, memory, monkeypatch):
    _engine(root, "qwen4", help_text=ENABLE_HELP)
    seen: list[threading.Thread] = []
    real = engine_probe.logging_flag

    def spy(bin_path: Path):
        seen.append(threading.current_thread())
        return real(bin_path)

    monkeypatch.setattr(engine_probe, "logging_flag", spy)

    async def go() -> tuple[str | None, threading.Thread]:
        return await load_refusal_async(_row("qwen4"), "local"), threading.current_thread()

    why, loop_thread = asyncio.run(go())
    assert why is None
    assert seen and all(t is not loop_thread for t in seen)


def test_async_load_refusal_follows_a_patched_load_refusal(monkeypatch):
    monkeypatch.setattr(prompt_logging, "load_refusal", lambda model, driver: "nope")
    assert asyncio.run(load_refusal_async(object(), "local")) == "nope"
