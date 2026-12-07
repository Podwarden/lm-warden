"""Golden vectors for the GPU probe and system facts, recorded from Python.

``cases/<name>.json`` are inputs; ``expected/<name>.json`` are what today's
Python implementation (``app/system/gpu.py``, ``gpu_nvml.py``, ``gpu_apple.py``,
``apple/*``, ``system_info.py``) returns for them. The Rust port in ``lmw`` must
reproduce ``expected/`` exactly, so this file patches only the I/O boundary:
subprocess spawning, file reads, ``platform``, the NVML extension loader and
Metal. Never the parsers or the probe logic.

Case file::

    {"profile": "linux" | "apple", "probe_mode": "auto" | "nvidia-smi",
     "nvml": null | <lmw_gpu.snapshot() dict> | {"error": "unavailable"|"failed", "message": str},
     "commands": {"<argv joined by one space>": {"stdout", "stderr", "exit"}
                  | {"absent": true} | {"timeout": true}},
     "files": {"/proc/cpuinfo": str, "/proc/meminfo": str, "/etc/os-release": str},
     "uname": {"system": str, "release": str},
     "metal_ceiling": int | null,
     "calls": ["gpu/snapshot", "gpu/gpus", "gpu/nvml", "system/info", "system/gpus",
               "apple/capacity", "apple/memory"]}

A command not listed is ``{"absent": true}``; a file not listed is unreadable.
Expected file: ``{"<call>": <result JSON>, "health": {"state", "error"}}`` after
the calls ran in the listed order on a fresh process state (``since`` and
``checked_at`` are wall-clock and not recorded).

Usage (from the repo root, with the project's Python dependencies)::

    python tests/fixtures/gpu_probe/generate.py            # rewrite expected/
    python tests/fixtures/gpu_probe/generate.py --check    # exit 1 on any difference
"""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import copy
import dataclasses
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = HERE / "cases"
EXPECTED = HERE / "expected"
FILE_PATHS = ("/proc/cpuinfo", "/proc/meminfo", "/etc/os-release")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _FakeProc:
    def __init__(self, spec: dict[str, Any]) -> None:
        self._spec = spec
        self.returncode: int | None = None

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._spec.get("timeout"):
            # Raised at once so no test waits 5 s; the caller's own timeout
            # handling then records "did not answer within 5 s".
            raise TimeoutError
        self.returncode = int(self._spec["exit"])
        return self._spec["stdout"].encode(), self._spec["stderr"].encode()

    def kill(self) -> None:
        pass

    async def wait(self) -> int:
        return self.returncode if self.returncode is not None else -9


def _spec_for(case: dict[str, Any], argv: tuple[str, ...] | list[str]) -> dict[str, Any]:
    return case["commands"].get(" ".join(argv), {"absent": True})


def _fake_nvml_module(nvml: dict[str, Any] | None) -> types.ModuleType | None:
    if nvml is None:
        return None
    module = types.ModuleType("lmw_gpu")

    class NvmlUnavailable(Exception):
        pass

    module.NvmlUnavailable = NvmlUnavailable  # type: ignore[attr-defined]

    def snapshot() -> dict[str, Any]:
        if "error" in nvml:
            if nvml["error"] == "unavailable":
                raise NvmlUnavailable(nvml["message"])
            raise RuntimeError(nvml["message"])
        return copy.deepcopy(nvml)

    module.snapshot = snapshot  # type: ignore[attr-defined]
    return module


def _asdict(value: Any) -> Any:
    return dataclasses.asdict(value)


async def _call(name: str) -> Any:
    from app.system import gpu, gpu_nvml, system_info
    from app.system.apple.memory import read_memory_pressure
    from app.system.routes_shell import _run

    if name == "gpu/snapshot":
        return _asdict(await gpu.query_gpu_snapshot())
    if name == "gpu/gpus":
        return [_asdict(g) for g in await gpu.query_gpus()]
    if name == "gpu/nvml":
        return await gpu_nvml.snapshot()
    if name == "system/info":
        return system_info.collect_system_info()
    if name == "system/gpus":
        return system_info.collect_gpus()
    if name == "apple/capacity":
        return _asdict(await gpu._apple_capacity())
    if name == "apple/memory":
        return _asdict(read_memory_pressure(_run))
    raise ValueError(f"unknown call {name!r}")


def _reset_caches() -> None:
    from app.system import gpu, gpu_nvml
    from app.system.apple import metal

    gpu.reset_gpu_probe_health()
    gpu.reset_static_facts_cache()
    gpu_nvml.reset()
    metal._reset_cache()


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """The Python implementation's answers for one case, as plain JSON."""
    from app import platform_profile
    from app.system import gpu, gpu_nvml
    from app.system.apple import metal

    real_open = builtins.open

    async def fake_exec(*argv: str, **_kw: Any) -> _FakeProc:
        spec = _spec_for(case, argv)
        if spec.get("absent"):
            raise FileNotFoundError(2, "No such file or directory", argv[0])
        return _FakeProc(spec)

    def fake_run(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        spec = _spec_for(case, argv)
        if spec.get("absent"):
            raise FileNotFoundError(2, "No such file or directory", argv[0])
        if spec.get("timeout"):
            raise subprocess.TimeoutExpired(argv, 5.0)
        return subprocess.CompletedProcess(argv, spec["exit"], spec["stdout"], spec["stderr"])

    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if file in FILE_PATHS:
            if file not in case["files"]:
                raise FileNotFoundError(2, "No such file or directory", file)
            return io.StringIO(case["files"][file])
        return real_open(file, *args, **kwargs)

    uname = case["uname"]
    fake_ext = _fake_nvml_module(case["nvml"])
    results: dict[str, Any] = {}
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch("asyncio.create_subprocess_exec", fake_exec))
        stack.enter_context(mock.patch("subprocess.run", fake_run))
        stack.enter_context(mock.patch("builtins.open", fake_open))
        stack.enter_context(mock.patch("platform.system", lambda: uname["system"]))
        stack.enter_context(mock.patch("platform.release", lambda: uname["release"]))
        stack.enter_context(mock.patch.object(gpu_nvml, "_load_extension", lambda: fake_ext))
        stack.enter_context(
            mock.patch.object(metal, "device_ceiling", lambda: case["metal_ceiling"])
        )
        stack.enter_context(mock.patch.object(platform_profile, "PROFILE", case["profile"]))
        stack.enter_context(mock.patch.dict(os.environ, {"VW_GPU_PROBE": case["probe_mode"]}))
        _reset_caches()

        async def run_all() -> None:
            for name in case["calls"]:
                results[name] = await _call(name)

        try:
            asyncio.run(run_all())
            health = gpu.gpu_probe_health()
            results["health"] = {"state": health.state, "error": health.error}
        finally:
            _reset_caches()
    # Round-trip so ints, floats and nulls are exactly what a JSON reader sees.
    return json.loads(json.dumps(results))


def case_names() -> list[str]:
    return sorted(p.stem for p in CASES.glob("*.json"))


def render(name: str) -> str:
    case = json.loads((CASES / f"{name}.json").read_text())
    return json.dumps(run_case(case), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    check = "--check" in argv
    names = case_names()
    stale = [p.stem for p in EXPECTED.glob("*.json") if p.stem not in names]
    differing: list[str] = []
    for name in names:
        text = render(name)
        path = EXPECTED / f"{name}.json"
        if check:
            if not path.exists() or path.read_text() != text:
                differing.append(name)
        else:
            path.write_text(text)
    if check:
        for name in differing:
            print(f"differs: expected/{name}.json", file=sys.stderr)
        for name in stale:
            print(f"no case for expected/{name}.json", file=sys.stderr)
        return 1 if differing or stale else 0
    for name in stale:
        (EXPECTED / f"{name}.json").unlink()
    print(f"wrote {len(names)} expected files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
