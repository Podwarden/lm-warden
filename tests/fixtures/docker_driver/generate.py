"""Golden request traces of ``DockerSocketDriver`` under docker-py 7.1.0.

``cases/<name>.json`` are inputs; ``expected/<name>.json`` are the exact HTTP
requests docker-py sent to a fake Docker daemon (tests/fakes/fake_docker.py)
while today's Python driver (``app/runtime/engine/docker_socket.py``) ran the
case's steps, plus what the driver returned. The Rust Docker client in ``lmw``
must send the same requests (method, path with the ``/v1.xx`` prefix, query
pairs in the same order, JSON body with the same keys and values) and return
the same results. Nothing in the driver or docker-py is patched; the only
fakes are the daemon, the three module-level settings the driver reads from
the environment at import time, and the docker config directory
(``DOCKER_CONFIG``, empty unless the case gives a ``docker_config``).

Case file::

    {"spec": {EngineSpec fields},
     "driver_env": {"VLLM_ENGINE_SHM_SIZE"?, "VLLM_ENGINE_IPC_MODE"?,
                    "VW_ENGINE_NETWORK"?},        # absent = the driver's default
     "daemon": {FakeDocker keywords: api_version, images, leftover, pid,
                pid_zero_polls, stop_exit_code, stop_delay, log_frames, stats,
                fail},
     "docker_config"?: {the docker config.json the client reads},
     "client_timeout"?: <docker-py's client timeout in seconds; default 60>,
     "steps": ["spawn", "stats", "exit:<code>", "wait", "terminate:<grace_s>"]}

Steps: ``spawn`` (``driver.spawn(spec)``; after it the generator waits for the
log pump's requests so the trace order is deterministic), ``stats``
(``driver.stats(handle)``), ``exit:<code>`` (the fake daemon's container
exits with that code), ``wait`` (``await handle.wait()``) and
``terminate:<grace_s>`` (``driver.terminate(handle, grace_s=...)``). The driver
is built with ``image=DRIVER_IMAGE`` and a ``log_dir``, so the log pump runs.

Expected file::

    {"requests": [{"method", "path", "query": [[k, v], ...], "headers", "body",
                   "response"}, ...],
     "results": {"pid", "host", "returncode", "stats", "error", "log"}}

Each request's ``headers`` holds ``Content-Type`` (requests with a body) and
``X-Registry-Auth`` (when sent); ``response`` is the fake's answer (see
tests/fakes/fake_docker.py), recorded so ``lmw``'s golden test
(lmw/tests/docker_golden.rs) replays the daemon without Python. The parity
contract is the requests (all but ``response``) and the results.

``pid`` is ``handle.pid``, ``host`` is ``driver.engine_host(model_id)``,
``returncode`` is ``handle.returncode`` after the steps, ``stats`` the last
``stats`` step's answer, ``error`` the exception ``spawn`` raised (type, HTTP
status, the daemon's message, ``str``) or null, and ``log`` the log file once
the pump finished, its first (sentinel) line replaced by ``<SENTINEL>``. Of
``error`` only ``status`` and ``explanation`` (the daemon's message) are the
parity contract: ``str`` embeds docker-py's request URL, and ``lmw`` words the
error as ``docker: <status> <message>`` instead.

WHAT DOCKER-PY SENDS (docker 7.1.0, ``docker.DockerClient(base_url="unix://...")``):

* At construction: exactly one ``GET /version`` (no ``/v1.xx`` prefix, no
  ``/_ping``). ``version=None`` means "auto": docker-py takes ``ApiVersion``
  from the answer and prefixes every later path with ``/v<ApiVersion>``.
* ``spawn``: ``GET /containers/<name>/json`` (the leftover probe; 404 when
  none), and for a leftover ``DELETE /containers/<id>?v=False&link=False&force=True``;
  ``POST /containers/create?name=<name>`` (JSON body); on a 404 "No such
  image" ``POST /images/create?tag=<tag>&fromImage=<repo>`` then
  ``GET /images/<repo>:<tag>/json`` then the create again;
  ``GET /containers/<id>/json`` (docker-py's ``create`` returns ``get(id)``);
  ``POST /containers/<id>/start``; then ``GET /containers/<id>/json`` once per
  pid poll until ``State.Pid`` is non-zero (at most 20). Then, from the log
  pump thread: ``GET /containers/<id>/logs?stderr=1&stdout=1&timestamps=0&follow=1&tail=all``
  followed by ``GET /containers/<id>/json`` (docker-py checks ``Config.Tty``
  to choose the frame demultiplexer).
* ``stats``: ``GET /containers/<id>/stats?stream=False``.
* ``wait`` (and ``terminate``'s reap): ``POST /containers/<id>/wait``, no query.
* ``terminate``: ``POST /containers/<id>/stop?t=<int(grace_s)>``, the wait
  above unless the code is already known, then
  ``DELETE /containers/<id>?v=False&link=False&force=True``.

Booleans in query strings are Python's ``True``/``False`` spelling, except in
``/logs``, which docker-py sends as ``0``/``1``. Of the headers only
``Content-Type`` (``application/json`` on create) and ``X-Registry-Auth`` are
recorded; the latter goes with a pull when the docker config holds a static
``auths`` entry for the image's registry (``spawn_pull_with_auth``): the
urlsafe base64 of ``json.dumps({"username", "password", "email",
"serveraddress"})``. The generator points ``DOCKER_CONFIG`` at a directory of
its own holding a ``config.json`` (``{}`` unless the case gives a
``docker_config``) and ``HOME`` at an empty one, so no host credentials apply.

Usage (from the repo root, with the project's Python dependencies)::

    python tests/fixtures/docker_driver/generate.py            # rewrite expected/
    python tests/fixtures/docker_driver/generate.py --check    # exit 1 on any difference
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CASES = HERE / "cases"
EXPECTED = HERE / "expected"
DRIVER_IMAGE = "vllm/vllm-openai:v0.20.0"
DRIVER_DEFAULTS = {
    "VLLM_ENGINE_SHM_SIZE": "16g",
    "VLLM_ENGINE_IPC_MODE": "host",
    "VW_ENGINE_NETWORK": "vllm-warden_default",
}
_DRIVER_ATTRS = {
    "VLLM_ENGINE_SHM_SIZE": "ENGINE_SHM_SIZE",
    "VLLM_ENGINE_IPC_MODE": "ENGINE_IPC_MODE",
    "VW_ENGINE_NETWORK": "ENGINE_NETWORK",
}
SETTLE_S = 5.0

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pump_inspected(fake: Any) -> bool:
    """The log pump sent its ``/logs`` request and docker-py's Tty inspect."""
    reqs = fake._requests
    for i, r in enumerate(reqs):
        if r["method"] == "GET" and r["path"].endswith("/logs"):
            return any(q["method"] == "GET" and q["path"].endswith("/json") for q in reqs[i + 1 :])
    return False


def _error_json(exc: BaseException) -> dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "status": getattr(exc, "status_code", None),
        "explanation": getattr(exc, "explanation", None),
        "str": str(exc),
    }


def _read_log(path: Path) -> str | None:
    if not path.exists():
        return None
    text = path.read_bytes().decode("utf-8", errors="replace")
    first, sep, rest = text.partition("\n")
    return "<SENTINEL>" + sep + rest if first else text


async def _run_steps(case: dict[str, Any], fake: Any, log_dir: Path) -> dict[str, Any]:
    import docker

    from app.runtime.engine import EngineSpec
    from app.runtime.engine.docker_socket import DockerSocketDriver

    spec = EngineSpec(**case["spec"])
    kwargs: dict[str, Any] = {}
    if "client_timeout" in case:
        kwargs["timeout"] = case["client_timeout"]
    client = docker.DockerClient(base_url=fake.base_url, **kwargs)
    driver = DockerSocketDriver(client=client, image=DRIVER_IMAGE, log_dir=str(log_dir))
    results: dict[str, Any] = {
        "pid": None,
        "host": None,
        "returncode": None,
        "stats": None,
        "error": None,
        "log": None,
    }
    handle = None
    try:
        for step in case["steps"]:
            name, _, arg = step.partition(":")
            if name == "spawn":
                try:
                    handle = await driver.spawn(spec)
                except Exception as exc:  # noqa: BLE001 -- the error IS the result
                    results["error"] = _error_json(exc)
                    break
                if not fake.wait_until(_pump_inspected, SETTLE_S):
                    raise RuntimeError("the log pump never sent its requests")
            elif name == "stats":
                results["stats"] = await driver.stats(handle)
            elif name == "exit":
                fake.exit(driver.engine_host(spec.model_id), int(arg))
            elif name == "wait":
                assert handle is not None
                await asyncio.wait_for(handle.wait(), SETTLE_S)
            elif name == "terminate":
                await asyncio.wait_for(driver.terminate(handle, grace_s=float(arg)), SETTLE_S)
            else:
                raise ValueError(f"unknown step {step!r}")
    finally:
        if handle is not None:
            # The pump writes after its stream ends; wait for the bytes, bounded.
            fake.wait_until(lambda f: f.log_streams_finished >= 1, SETTLE_S)
            log_path = log_dir / f"{spec.model_id}.log"
            want = b"".join(str(t).encode() for _, t in case["daemon"].get("log_frames", []))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + SETTLE_S
            while loop.time() < deadline:
                data = log_path.read_bytes() if log_path.exists() else b""
                if b"\n" in data and data.split(b"\n", 1)[1] == want:
                    break
                await asyncio.sleep(0.02)
            results["pid"] = handle.pid
            results["returncode"] = handle.returncode
            results["log"] = _read_log(log_path)
        results["host"] = driver.engine_host(spec.model_id)
        client.close()
    return results


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """The requests docker-py sent and the driver's results, as plain JSON."""
    from app.runtime.engine import docker_socket
    from tests.fakes.fake_docker import FakeDocker

    env = {**DRIVER_DEFAULTS, **case.get("driver_env", {})}
    with contextlib.ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ddg-")))
        # docker-py falls back to ~/.docker/config.json when DOCKER_CONFIG has
        # no config.json, so the directory always gets one (``{}`` unless the
        # case gives a config) and HOME points away from the real one too: a
        # host's own registry credentials must never reach a trace.
        (tmp / "docker-config").mkdir()
        (tmp / "home").mkdir()
        (tmp / "docker-config" / "config.json").write_text(
            json.dumps(case.get("docker_config", {}))
        )
        stack.enter_context(
            mock.patch.dict(
                os.environ,
                {"DOCKER_CONFIG": str(tmp / "docker-config"), "HOME": str(tmp / "home")},
            )
        )
        for key, attr in _DRIVER_ATTRS.items():
            stack.enter_context(mock.patch.object(docker_socket, attr, env[key]))
        fake = stack.enter_context(FakeDocker(**case["daemon"]))
        results = asyncio.run(_run_steps(case, fake, tmp / "logs"))
        # A request the client gave up on (a stop past its timeout) is still
        # being answered; wait for every answer so the record is complete.
        if not fake.wait_until(lambda f: f.all_answered, SETTLE_S):
            raise RuntimeError("the fake daemon never finished answering")
        requests = fake.requests
    # Round-trip so ints, floats and nulls are exactly what a JSON reader sees.
    return json.loads(json.dumps({"requests": requests, "results": results}))


def case_names() -> list[str]:
    return sorted(p.stem for p in CASES.glob("*.json"))


def render(name: str) -> str:
    case = json.loads((CASES / f"{name}.json").read_text())
    return json.dumps(run_case(case), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    check = "--check" in argv
    names = case_names()
    EXPECTED.mkdir(exist_ok=True)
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
