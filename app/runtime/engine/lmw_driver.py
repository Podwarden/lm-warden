"""The engine driver used behind ``lmw``: ``lmw`` spawns, watches and stops the
engine processes, and this driver asks it to over the internal API.

It is ``LocalSubprocessDriver`` with the process moved out of Python: the same
log file, sentinel, rotation, new session and return codes, done by ``lmw``
(lmw/src/engine/). ``spec.env`` is sent verbatim (built by
``build_subprocess_env``, never from ``os.environ``), and ``lmw`` clears its own
environment for the child, so the internal API's secret never reaches an engine.
``spec.image`` and ``spec.gpu_indices`` are not sent: the local driver ignores
both too (``CUDA_VISIBLE_DEVICES`` is already in ``spec.env``).

The routes (``lmw_internal.call_raw``; their body is the result, no envelope):

* ``POST engines`` -> ``{"run_id", "pid"}``; a failed ``exec`` answers 409 with
  ``errno``, raised here as the ``OSError`` Python would have raised.
* ``GET engines/<run>/wait?timeout_s=`` -> ``{"exited": false}`` or
  ``{"exited": true, "returncode"}`` (a long poll).
* ``POST engines/<run>/terminate`` -> ``{"returncode"}`` once the process exited.
* ``POST engines/sweep-logs`` -> ``{"rotated"}``.

Selected by ``app.main._build_engine_driver`` behind ``lmw`` with the local
driver, unless ``VW_ENGINE_SPAWN=python``.

``LmwDockerDriver`` is ``DockerSocketDriver`` (docker_socket.py) moved the same
way: ``lmw`` runs the sibling engine container over the Docker socket, with
docker-py's requests (lmw/src/engine/docker/), and this driver sends the spec
with ``"driver": "docker"``, the resolved image and the three env knobs. Its
spawn answers ``{"run_id", "pid": int | null, "host"}`` (the container's host pid
and name); ``wait`` and ``terminate`` are the routes above; ``GET
engines/<run>/stats`` -> ``{"stats": dict | null}`` feeds the load-progress
vitals. Selected behind ``lmw`` with the docker driver, unless
``VW_ENGINE_SPAWN=python``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable
from typing import Any, TypeGuard

from app.runtime.engine import EngineSpec
from app.runtime.engine.docker_socket import _engine_name, read_engine_knobs
from app.system import lmw_internal

# How long one ``wait`` long poll asks lmw to hold the request.
WAIT_POLL_S = 30.0
# Seconds between ``wait`` attempts after a transport error or a 5xx.
RETRY_S = 1.0
# A local spawn: a fork, answered in well under a second.
SPAWN_TIMEOUT_S = 30.0
SWEEP_TIMEOUT_S = 30.0
# Client timeout above lmw's own: the long poll, or the terminate's grace.
WAIT_SLACK_S = 10.0
TERMINATE_SLACK_S = 30.0
# The text every spawn failure through lmw starts with.
SPAWN_PREFIX = "lmw could not spawn the engine"
# A docker run's stats: lmw's Docker client gives up after 60 s, as docker-py's.
STATS_TIMEOUT_S = 70.0


def _docker_terminate_timeout(grace_s: float) -> float:
    """The terminate call's timeout for a docker run, above lmw's worst case
    against a daemon that does not answer: the stop (docker-py's ``t + 60``
    client timeout), then the run's code (bounded by ``grace_s`` + lmw's 10 s
    ``KILL_WAIT``), then the remove (60 s), plus ``TERMINATE_SLACK_S``::

        grace_s + (grace_s + 60) + 10 + 60 + 30
    """
    return grace_s + (grace_s + 60.0) + 10.0 + 60.0 + TERMINATE_SLACK_S


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _detail(body: Any) -> str | None:
    if isinstance(body, dict) and isinstance(body.get("detail"), str):
        return str(body["detail"])
    return None


def _http_reason(answer: lmw_internal.RawAnswer) -> str:
    detail = _detail(answer.body)
    return f"HTTP {answer.status}: {detail}" if detail else f"HTTP {answer.status}"


class LmwHandle:
    """One engine run in ``lmw``'s table. ``pid`` is ``None`` for a docker run
    whose container never published its host pid (as ``DockerHandle``)."""

    def __init__(self, *, run_id: str, pid: int | None) -> None:
        self.run_id = run_id
        self._pid = pid
        self._returncode: int | None = None

    @property
    def pid(self) -> int | None:
        return self._pid

    @property
    def returncode(self) -> int | None:
        return self._returncode

    async def wait(self) -> int:
        """Until the engine exits; its return code (``-n`` for signal ``n``).

        A transport error or a 5xx is retried every ``RETRY_S``, forever: the
        engine's state is unknown then, not ended (lmw keeps an exited run's
        code, so a retried poll gets the same answer). Each failure reason is
        logged once, and the recovery once. A 404 (the run is gone from lmw)
        returns -1.
        """
        if self._returncode is not None:
            return self._returncode
        path = f"engines/{self.run_id}/wait"
        params = {"timeout_s": f"{WAIT_POLL_S:g}"}
        while True:
            try:
                answer = await lmw_internal.call_raw(
                    "GET", path, params=params, timeout=WAIT_POLL_S + WAIT_SLACK_S
                )
            except lmw_internal.Unavailable:
                await asyncio.sleep(RETRY_S)
                continue
            body = answer.body
            if answer.status == 200 and isinstance(body, dict):
                if body.get("exited") is False:
                    continue
                rc = body.get("returncode")
                if body.get("exited") is True and _is_int(rc):
                    self._returncode = rc
                    return rc
            if answer.status == 404:
                self._returncode = -1
                return -1
            if answer.status < 500:
                # 5xx is already logged by the client; anything else here is
                # an answer this driver does not understand.
                lmw_internal.note_failure(
                    "bad response" if answer.status == 200 else _http_reason(answer)
                )
            await asyncio.sleep(RETRY_S)


async def _spawn(body: dict[str, Any], *, docker: bool) -> tuple[str, int | None, Any]:
    """``POST engines`` and return the run id, the pid and the answer.

    A 409 with an ``errno`` raises the ``OSError`` Python would have raised (a
    missing binary, an unreachable Docker socket). A docker run's 409 without
    one raises ``lmw_internal.Unavailable`` with lmw's text alone (``docker:
    <status> <daemon message>``, or the ``DOCKER_HOST`` refusal): it is the
    load's ``last_error``, as docker-py's ``APIError`` text was. Any other
    failure raises ``Unavailable("lmw could not spawn the engine: ...")``.
    A local run's pid must be a positive int; a docker run's may be ``None``.

    A docker spawn has no client timeout on the answer, only on the connect:
    lmw answers once the container started, which includes pulling a missing
    image (minutes for a vLLM image; docker-py's pull has no timeout either),
    and lmw bounds each of its other Docker calls at 60 s itself.
    """
    timeout = None if docker else SPAWN_TIMEOUT_S
    try:
        answer = await lmw_internal.post("engines", body, timeout=timeout)
    except lmw_internal.Unavailable as e:
        raise lmw_internal.Unavailable(f"{SPAWN_PREFIX}: {e.reason}") from None
    return spawn_result(answer, docker=docker)


def spawn_result(answer: lmw_internal.RawAnswer, *, docker: bool) -> tuple[str, int | None, Any]:
    """Read a spawn's answer (``POST engines``, or the spawn inside ``POST
    models/<id>/load``): the run id, the pid and the body, or the error ``_spawn``
    documents."""
    prefix = SPAWN_PREFIX
    got = answer.body
    if answer.status == 200 and isinstance(got, dict):
        run_id, pid = got.get("run_id"), got.get("pid")
        pid_ok = (_is_int(pid) and pid > 0) or (docker and pid is None)
        if isinstance(run_id, str) and run_id and pid_ok:
            return run_id, pid, got
        raise lmw_internal.Unavailable(f"{prefix}: bad response")
    if answer.status == 409 and isinstance(got, dict):
        errno, strerror = got.get("errno"), got.get("strerror")
        if _is_int(errno):
            filename = got.get("filename")
            raise OSError(errno, strerror if isinstance(strerror, str) else "", filename)
        if docker and isinstance(strerror, str) and strerror:
            raise lmw_internal.Unavailable(strerror)
        # A failure with no OS errno (the log could not be opened, an
        # internal error): say what lmw said.
        what = [s for s in (_detail(got), strerror) if isinstance(s, str) and s]
        reason = ": ".join(what) if what else "spawn failed"
        raise lmw_internal.Unavailable(f"{prefix}: {reason}")
    reason = "bad response" if answer.status == 200 else _http_reason(answer)
    raise lmw_internal.Unavailable(f"{prefix}: {reason}")


async def _terminate(handle: LmwHandle, *, grace_s: float, timeout: float) -> None:  # noqa: ASYNC109
    """Ask lmw to stop the run; returns once it exited, with ``handle.returncode``
    set. A run lmw does not know returns at once; any other failure raises
    ``lmw_internal.Unavailable``."""
    if handle.returncode is not None:
        return
    try:
        answer = await lmw_internal.post(
            f"engines/{handle.run_id}/terminate",
            {"grace_s": float(grace_s)},
            timeout=timeout,
        )
    except lmw_internal.Unavailable as e:
        raise lmw_internal.Unavailable(f"lmw could not stop the engine: {e.reason}") from None
    if answer.status == 404:
        return
    got = answer.body
    if answer.status == 200 and isinstance(got, dict) and _is_int(got.get("returncode")):
        handle._returncode = got["returncode"]
        return
    reason = "bad response" if answer.status == 200 else _http_reason(answer)
    raise lmw_internal.Unavailable(f"lmw could not stop the engine: {reason}")


class LmwSubprocessDriver:
    # The engine is a process in the warden container, as with the local
    # driver: its version is the image's, so ``EngineSpec.image`` cannot apply.
    supports_engine_image = False

    def __init__(self, *, log_dir: str, log_max_bytes: int = 0) -> None:
        # Absolute: lmw resolves a relative path against its own working directory.
        self._log_dir = os.path.abspath(log_dir)
        self._log_max_bytes = log_max_bytes

    async def spawn(self, spec: EngineSpec) -> LmwHandle:
        """Ask lmw to start ``spec.argv``. A failed ``exec`` raises the
        ``OSError`` it raised in Python (a missing binary is the same
        ``FileNotFoundError``); any other failure raises
        ``lmw_internal.Unavailable``."""
        run_id, pid, _ = await _spawn(self.spawn_body(spec), docker=False)
        return LmwHandle(run_id=run_id, pid=pid)

    def spawn_body(self, spec: EngineSpec) -> dict[str, Any]:
        """The spawn JSON for ``spec``: what ``POST engines`` takes, and the
        ``spawn`` part of ``POST models/<id>/load``."""
        return {
            "model_id": spec.model_id,
            "argv": list(spec.argv),
            "env": dict(spec.env),
            "log_dir": self._log_dir,
            "log_max_bytes": self._log_max_bytes,
        }

    def engine_host(self, model_id: str) -> str:
        # The engine shares the container's network namespace.
        return "127.0.0.1"

    async def terminate(self, handle: LmwHandle, *, grace_s: float) -> None:
        """SIGTERM the engine's process group, SIGKILL after ``grace_s``; returns
        once it exited, with ``handle.returncode`` set. A run lmw does not know
        returns at once; any other failure raises ``lmw_internal.Unavailable``."""
        await _terminate(handle, grace_s=grace_s, timeout=grace_s + TERMINATE_SLACK_S)

    def sweep_engine_logs(self, live_model_ids: Iterable[str]) -> int:
        """Rotate the over-cap logs of the engines running now (lmw does the
        copy-truncate). Returns the number rotated; any failure is logged once
        and returns 0. Synchronous: the watchdog runs it on a worker thread."""
        body = {
            "log_dir": self._log_dir,
            "log_max_bytes": self._log_max_bytes,
            "model_ids": sorted(live_model_ids),
        }
        try:
            answer = lmw_internal.post_blocking("engines/sweep-logs", body, timeout=SWEEP_TIMEOUT_S)
        except lmw_internal.Unavailable:
            return 0  # logged by the client
        got = answer.body
        if answer.status == 200 and isinstance(got, dict) and _is_int(got.get("rotated")):
            return int(got["rotated"])
        if answer.status < 500:  # a 5xx is logged by the client
            lmw_internal.note_failure(
                "engine log sweep: "
                + ("bad response" if answer.status == 200 else _http_reason(answer))
            )
        return 0


class LmwDockerDriver:
    """``DockerSocketDriver`` run by ``lmw``: the engine is a sibling container
    that lmw creates, starts, follows (the log pump), waits for and stops. No
    ``sweep_engine_logs``: the log is truncated per spawn and not rotated, as
    under ``DockerSocketDriver``."""

    # The image is chosen per spawn, so an engine-version pin is honoured.
    supports_engine_image = True

    def __init__(self, *, image: str, log_dir: str) -> None:
        self._image = image
        # Absolute: lmw resolves a relative path against its own working directory.
        self._log_dir = os.path.abspath(log_dir)
        self._knobs = read_engine_knobs()
        # model_id -> the container name lmw answered (it depends on the backend).
        self._names: dict[str, str] = {}

    @property
    def default_image(self) -> str:
        """The image an engine runs when its spec pins none (recorded in the
        model's variant, as ``DockerSocketDriver.default_image``)."""
        return self._image

    def engine_host(self, model_id: str) -> str:
        # The container's name on the shared network, from the spawn answer;
        # the un-suffixed name for a model this driver never spawned (a warden
        # restart with its container still up), as DockerSocketDriver does.
        return self._names.get(model_id) or _engine_name(model_id)

    async def spawn(self, spec: EngineSpec) -> LmwHandle:
        """Ask lmw to run the engine container. A Docker API failure raises
        ``lmw_internal.Unavailable`` with ``docker: <status> <message>``; an
        unreachable socket the connect's ``OSError``; any other failure
        ``Unavailable``."""
        run_id, pid, got = await _spawn(self.spawn_body(spec), docker=True)
        host = got.get("host")
        if not isinstance(host, str) or not host:
            raise lmw_internal.Unavailable("lmw could not spawn the engine: bad response")
        self._names[spec.model_id] = host
        return LmwHandle(run_id=run_id, pid=pid)

    def spawn_body(self, spec: EngineSpec) -> dict[str, Any]:
        """The spawn JSON for ``spec``: what ``POST engines`` takes, and the
        ``spawn`` part of ``POST models/<id>/load``."""
        return {
            "driver": "docker",
            "model_id": spec.model_id,
            "argv": list(spec.argv),
            # Verbatim: lmw renumbers CUDA_VISIBLE_DEVICES to the container's view.
            "env": dict(spec.env),
            "port": spec.port,
            "image": spec.image or self._image,
            "gpu_indices": list(spec.gpu_indices),
            "backend": spec.backend,
            "log_dir": self._log_dir,
            "shm_size": self._knobs.shm_size,
            "ipc_mode": self._knobs.ipc_mode,
            "network": self._knobs.network,
        }

    async def terminate(self, handle: LmwHandle, *, grace_s: float) -> None:
        """``docker stop`` with ``int(grace_s)``, the exit code, then remove;
        returns with ``handle.returncode`` set. A run lmw does not know returns
        at once; any other failure raises ``lmw_internal.Unavailable``."""
        await _terminate(handle, grace_s=grace_s, timeout=_docker_terminate_timeout(grace_s))

    async def stats(self, handle: LmwHandle) -> dict[str, Any] | None:
        """The container's one-shot stats for the load-progress vitals
        (``cpu_stats``, ``blkio_stats``), or ``None`` on any failure, as
        ``DockerSocketDriver.stats``."""
        try:
            answer = await lmw_internal.call_raw(
                "GET", f"engines/{handle.run_id}/stats", timeout=STATS_TIMEOUT_S
            )
        except lmw_internal.Unavailable:
            return None  # logged by the client
        got = answer.body
        if answer.status == 200 and isinstance(got, dict):
            stats = got.get("stats")
            if isinstance(stats, dict):
                return stats
        return None
