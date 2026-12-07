"""The docker engine driver used behind ``lmw`` (``LmwDockerDriver`` in
app/runtime/engine/lmw_driver.py).

``lmw`` runs the engine containers (lmw/src/engine/docker/); this driver asks it
over the internal API: ``POST /internal/v1/engines`` with ``"driver": "docker"``,
the shared ``wait`` and ``terminate`` routes, and
``GET /internal/v1/engines/<run>/stats``. The tests inject
``httpx.MockTransport`` through ``lmw_internal._transport``.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.runtime.engine import EngineDriver, EngineHandle, EngineSpec, lmw_driver
from app.runtime.engine.lmw_driver import LmwDockerDriver, LmwHandle
from app.system import lmw_internal

SECRET = "ef" * 32
URL = "http://127.0.0.1:9"
RUN_ID = "fedcba9876543210fedcba9876543210"
IMAGE = "vllm/vllm-openai:v0.20.0"
REPO = Path(__file__).resolve().parents[4]
KNOBS = ("VLLM_ENGINE_SHM_SIZE", "VLLM_ENGINE_IPC_MODE", "VW_ENGINE_NETWORK")


@pytest.fixture
def behind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    monkeypatch.setattr(lmw_driver, "RETRY_S", 0.0)
    for key in KNOBS:
        monkeypatch.delenv(key, raising=False)


def _mock(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], Any]) -> None:
    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(handler))


def _path(req: httpx.Request) -> str:
    return req.url.path.removeprefix("/internal/v1/")


def _spec(**kw: Any) -> EngineSpec:
    base: dict[str, Any] = {
        "model_id": "qwen",
        "model_arg": "Qwen/Q",
        "argv": ["vllm", "serve", "Qwen/Q", "--port", "8001"],
        # Not alphabetical: lmw keeps the order (docker-py's Env keeps the dict's).
        "env": {"VLLM_USE_V1": "1", "CUDA_VISIBLE_DEVICES": "2,3", "HF_HUB_CACHE": "/c"},
        "port": 8001,
        "image": None,
        "gpu_indices": [2, 3],
    }
    base.update(kw)
    return EngineSpec(**base)


def _answer(host: str = "vllm-warden-engine-qwen", pid: Any = 4242) -> Callable[..., Any]:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"run_id": RUN_ID, "pid": pid, "host": host})

    return handler


async def _bounded(aw: Any) -> Any:
    return await asyncio.wait_for(aw, timeout=5)


# ---- spawn ---------------------------------------------------------------


async def test_spawn_posts_docker_spec(behind, monkeypatch, tmp_path):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return _answer()(req)

    _mock(monkeypatch, handler)
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path / "logs"))
    spec = _spec(backend="vllm")
    handle = await drv.spawn(spec)

    assert isinstance(handle, LmwHandle)
    assert (handle.run_id, handle.pid, handle.returncode) == (RUN_ID, 4242, None)
    [req] = seen
    assert (req.method, _path(req)) == ("POST", "engines")
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    body = json.loads(req.content)
    assert body == {
        "driver": "docker",
        "model_id": "qwen",
        "argv": spec.argv,
        # Verbatim: lmw renumbers CUDA_VISIBLE_DEVICES, not Python.
        "env": spec.env,
        "port": 8001,
        # spec.image is None: the driver's image.
        "image": IMAGE,
        "gpu_indices": [2, 3],
        "backend": "vllm",
        "log_dir": str(tmp_path / "logs"),
        "shm_size": "16g",
        "ipc_mode": "host",
        "network": "vllm-warden_default",
    }
    assert list(body["env"]) == list(spec.env)


async def test_spawn_sends_the_pinned_image_and_the_env_knobs(behind, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_ENGINE_SHM_SIZE", "2g")
    # Empty means "not set": lmw then leaves the key out, as DockerSocketDriver does.
    monkeypatch.setenv("VLLM_ENGINE_IPC_MODE", "")
    monkeypatch.setenv("VW_ENGINE_NETWORK", "my_net")
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return _answer("vllm-warden-engine-qwen-llamacpp")(req)

    _mock(monkeypatch, handler)
    drv = LmwDockerDriver(image=IMAGE, log_dir="rel/logs")
    await drv.spawn(_spec(image="vllm/vllm-openai:v0.11.0", backend="llamacpp"))
    [body] = seen
    assert body["image"] == "vllm/vllm-openai:v0.11.0"
    assert body["backend"] == "llamacpp"
    assert (body["shm_size"], body["ipc_mode"], body["network"]) == ("2g", "", "my_net")
    # Absolute: lmw would resolve a relative path against its own directory.
    assert body["log_dir"] == os.path.abspath("rel/logs")


def test_knobs_are_read_when_the_driver_is_built(monkeypatch, tmp_path):
    from app.runtime.engine import docker_socket

    for key in KNOBS:
        monkeypatch.delenv(key, raising=False)
    assert docker_socket.read_engine_knobs() == ("16g", "host", "vllm-warden_default")
    monkeypatch.setenv("VLLM_ENGINE_SHM_SIZE", "1g")
    monkeypatch.setenv("VLLM_ENGINE_IPC_MODE", "")
    monkeypatch.setenv("VW_ENGINE_NETWORK", "n")
    knobs = docker_socket.read_engine_knobs()
    assert (knobs.shm_size, knobs.ipc_mode, knobs.network) == ("1g", "", "n")
    # DockerSocketDriver keeps reading them once, at import, through the same helper.
    assert (
        docker_socket.ENGINE_SHM_SIZE,
        docker_socket.ENGINE_IPC_MODE,
        docker_socket.ENGINE_NETWORK,
    ) == tuple(docker_socket._IMPORT_KNOBS)


def test_spawn_body_matches_the_goldens(behind, monkeypatch, tmp_path):
    """For every golden case, the body is the one lmw/tests/docker_golden.rs
    replays (``spawn_request``): the spec, the image or ``DRIVER_IMAGE``, and the
    case's ``driver_env`` knobs over the defaults."""
    cases = sorted((REPO / "tests/fixtures/docker_driver/cases").glob("*.json"))
    assert cases
    defaults = {
        "VLLM_ENGINE_SHM_SIZE": "16g",
        "VLLM_ENGINE_IPC_MODE": "host",
        "VW_ENGINE_NETWORK": "vllm-warden_default",
    }
    for path in cases:
        case = json.loads(path.read_text())
        if "spawn" not in case.get("steps", []):
            continue
        for key in KNOBS:
            monkeypatch.delenv(key, raising=False)
        for key, value in case.get("driver_env", {}).items():
            monkeypatch.setenv(key, value)
        seen: list[dict[str, Any]] = []

        def handler(req: httpx.Request, seen: list[dict[str, Any]] = seen) -> httpx.Response:
            seen.append(json.loads(req.content))
            return _answer()(req)

        _mock(monkeypatch, handler)
        s = case["spec"]
        spec = EngineSpec(**s)
        asyncio.run(LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn(spec))
        env = {**defaults, **case.get("driver_env", {})}
        assert seen == [
            {
                "driver": "docker",
                "model_id": s["model_id"],
                "argv": s["argv"],
                "env": s["env"],
                "port": s["port"],
                "image": s["image"] or IMAGE,
                "gpu_indices": s["gpu_indices"],
                "backend": s.get("backend", "vllm"),
                "log_dir": str(tmp_path),
                "shm_size": env["VLLM_ENGINE_SHM_SIZE"],
                "ipc_mode": env["VLLM_ENGINE_IPC_MODE"],
                "network": env["VW_ENGINE_NETWORK"],
            }
        ], path.name


async def test_engine_host_from_spawn_answer(behind, monkeypatch, tmp_path):
    _mock(monkeypatch, _answer("vllm-warden-engine-qwen-llamacpp"))
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    await drv.spawn(_spec(backend="llamacpp"))
    assert drv.engine_host("qwen") == "vllm-warden-engine-qwen-llamacpp"


def test_engine_host_fallback_unsuffixed(tmp_path):
    # A model this driver never spawned (a warden restart with its container
    # still up): the un-suffixed name, as DockerSocketDriver answers.
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    assert drv.engine_host("other") == "vllm-warden-engine-other"


async def test_pid_may_be_none(behind, monkeypatch, tmp_path):
    _mock(monkeypatch, _answer(pid=None))
    handle = await LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn(_spec())
    assert handle.pid is None
    assert isinstance(handle, EngineHandle)


@pytest.mark.parametrize(
    "answer",
    [
        {"run_id": RUN_ID, "pid": 1},  # no host
        {"run_id": RUN_ID, "pid": 1, "host": ""},
        {"run_id": RUN_ID, "pid": 1, "host": 7},
        {"run_id": RUN_ID, "pid": 0, "host": "h"},
        {"run_id": RUN_ID, "pid": True, "host": "h"},
        {"run_id": "", "pid": None, "host": "h"},
        ["not", "an", "object"],
    ],
)
async def test_a_bad_spawn_answer_raises_unavailable(behind, monkeypatch, tmp_path, answer):
    _mock(monkeypatch, lambda req: httpx.Response(200, json=answer))
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn(_spec())
    assert str(exc.value) == "lmw could not spawn the engine: bad response"


def _spawn_failed(errno_: int | None, strerror: str, filename: str | None) -> dict[str, Any]:
    return {"detail": "spawn failed", "errno": errno_, "strerror": strerror, "filename": filename}


@pytest.mark.parametrize(
    "strerror",
    [
        "docker: 404 pull access denied for nope/nope, repository does not exist",
        "docker: 409 Conflict. The container name is already in use",
        "lmw supports only unix:// DOCKER_HOST; set VW_ENGINE_SPAWN=python to use tcp://h:2375",
    ],
)
async def test_docker_spawn_errors_become_unavailable(behind, monkeypatch, tmp_path, strerror):
    _mock(monkeypatch, lambda req: httpx.Response(409, json=_spawn_failed(None, strerror, None)))
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn(_spec())
    # The load's last_error is the daemon's text (or lmw's), nothing added.
    assert str(exc.value) == strerror
    assert exc.value.reason == strerror


@pytest.mark.parametrize(
    ("code", "exc_type"),
    [(errno.ENOENT, FileNotFoundError), (errno.EACCES, PermissionError)],
)
async def test_a_socket_connect_failure_is_an_os_error(
    behind, monkeypatch, tmp_path, code, exc_type
):
    sock = "/var/run/docker.sock"
    _mock(
        monkeypatch,
        lambda req: httpx.Response(409, json=_spawn_failed(code, os.strerror(code), sock)),
    )
    with pytest.raises(exc_type) as exc:
        await LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn(_spec())
    assert exc.value.errno == code
    assert exc.value.filename == sock
    assert str(exc.value) == f"[Errno {code}] {os.strerror(code)}: '{sock}'"


async def test_other_spawn_failures_say_lmw_could_not_spawn(behind, monkeypatch, tmp_path):
    def refused(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    _mock(monkeypatch, refused)
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await drv.spawn(_spec())
    assert str(exc.value) == "lmw could not spawn the engine: connection refused"
    _mock(monkeypatch, lambda req: httpx.Response(503, json={"detail": "lmw is stopping"}))
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await drv.spawn(_spec())
    assert str(exc.value) == "lmw could not spawn the engine: HTTP 503: lmw is stopping"


async def test_docker_spawn_has_no_read_timeout(behind, monkeypatch, tmp_path):
    """A docker spawn may pull the image (minutes for a vLLM image): lmw answers when
    the container started, so the client sets no read timeout (docker-py sets none on a
    pull), only a connect timeout. A local spawn keeps ``SPAWN_TIMEOUT_S``."""
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.extensions["timeout"])
        body = json.loads(req.content)
        if body.get("driver") == "docker":
            return _answer()(req)
        return httpx.Response(200, json={"run_id": RUN_ID, "pid": 4242})

    _mock(monkeypatch, handler)
    await LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn(_spec())
    await lmw_driver.LmwSubprocessDriver(log_dir=str(tmp_path)).spawn(_spec())
    docker, local = seen
    assert docker == {
        "connect": lmw_internal.CONNECT_TIMEOUT_S,
        "read": None,
        "write": None,
        "pool": None,
    }
    assert local["read"] == lmw_driver.SPAWN_TIMEOUT_S == 30.0


async def _held_server(
    hold_s: float,
) -> tuple[asyncio.AbstractServer, str, set[asyncio.Task[Any]]]:
    """A plain HTTP server on 127.0.0.1 that answers every request with a docker spawn's
    200 after ``hold_s`` (lmw pulling the image). Also returns its connection tasks."""
    tasks: set[asyncio.Task[Any]] = set()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        tasks.add(task)
        head = await reader.readuntil(b"\r\n\r\n")
        length = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":", 1)[1])
        await reader.readexactly(length)
        await asyncio.sleep(hold_s)
        body = json.dumps({"run_id": RUN_ID, "pid": 4242, "host": "h"}).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}", tasks


async def test_a_docker_spawn_held_past_the_spawn_timeout_completes(behind, monkeypatch, tmp_path):
    # lmw holds the answer (a slow pull) past SPAWN_TIMEOUT_S (shrunk here from 30 s): the
    # docker spawn still gets it, where a local spawn times out at that knob.
    monkeypatch.setattr(lmw_driver, "SPAWN_TIMEOUT_S", 0.2)
    server, url, tasks = await _held_server(1.0)
    monkeypatch.setenv(lmw_internal.ENV_URL, url)
    lmw_internal.take_env()
    try:
        drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
        handle = await asyncio.wait_for(drv.spawn(_spec()), timeout=10)
        assert (handle.run_id, handle.pid) == (RUN_ID, 4242)
        assert drv.engine_host("qwen") == "h"
        local = lmw_driver.LmwSubprocessDriver(log_dir=str(tmp_path))
        with pytest.raises(lmw_internal.Unavailable) as exc:
            await asyncio.wait_for(local.spawn(_spec()), timeout=10)
        assert str(exc.value) == "lmw could not spawn the engine: timed out after 0.2 s"
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        server.close()
        await server.wait_closed()


# ---- wait, terminate ------------------------------------------------------


async def test_wait_while_the_daemon_is_away_is_quiet(behind, monkeypatch, caplog):
    """lmw retries a docker run's wait forever while the daemon cannot answer,
    so its long polls answer ``exited: false`` meanwhile: one poll after
    another, nothing logged."""
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 20:
            return httpx.Response(200, json={"exited": False})
        return httpx.Response(200, json={"exited": True, "returncode": 137})

    _mock(monkeypatch, handler)
    with caplog.at_level(logging.DEBUG):
        assert await _bounded(LmwHandle(run_id=RUN_ID, pid=None).wait()) == 137
    assert calls["n"] == 21
    # httpx's own INFO line per request aside (one per long poll, 30 s apart in
    # production, as for a local run), nothing is logged.
    assert [r for r in caplog.records if r.name != "httpx"] == []


async def test_terminate_covers_lmws_worst_case(behind, monkeypatch, tmp_path):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"returncode": 0})

    _mock(monkeypatch, handler)
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    handle = LmwHandle(run_id=RUN_ID, pid=None)
    await drv.terminate(handle, grace_s=30.0)
    assert handle.returncode == 0
    [req] = seen
    assert _path(req) == f"engines/{RUN_ID}/terminate"
    assert json.loads(req.content) == {"grace_s": 30.0}
    # stop (t+60), the bounded code wait (grace+10), remove (60), plus 30.
    assert req.extensions["timeout"]["read"] == 30 + (30 + 60) + 10 + 60 + 30


async def test_terminate_unknown_run_is_quiet(behind, monkeypatch, tmp_path):
    _mock(monkeypatch, lambda req: httpx.Response(404, json={"detail": "unknown engine run"}))
    handle = LmwHandle(run_id=RUN_ID, pid=None)
    await LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).terminate(handle, grace_s=30.0)
    assert handle.returncode is None


# ---- stats ---------------------------------------------------------------

STATS = {
    "cpu_stats": {"cpu_usage": {"total_usage": 2_500_000_000}},
    "blkio_stats": {
        "io_service_bytes_recursive": [
            {"op": "Read", "value": 100},
            {"op": "Write", "value": 7},
            {"op": "Read", "value": 23},
        ]
    },
}


@pytest.mark.parametrize(
    ("status", "body", "want"),
    [
        (200, {"stats": STATS}, STATS),
        (200, {"stats": None}, None),
        (200, {"stats": [1, 2]}, None),
        (200, {"nope": 1}, None),
        (200, None, None),
        (404, {"detail": "unknown engine run"}, None),
        (409, {"detail": "not a docker engine"}, None),
        (500, {"detail": "boom"}, None),
    ],
)
async def test_stats_returns_dict_or_none(behind, monkeypatch, tmp_path, status, body, want):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if body is None:
            return httpx.Response(status, content=b"not json")
        return httpx.Response(status, json=body)

    _mock(monkeypatch, handler)
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    assert await drv.stats(LmwHandle(run_id=RUN_ID, pid=None)) == want
    [req] = seen
    assert (req.method, _path(req)) == ("GET", f"engines/{RUN_ID}/stats")


async def test_stats_is_none_on_transport_failure(behind, monkeypatch, tmp_path):
    def refused(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    _mock(monkeypatch, refused)
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    assert await drv.stats(LmwHandle(run_id=RUN_ID, pid=None)) is None


async def test_vitals_uses_stats(behind, monkeypatch, tmp_path):
    from app.runtime.load_progress.vitals import sample_vitals

    _mock(monkeypatch, lambda req: httpx.Response(200, json={"stats": STATS}))

    async def no_apps() -> list[Any]:
        raise AssertionError("the docker path attributes no GPU memory")

    sample = await sample_vitals(
        pid=None,
        handle=LmwHandle(run_id=RUN_ID, pid=None),
        driver=LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)),
        proc_root=tmp_path / "no-proc",
        compute_apps=no_apps,
    )
    assert sample.cpu_seconds == 2.5
    assert sample.read_bytes == 123
    assert sample.gpu_mem_mib is None


# ---- shape ---------------------------------------------------------------


def test_driver_shape(tmp_path):
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    assert isinstance(drv, EngineDriver)
    assert drv.supports_engine_image is True
    assert drv.default_image == IMAGE
    # DockerSocketDriver has no sweep: the log is the pump's, truncated per spawn.
    assert not hasattr(drv, "sweep_engine_logs")
    assert callable(drv.stats)


# ---- selection -----------------------------------------------------------


class _DriverSettings:
    def __init__(
        self,
        tmp_path: Path,
        *,
        engine_spawn: str = "",
        hf_cache_dir: str = "/root/.cache/huggingface",
    ):
        self.engine_driver = "docker"
        self.engine_spawn = engine_spawn
        self.hf_cache_dir = hf_cache_dir
        self.data_dir = tmp_path
        self.engine_log_max_bytes = 0


def test_selection_docker(monkeypatch, tmp_path, caplog):
    import docker

    from app.main import _build_engine_driver
    from app.runtime.engine.docker_socket import DockerSocketDriver

    monkeypatch.setattr(docker, "from_env", lambda: object())
    monkeypatch.setenv("VLLM_ENGINE_IMAGE", "img:tag")

    # Behind lmw: lmw runs the containers.
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    drv = _build_engine_driver(_DriverSettings(tmp_path))
    assert type(drv) is LmwDockerDriver
    assert drv.default_image == "img:tag"
    assert drv._log_dir == str(tmp_path / "logs")
    assert type(_build_engine_driver(_DriverSettings(tmp_path, engine_spawn="lmw"))) is (
        LmwDockerDriver
    )
    with caplog.at_level(logging.WARNING):
        got = _build_engine_driver(_DriverSettings(tmp_path, engine_spawn="rust"))
    assert type(got) is LmwDockerDriver
    assert "VW_ENGINE_SPAWN" in caplog.text and "'rust'" in caplog.text
    # The rollback lever.
    assert (
        type(_build_engine_driver(_DriverSettings(tmp_path, engine_spawn="python")))
        is DockerSocketDriver
    )
    # Without lmw: Python's driver, whatever VW_ENGINE_SPAWN says.
    monkeypatch.delenv(lmw_internal.ENV_BEHIND)
    assert type(_build_engine_driver(_DriverSettings(tmp_path))) is DockerSocketDriver


def test_selection_docker_still_requires_the_image_and_warns(monkeypatch, tmp_path, caplog):
    from app.main import _build_engine_driver
    from app.runtime.engine.docker_socket import HFCACHE_MOUNT

    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.delenv("VLLM_ENGINE_IMAGE", raising=False)
    with pytest.raises(RuntimeError, match="VW_ENGINE_DRIVER=docker requires VLLM_ENGINE_IMAGE"):
        _build_engine_driver(_DriverSettings(tmp_path))

    monkeypatch.setenv("VLLM_ENGINE_IMAGE", "img:tag")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _build_engine_driver(_DriverSettings(tmp_path, hf_cache_dir="/data/hf"))
    assert any(
        "VW_HF_CACHE_DIR" in r.getMessage() and HFCACHE_MOUNT in r.getMessage()
        for r in caplog.records
    ), caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        _build_engine_driver(_DriverSettings(tmp_path))
    assert "VW_HF_CACHE_DIR" not in caplog.text


def test_selection_docker_behind_lmw_does_not_import_docker(tmp_path):
    script = textwrap.dedent(
        """
        import sys
        from app.main import _build_engine_driver

        class S:
            engine_driver = "docker"
            engine_spawn = ""
            hf_cache_dir = "/root/.cache/huggingface"
            data_dir = sys.argv[1]
            engine_log_max_bytes = 0

        assert "docker" not in sys.modules, "importing app.main imported docker"
        drv = _build_engine_driver(S())
        print(type(drv).__name__, "docker" in sys.modules)
        """
    )
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env.update({lmw_internal.ENV_BEHIND: "1", "VLLM_ENGINE_IMAGE": "img:tag"})
    env.pop("VW_ENGINE_SPAWN", None)
    out = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["LmwDockerDriver", "False"]


# ---- the real Supervisor over this driver -------------------------------


class _Settings:
    def __init__(self, tmp_path: Path):
        self.data_dir = str(tmp_path)
        self.hf_token_path = str(tmp_path / "tok")
        self.hf_cache_dir = str(tmp_path / "hf-cache")
        self.load_max_s = 7200.0


@dataclass
class _M:
    id: str = "qwen"
    hf_repo: str = "Qwen/Q"
    hf_revision: str = "main"
    served_model_name: str = "q"
    gpu_indices: list[int] = field(default_factory=lambda: [0])
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    dtype: str = "auto"
    gpu_memory_utilization: float = 0.9
    extra_env: dict[str, str] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)
    engine_image: str | None = None


class _Lmw:
    """lmw's engine routes for one docker run."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.exit = asyncio.Event()

    async def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        path = _path(req)
        if req.method == "POST" and path == "engines":
            return httpx.Response(
                200, json={"run_id": RUN_ID, "pid": None, "host": "vllm-warden-engine-qwen"}
            )
        if path == f"engines/{RUN_ID}/wait":
            await self.exit.wait()
            return httpx.Response(200, json={"exited": True, "returncode": 0})
        if path == f"engines/{RUN_ID}/terminate":
            self.exit.set()
            return httpx.Response(200, json={"returncode": 0})
        return httpx.Response(404, json={"detail": "unknown engine run"})


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


async def test_supervisor_with_lmw_docker_driver(behind, monkeypatch, tmp_path):
    from app.runtime.port_alloc import PortAllocator
    from app.runtime.supervisor import ModelState, Supervisor

    lmw = _Lmw()
    _mock(monkeypatch, lmw)
    spawned: list[tuple[str, int]] = []
    ports = PortAllocator(start=10000, end=10000)
    sup = Supervisor(
        _Settings(tmp_path),
        driver=LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path / "logs")),
        ports=ports,
        on_wrapper_spawn=lambda mid, pid: spawned.append((mid, pid)),
    )

    # An engine-version pin is accepted (supports_engine_image) and sent.
    pin = "vllm/vllm-openai:v0.11.0"
    port = ports.allocate()
    await sup.load(_M(engine_image=pin), port=port)
    assert sup.get_state("qwen") is ModelState.LOADING
    assert sup.get_host("qwen") == "vllm-warden-engine-qwen"
    assert sup.get_pid("qwen") is None
    assert spawned == []  # no host pid published: nothing to record
    [spawn] = [r for r in lmw.requests if _path(r) == "engines"]
    assert json.loads(spawn.content)["image"] == pin
    assert sup.get_variant("qwen").descriptor["engine_image_used"] == pin
    await _settle()
    await sup.unload("qwen", force=True)
    assert [_path(r) for r in lmw.requests if _path(r).endswith("/terminate")] == [
        f"engines/{RUN_ID}/terminate"
    ]
    assert sup.is_running("qwen") is False

    # No pin: the driver's default image is the image used.
    lmw.exit = asyncio.Event()
    lmw.requests.clear()
    await sup.load(_M(), port=port)
    [spawn] = [r for r in lmw.requests if _path(r) == "engines"]
    assert json.loads(spawn.content)["image"] == IMAGE
    assert sup.get_variant("qwen").descriptor["engine_image_used"] == IMAGE
    await _settle()
    await sup.unload("qwen", force=True)
