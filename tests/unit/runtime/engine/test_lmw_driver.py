"""The engine driver used behind ``lmw`` (app/runtime/engine/lmw_driver.py).

``lmw`` spawns, watches and stops the engine processes; this driver asks it
over the internal API (``POST /internal/v1/engines``, ``GET .../wait``,
``POST .../terminate``, ``POST /internal/v1/engines/sweep-logs``). Most tests
inject ``httpx.MockTransport`` through ``lmw_internal._transport``; the reset
test runs a real socket server, because a reset is a property of the transport.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import socket
import struct
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.runtime.engine import EngineDriver, EngineSpec, lmw_driver
from app.runtime.engine.lmw_driver import LmwDockerDriver, LmwHandle, LmwSubprocessDriver
from app.system import lmw_internal

SECRET = "cd" * 32
URL = "http://127.0.0.1:9"
RUN_ID = "0123456789abcdef0123456789abcdef"


@pytest.fixture
def behind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    # A retry waits 1 s in production; the tests do not.
    monkeypatch.setattr(lmw_driver, "RETRY_S", 0.0)


def _mock(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], Any]) -> None:
    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(handler))


def _spec(**kw: Any) -> EngineSpec:
    base: dict[str, Any] = {
        "model_id": "qwen",
        "model_arg": "Qwen/Q",
        "argv": ["vllm", "serve", "Qwen/Q", "--port", "8001"],
        "env": {"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "0"},
        "port": 8001,
        "image": "some/image:tag",
        "gpu_indices": [0],
    }
    base.update(kw)
    return EngineSpec(**base)


async def _bounded(aw: Any) -> Any:
    """A wait that loops forever on a regression fails the test instead of hanging it."""
    return await asyncio.wait_for(aw, timeout=5)


def _path(req: httpx.Request) -> str:
    return req.url.path.removeprefix("/internal/v1/")


# ---- spawn ---------------------------------------------------------------


async def test_spawn_posts_the_spec(behind, monkeypatch, tmp_path):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"run_id": RUN_ID, "pid": 4242})

    _mock(monkeypatch, handler)
    drv = LmwSubprocessDriver(log_dir=str(tmp_path / "logs"), log_max_bytes=1234)
    spec = _spec()
    handle = await drv.spawn(spec)

    assert isinstance(handle, LmwHandle)
    assert handle.pid == 4242
    assert handle.run_id == RUN_ID
    assert handle.returncode is None
    [req] = seen
    assert req.method == "POST"
    assert _path(req) == "engines"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    body = json.loads(req.content)
    assert body == {
        "model_id": "qwen",
        "argv": spec.argv,
        "env": spec.env,
        "log_dir": str(tmp_path / "logs"),
        "log_max_bytes": 1234,
    }
    assert "image" not in body and "gpu_indices" not in body


async def test_missing_binary_raises_file_not_found(behind, monkeypatch, tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "detail": "spawn failed",
                "errno": 2,
                "strerror": "No such file or directory",
                "filename": "vllm",
            },
        )

    _mock(monkeypatch, handler)
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError) as exc:
        await drv.spawn(_spec())
    # Byte-identical to what asyncio.create_subprocess_exec raised before.
    assert exc.value.errno == errno.ENOENT
    assert exc.value.strerror == os.strerror(errno.ENOENT)
    assert exc.value.filename == "vllm"
    assert str(exc.value) == "[Errno 2] No such file or directory: 'vllm'"


async def test_spawn_409_without_errno_raises_unavailable(behind, monkeypatch, tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "detail": "spawn failed",
                "errno": None,
                "strerror": "could not open the engine log",
                "filename": "vllm",
            },
        )

    _mock(monkeypatch, handler)
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await drv.spawn(_spec())
    assert not isinstance(exc.value, OSError)
    assert "could not open the engine log" in str(exc.value)


async def test_spawn_transport_error_raises_unavailable(behind, monkeypatch, tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    _mock(monkeypatch, handler)
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await drv.spawn(_spec())
    assert "connection refused" in str(exc.value)


@pytest.mark.parametrize(
    "status,body",
    [
        (500, {"detail": "boom"}),
        # lmw is exiting: its engine table refuses new spawns.
        (503, {"detail": "lmw is stopping"}),
        (422, {"detail": "argv: must not be empty"}),
        (200, {"run_id": RUN_ID}),
        (200, {"run_id": RUN_ID, "pid": True}),
        (200, ["not", "a", "dict"]),
    ],
)
async def test_spawn_other_failures_raise_unavailable(behind, monkeypatch, tmp_path, status, body):
    _mock(monkeypatch, lambda req: httpx.Response(status, json=body))
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    with pytest.raises(lmw_internal.Unavailable):
        await drv.spawn(_spec())


# ---- wait ----------------------------------------------------------------


async def test_wait_loops_until_exit(behind, monkeypatch):
    seen: list[httpx.Request] = []
    answers = [{"exited": False}, {"exited": False}, {"exited": True, "returncode": -9}]

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=answers.pop(0))

    _mock(monkeypatch, handler)
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    assert await _bounded(handle.wait()) == -9
    assert handle.returncode == -9
    assert len(seen) == 3
    for req in seen:
        assert req.method == "GET"
        assert _path(req) == f"engines/{RUN_ID}/wait"
        assert float(req.url.params["timeout_s"]) == lmw_driver.WAIT_POLL_S
    assert lmw_driver.WAIT_POLL_S == 30.0
    # Already known: no further call.
    assert await _bounded(handle.wait()) == -9
    assert len(seen) == 3


async def test_wait_retries_on_connection_error_and_logs_once(behind, monkeypatch, caplog):
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 3:
            raise httpx.ConnectError("refused", request=req)
        if calls["n"] <= 5:
            return httpx.Response(503, json={"detail": "busy"})
        return httpx.Response(200, json={"exited": True, "returncode": 0})

    _mock(monkeypatch, handler)
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    with caplog.at_level(logging.WARNING, logger=lmw_internal.__name__):
        assert await _bounded(handle.wait()) == 0
    msgs = [r.getMessage() for r in caplog.records if r.name == lmw_internal.__name__]
    assert msgs.count("lmw internal API unavailable: connection refused") == 1
    assert msgs.count("lmw internal API unavailable: HTTP 503") == 1
    assert msgs.count("lmw internal API: answering again") == 1
    assert calls["n"] == 6


async def test_wait_unknown_run_returns_minus_one(behind, monkeypatch):
    _mock(monkeypatch, lambda req: httpx.Response(404, json={"detail": "unknown engine run"}))
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    assert await _bounded(handle.wait()) == -1
    assert handle.returncode == -1


async def test_wait_client_timeout_exceeds_the_long_poll(behind, monkeypatch):
    """The client waits ``timeout_s + 10`` so lmw's answer at ``timeout_s`` is read."""
    seen: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.extensions["timeout"])
        return httpx.Response(200, json={"exited": True, "returncode": 1})

    _mock(monkeypatch, handler)
    assert await _bounded(LmwHandle(run_id=RUN_ID, pid=1).wait()) == 1
    assert seen[0]["read"] == lmw_driver.WAIT_POLL_S + 10


# ---- terminate -----------------------------------------------------------


async def test_terminate_sets_returncode(behind, monkeypatch, tmp_path):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"returncode": -15})

    _mock(monkeypatch, handler)
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    await drv.terminate(handle, grace_s=30.0)
    assert handle.returncode == -15
    assert await _bounded(handle.wait()) == -15
    [req] = seen
    assert req.method == "POST"
    assert _path(req) == f"engines/{RUN_ID}/terminate"
    assert json.loads(req.content) == {"grace_s": 30.0}
    assert req.extensions["timeout"]["read"] == 60.0


async def test_terminate_unknown_run_is_quiet(behind, monkeypatch, tmp_path):
    _mock(monkeypatch, lambda req: httpx.Response(404, json={"detail": "unknown engine run"}))
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    await drv.terminate(LmwHandle(run_id=RUN_ID, pid=4242), grace_s=30.0)


async def test_terminate_of_an_exited_handle_makes_no_call(behind, monkeypatch, tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        raise AssertionError("no call expected")

    _mock(monkeypatch, handler)
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    handle._returncode = 0
    await LmwSubprocessDriver(log_dir=str(tmp_path)).terminate(handle, grace_s=30.0)


@pytest.mark.parametrize(
    "answer",
    [
        lambda req: httpx.Response(500, json={"detail": "engine did not exit"}),
        lambda req: httpx.Response(422, json={"detail": "grace_s: bad"}),
        lambda req: httpx.Response(200, json={"rc": 1}),
    ],
)
async def test_terminate_other_failures_raise(behind, monkeypatch, tmp_path, answer):
    _mock(monkeypatch, answer)
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    with pytest.raises(lmw_internal.Unavailable):
        await LmwSubprocessDriver(log_dir=str(tmp_path)).terminate(handle, grace_s=30.0)
    assert handle.returncode is None


async def test_terminate_transport_error_raises(behind, monkeypatch, tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    _mock(monkeypatch, handler)
    with pytest.raises(lmw_internal.Unavailable):
        await LmwSubprocessDriver(log_dir=str(tmp_path)).terminate(
            LmwHandle(run_id=RUN_ID, pid=1), grace_s=30.0
        )


# ---- sweep ---------------------------------------------------------------


def test_sweep_returns_rotated_and_degrades_to_zero(behind, monkeypatch, tmp_path, caplog):
    seen: list[httpx.Request] = []

    def ok(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"rotated": 2})

    _mock(monkeypatch, ok)
    drv = LmwSubprocessDriver(log_dir=str(tmp_path), log_max_bytes=1000)
    assert drv.sweep_engine_logs({"b", "a"}) == 2
    [req] = seen
    assert req.method == "POST"
    assert _path(req) == "engines/sweep-logs"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    assert json.loads(req.content) == {
        "log_dir": str(tmp_path),
        "log_max_bytes": 1000,
        "model_ids": ["a", "b"],
    }
    assert req.extensions["timeout"]["read"] == 30.0

    def refused(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    _mock(monkeypatch, refused)
    with caplog.at_level(logging.WARNING, logger=lmw_internal.__name__):
        assert drv.sweep_engine_logs({"a"}) == 0
        assert drv.sweep_engine_logs({"a"}) == 0
    assert caplog.text.count("connection refused") == 1

    for bad in (
        httpx.Response(500, json={"detail": "x"}),
        httpx.Response(422, json={"detail": "x"}),
        httpx.Response(200, json={"rotated": "two"}),
    ):
        _mock(monkeypatch, lambda req, bad=bad: bad)
        assert drv.sweep_engine_logs({"a"}) == 0


# ---- contract, host --------------------------------------------------------


def test_driver_shape(tmp_path):
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    assert drv.supports_engine_image is False
    assert drv.engine_host("qwen") == "127.0.0.1"
    assert isinstance(drv, EngineDriver)


# ---- selection -------------------------------------------------------------


class _DriverSettings:
    def __init__(self, tmp_path: Path, *, engine_driver: str = "local", engine_spawn: str = ""):
        self.engine_driver = engine_driver
        self.engine_spawn = engine_spawn
        self.hf_cache_dir = "/root/.cache/huggingface"
        self.data_dir = tmp_path
        self.engine_log_max_bytes = 777


def test_selection(monkeypatch, tmp_path, caplog):
    import docker

    from app.main import _build_engine_driver
    from app.runtime.engine.docker_socket import DockerSocketDriver
    from app.runtime.engine.local_subprocess import LocalSubprocessDriver

    # Not behind lmw: the in-process driver, whatever VW_ENGINE_SPAWN says.
    monkeypatch.delenv(lmw_internal.ENV_BEHIND, raising=False)
    assert type(_build_engine_driver(_DriverSettings(tmp_path))) is LocalSubprocessDriver
    assert (
        type(_build_engine_driver(_DriverSettings(tmp_path, engine_spawn="lmw")))
        is LocalSubprocessDriver
    )

    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    drv = _build_engine_driver(_DriverSettings(tmp_path))
    assert type(drv) is LmwSubprocessDriver
    assert drv._log_dir == str(tmp_path / "logs")
    assert drv._log_max_bytes == 777
    assert type(_build_engine_driver(_DriverSettings(tmp_path, engine_spawn="lmw"))) is (
        LmwSubprocessDriver
    )
    # The rollback lever.
    assert (
        type(_build_engine_driver(_DriverSettings(tmp_path, engine_spawn="python")))
        is LocalSubprocessDriver
    )
    # An unknown value: lmw, with a warning naming it.
    with caplog.at_level(logging.WARNING):
        got = _build_engine_driver(_DriverSettings(tmp_path, engine_spawn="rust"))
    assert type(got) is LmwSubprocessDriver
    assert "VW_ENGINE_SPAWN" in caplog.text and "'rust'" in caplog.text

    # The docker driver behind lmw: lmw runs the containers too
    # (test_lmw_docker_driver.py), and the rollback lever applies to it as well.
    monkeypatch.setattr(docker, "from_env", lambda: object())
    monkeypatch.setenv("VLLM_ENGINE_IMAGE", "img:tag")
    assert (
        type(_build_engine_driver(_DriverSettings(tmp_path, engine_driver="docker")))
        is LmwDockerDriver
    )
    assert (
        type(
            _build_engine_driver(
                _DriverSettings(tmp_path, engine_driver="docker", engine_spawn="python")
            )
        )
        is DockerSocketDriver
    )


def test_load_settings_reads_vw_engine_spawn(monkeypatch):
    from app.config import load_settings

    monkeypatch.setenv("VW_COOKIE_SECRET", "x" * 40)
    monkeypatch.setenv("VW_CONTAINER_GPU_COUNT", "0")
    monkeypatch.delenv("VW_ENGINE_SPAWN", raising=False)
    assert load_settings().engine_spawn == ""
    monkeypatch.setenv("VW_ENGINE_SPAWN", "python")
    assert load_settings().engine_spawn == "python"


# ---- the real Supervisor over this driver ---------------------------------


class _Settings:
    def __init__(self, tmp_path: Path):
        self.data_dir = str(tmp_path)
        self.hf_token_path = str(tmp_path / "tok")
        self.hf_cache_dir = str(tmp_path / "hf-cache")
        self.load_max_s = 7200.0


class _M:
    id = "qwen"
    hf_repo = "Qwen/Q"
    hf_revision = "main"
    served_model_name = "q"
    gpu_indices = [0]
    tensor_parallel_size = 1
    max_model_len = 4096
    dtype = "auto"
    gpu_memory_utilization = 0.9
    extra_env: dict[str, str] = {}
    extra_args: list[str] = []


class _Lmw:
    """A stand-in for lmw's engine routes: one run, exits when told."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.exit = asyncio.Event()
        self.rc = -9

    async def __call__(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        path = _path(req)
        if req.method == "POST" and path == "engines":
            return httpx.Response(200, json={"run_id": RUN_ID, "pid": 5151})
        if path == f"engines/{RUN_ID}/wait":
            await self.exit.wait()
            return httpx.Response(200, json={"exited": True, "returncode": self.rc})
        if path == f"engines/{RUN_ID}/terminate":
            self.rc = -15
            self.exit.set()
            return httpx.Response(200, json={"returncode": self.rc})
        return httpx.Response(404, json={"detail": "unknown engine run"})


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


async def test_supervisor_load_and_unload_with_lmw_driver(behind, monkeypatch, tmp_path):
    from app.runtime.port_alloc import PortAllocator
    from app.runtime.supervisor import UNLOAD_GRACE_SECONDS, ModelState, Supervisor

    lmw = _Lmw()
    _mock(monkeypatch, lmw)
    spawned: list[tuple[str, int]] = []
    ports = PortAllocator(start=10000, end=10000)
    sup = Supervisor(
        _Settings(tmp_path),
        driver=LmwSubprocessDriver(log_dir=str(tmp_path / "logs")),
        ports=ports,
        on_wrapper_spawn=lambda mid, pid: spawned.append((mid, pid)),
    )

    # Load, then the engine dies on its own: on_exit(-9), claim and port released.
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    port = ports.allocate()
    await sup.load(_M(), port=port, on_exit=on_exit)
    assert sup.get_state("qwen") is ModelState.LOADING
    assert sup.get_pid("qwen") == 5151
    assert sup.is_running("qwen")
    assert spawned == [("qwen", 5151)]
    assert sup.gpus.all_claims() == {0: "qwen"}
    lmw.exit.set()
    await _settle()
    assert exits == [-9]
    assert sup.gpus.all_claims() == {}
    assert sup.is_running("qwen") is False
    assert ports.allocate() == port

    # Load again, then unload: terminate with the supervisor's grace.
    lmw.exit = asyncio.Event()
    lmw.rc = -9
    lmw.requests.clear()
    await sup.load(_M(), port=port, on_exit=on_exit)
    await _settle()
    await sup.unload("qwen", force=True)
    [term] = [r for r in lmw.requests if _path(r).endswith("/terminate")]
    assert json.loads(term.content) == {"grace_s": UNLOAD_GRACE_SECONDS}
    assert sup.gpus.all_claims() == {}
    assert sup.is_running("qwen") is False
    assert exits == [-9]  # unload cancels the watcher: no second on_exit
    assert ports.allocate() == port


# ---- a real socket --------------------------------------------------------


def _read_request(conn: socket.socket) -> None:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            return
        data += chunk


@pytest.fixture
def reset_then_answer() -> Iterator[Callable[[bytes], str]]:
    """A server that resets its first connection after reading the request
    and answers the second with ``body``."""
    socks: list[socket.socket] = []
    threads: list[threading.Thread] = []

    def start(body: bytes) -> str:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(2)
        socks.append(srv)

        def run() -> None:
            conn, _ = srv.accept()
            _read_request(conn)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            conn.close()  # RST
            conn, _ = srv.accept()
            with conn:
                _read_request(conn)
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    b"Content-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body)
                )

        t = threading.Thread(target=run, daemon=True)
        t.start()
        threads.append(t)
        return f"http://127.0.0.1:{srv.getsockname()[1]}"

    yield start
    for s in socks:
        s.close()
    for t in threads:
        t.join(timeout=10)


async def test_wait_survives_a_reset_connection(behind, monkeypatch, reset_then_answer):
    url = reset_then_answer(json.dumps({"exited": True, "returncode": 3}).encode())
    monkeypatch.setenv(lmw_internal.ENV_URL, url)
    lmw_internal.take_env()
    handle = LmwHandle(run_id=RUN_ID, pid=4242)
    assert await asyncio.wait_for(handle.wait(), timeout=20) == 3
    assert handle.returncode == 3
