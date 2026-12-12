"""The docker engine driver (``LmwDockerDriver`` in
app/runtime/engine/lmw_driver.py).

``lmw`` runs the engine containers (lmw/src/engine/docker/). The driver builds
the docker ``spawn`` part of ``POST /internal/v1/models/<id>/load`` (sent by
``LmwSupervisor``). The tests
inject ``httpx.MockTransport`` through ``lmw_internal._transport``, or run the
supervisor against ``FakeLmw`` (tests/unit/runtime/fake_lmw.py).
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


async def _docker_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, answer: Any) -> Exception:
    """The error ``LmwSupervisor.load`` raises with this driver when lmw answers
    the load with ``answer`` (a response, or a transport error)."""
    from tests.unit.runtime.lmw_sup import make_supervisor, stop_watchers

    for key in KNOBS:
        monkeypatch.delenv(key, raising=False)
    sup, fake = make_supervisor(
        _Settings(tmp_path),
        monkeypatch,
        driver=LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path / "logs")),
    )
    fake.docker, fake.pid = True, None
    fake.load_answer = answer
    try:
        await sup.load(_M(), port=10001)
    except Exception as e:  # noqa: BLE001 -- the error is what the test reads
        return e
    finally:
        await stop_watchers()
    raise AssertionError("the load did not fail")


# ---- the spawn body ------------------------------------------------------


def test_spawn_body_is_the_docker_spec(behind, tmp_path):
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path / "logs"))
    spec = _spec(backend="vllm")
    body = drv.spawn_body(spec)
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
        # The engine gets its own IPC namespace; /dev/shm is sized by shm_size.
        "ipc_mode": "private",
        "network": "vllm-warden_default",
    }
    assert list(body["env"]) == list(spec.env)


def test_spawn_sends_the_pinned_image_and_the_env_knobs(behind, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_ENGINE_SHM_SIZE", "2g")
    # Empty means "not set": lmw then leaves the key out.
    monkeypatch.setenv("VLLM_ENGINE_IPC_MODE", "")
    monkeypatch.setenv("VW_ENGINE_NETWORK", "my_net")
    drv = LmwDockerDriver(image=IMAGE, log_dir="rel/logs")
    body = drv.spawn_body(_spec(image="vllm/vllm-openai:v0.11.0", backend="llamacpp"))
    assert body["image"] == "vllm/vllm-openai:v0.11.0"
    assert body["backend"] == "llamacpp"
    assert (body["shm_size"], body["ipc_mode"], body["network"]) == ("2g", "", "my_net")
    # Absolute: lmw would resolve a relative path against its own directory.
    assert body["log_dir"] == os.path.abspath("rel/logs")


def test_knobs_are_read_when_the_driver_is_built(monkeypatch, tmp_path):
    for key in KNOBS:
        monkeypatch.delenv(key, raising=False)
    assert lmw_driver.read_engine_knobs() == ("16g", "private", "vllm-warden_default")
    monkeypatch.setenv("VLLM_ENGINE_SHM_SIZE", "1g")
    monkeypatch.setenv("VLLM_ENGINE_IPC_MODE", "")
    monkeypatch.setenv("VW_ENGINE_NETWORK", "n")
    knobs = lmw_driver.read_engine_knobs()
    assert (knobs.shm_size, knobs.ipc_mode, knobs.network) == ("1g", "", "n")
    # The module constants are read once, at import, through the same helper.
    assert (
        lmw_driver.ENGINE_SHM_SIZE,
        lmw_driver.ENGINE_IPC_MODE,
        lmw_driver.ENGINE_NETWORK,
    ) == tuple(lmw_driver._IMPORT_KNOBS)


def test_ipc_mode_host_can_be_restored(behind, monkeypatch, tmp_path):
    """An operator who needs the host IPC namespace back sets it explicitly."""
    monkeypatch.setenv("VLLM_ENGINE_IPC_MODE", "host")
    body = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn_body(_spec())
    assert body["ipc_mode"] == "host"


def test_spawn_body_matches_the_goldens(behind, monkeypatch, tmp_path):
    """For every golden case, the body is the one lmw/tests/docker_golden.rs
    replays (``spawn_request``): the spec, the image or ``DRIVER_IMAGE``, and the
    case's ``driver_env`` knobs over the defaults."""
    cases = sorted((REPO / "tests/fixtures/docker_driver/cases").glob("*.json"))
    assert cases
    defaults = {
        "VLLM_ENGINE_SHM_SIZE": "16g",
        "VLLM_ENGINE_IPC_MODE": "private",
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
        s = case["spec"]
        spec = EngineSpec(**s)
        body = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path)).spawn_body(spec)
        env = {**defaults, **case.get("driver_env", {})}
        assert body == {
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
        }, path.name


def test_engine_host_fallback_unsuffixed(tmp_path):
    # The un-suffixed name; the supervisor keeps the name lmw answers for each
    # load (test_supervisor_with_lmw_docker_driver).
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    assert drv.engine_host("other") == "vllm-warden-engine-other"


# ---- the load's answer -----------------------------------------------------


def test_pid_may_be_none():
    answer = lmw_internal.RawAnswer(status=200, body={"run_id": RUN_ID, "pid": None, "host": "h"})
    run_id, pid, _ = lmw_driver.spawn_result(answer, docker=True)
    assert (run_id, pid) == (RUN_ID, None)
    handle = LmwHandle(run_id=run_id, pid=pid)
    assert handle.pid is None
    assert isinstance(handle, EngineHandle)


@pytest.mark.parametrize(
    "answer",
    [
        {"run_id": RUN_ID, "pid": 1, "generation": 1},  # no host
        {"run_id": RUN_ID, "pid": 1, "host": "", "generation": 1},
        {"run_id": RUN_ID, "pid": 1, "host": 7, "generation": 1},
        {"run_id": RUN_ID, "pid": 0, "host": "h", "generation": 1},
        {"run_id": RUN_ID, "pid": True, "host": "h", "generation": 1},
        {"run_id": "", "pid": None, "host": "h", "generation": 1},
        ["not", "an", "object"],
    ],
)
async def test_a_bad_spawn_answer_raises_unavailable(monkeypatch, tmp_path, answer):
    err = await _docker_load(monkeypatch, tmp_path, httpx.Response(200, json=answer))
    assert isinstance(err, lmw_internal.Unavailable)
    assert str(err) == "lmw could not load the model: bad response"


def _spawn_failed(errno_: int | None, strerror: str, filename: str | None) -> dict[str, Any]:
    return {"detail": "spawn failed", "errno": errno_, "strerror": strerror, "filename": filename}


@pytest.mark.parametrize(
    "strerror",
    [
        "docker: 404 pull access denied for nope/nope, repository does not exist",
        "docker: 409 Conflict. The container name is already in use",
        "Install paramiko package to enable ssh:// support",
    ],
)
async def test_docker_spawn_errors_become_unavailable(monkeypatch, tmp_path, strerror):
    answer = httpx.Response(409, json=_spawn_failed(None, strerror, None))
    err = await _docker_load(monkeypatch, tmp_path, answer)
    assert isinstance(err, lmw_internal.Unavailable)
    # The load's last_error is the daemon's text (or lmw's), nothing added.
    assert str(err) == strerror
    assert err.reason == strerror


@pytest.mark.parametrize(
    ("code", "exc_type"),
    [(errno.ENOENT, FileNotFoundError), (errno.EACCES, PermissionError)],
)
async def test_a_socket_connect_failure_is_an_os_error(monkeypatch, tmp_path, code, exc_type):
    sock = "/var/run/docker.sock"
    answer = httpx.Response(409, json=_spawn_failed(code, os.strerror(code), sock))
    err = await _docker_load(monkeypatch, tmp_path, answer)
    assert isinstance(err, exc_type)
    assert err.errno == code
    assert err.filename == sock
    assert str(err) == f"[Errno {code}] {os.strerror(code)}: '{sock}'"


async def test_other_spawn_failures_say_lmw_could_not_spawn(monkeypatch, tmp_path):
    # lmw is stopping: its engine table refuses the spawn.
    answer = httpx.Response(503, json={"detail": "lmw is stopping"})
    err = await _docker_load(monkeypatch, tmp_path, answer)
    assert str(err) == "lmw could not spawn the engine: HTTP 503: lmw is stopping"
    # The load never reached lmw.
    err = await _docker_load(monkeypatch, tmp_path, httpx.ConnectError("refused"))
    assert str(err) == "lmw could not load the model: connection refused"


# ---- shape ---------------------------------------------------------------


def test_driver_shape(tmp_path):
    drv = LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path))
    assert isinstance(drv, EngineDriver)
    assert drv.supports_engine_image is True
    assert drv.default_image == IMAGE


# ---- selection -----------------------------------------------------------


class _DriverSettings:
    def __init__(
        self,
        tmp_path: Path,
        *,
        hf_cache_dir: str = "/root/.cache/huggingface",
    ):
        self.engine_driver = "docker"
        self.hf_cache_dir = hf_cache_dir
        self.data_dir = tmp_path
        self.engine_log_max_bytes = 0


@pytest.mark.parametrize("behind", [True, False])
def test_selection_docker(monkeypatch, tmp_path, behind):
    from app.main import _build_engine_driver

    monkeypatch.setenv("VLLM_ENGINE_IMAGE", "img:tag")
    # Whatever VW_BEHIND_LMW says, lmw runs the containers.
    if behind:
        monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    else:
        monkeypatch.delenv(lmw_internal.ENV_BEHIND, raising=False)
    drv = _build_engine_driver(_DriverSettings(tmp_path))
    assert type(drv) is LmwDockerDriver
    assert drv.default_image == "img:tag"
    assert drv._log_dir == str(tmp_path / "logs")


def test_selection_docker_still_requires_the_image_and_warns(monkeypatch, tmp_path, caplog):
    from app.main import _build_engine_driver
    from app.runtime.engine.lmw_driver import HFCACHE_MOUNT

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


# ---- the supervisor over this driver -------------------------------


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


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


async def test_supervisor_with_lmw_docker_driver(monkeypatch, tmp_path):
    """The supervisor runs this driver's engines through lmw's model table
    (tests/unit/runtime/fake_lmw.py): an engine-version pin is accepted and sent
    in the docker spawn; without one the driver's default image runs."""
    from app.runtime.lmw_supervisor import LmwPortAllocator
    from app.runtime.supervisor import ModelState
    from tests.unit.runtime.lmw_sup import make_supervisor, stop_watchers

    for key in KNOBS:
        monkeypatch.delenv(key, raising=False)
    ports = LmwPortAllocator()
    sup, fake = make_supervisor(
        _Settings(tmp_path),
        monkeypatch,
        driver=LmwDockerDriver(image=IMAGE, log_dir=str(tmp_path / "logs")),
        ports=ports,
    )
    fake.docker, fake.pid = True, None

    # An engine-version pin is accepted (supports_engine_image) and sent.
    pin = "vllm/vllm-openai:v0.11.0"
    port = ports.allocate()
    await sup.load(_M(engine_image=pin), port=port)
    assert sup.get_state("qwen") is ModelState.LOADING
    assert sup.get_host("qwen") == "vllm-warden-engine-qwen"
    assert sup.get_pid("qwen") is None
    [body] = fake.bodies("models/qwen/load")
    assert body["spawn"]["driver"] == "docker"
    assert body["spawn"]["image"] == pin
    assert sup.get_variant("qwen").descriptor["engine_image_used"] == pin
    await _settle()
    await sup.unload("qwen", force=True)
    assert fake.bodies("models/qwen/unload") == [{"force": True}]
    assert sup.is_running("qwen") is False

    # No pin: the driver's default image is the image used.
    fake.requests.clear()
    await sup.load(_M(), port=port)
    [body] = fake.bodies("models/qwen/load")
    assert body["spawn"]["image"] == IMAGE
    assert sup.get_variant("qwen").descriptor["engine_image_used"] == IMAGE
    await _settle()
    await sup.unload("qwen", force=True)
    await stop_watchers()
