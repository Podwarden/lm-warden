"""The local engine driver (app/runtime/engine/lmw_driver.py).

``lmw`` spawns, watches and stops the engine processes. The driver builds the
``spawn`` part of ``POST /internal/v1/models/<id>/load``, and ``spawn_result``
reads lmw's answer to it; ``LmwSupervisor`` sends the load
(tests/unit/runtime/test_lmw_supervisor.py).
"""

from __future__ import annotations

import asyncio
import errno
import os
from pathlib import Path
from typing import Any

import pytest

from app.runtime.engine import EngineDriver, EngineSpec, lmw_driver
from app.runtime.engine.lmw_driver import LmwDockerDriver, LmwSubprocessDriver
from app.system import lmw_internal

SECRET = "cd" * 32
URL = "http://127.0.0.1:9"
RUN_ID = "0123456789abcdef0123456789abcdef"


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


# ---- the spawn body and its answer ------------------------------------------


def _answer(status: int, body: Any) -> lmw_internal.RawAnswer:
    return lmw_internal.RawAnswer(status=status, body=body)


def test_spawn_body_is_the_spec(tmp_path):
    drv = LmwSubprocessDriver(log_dir=str(tmp_path / "logs"), log_max_bytes=1234)
    spec = _spec()
    body = drv.spawn_body(spec)
    assert body == {
        "model_id": "qwen",
        "argv": spec.argv,
        "env": spec.env,
        "log_dir": str(tmp_path / "logs"),
        "log_max_bytes": 1234,
    }
    assert "image" not in body and "gpu_indices" not in body
    # The run id and the pid of a good answer.
    run_id, pid, _ = lmw_driver.spawn_result(
        _answer(200, {"run_id": RUN_ID, "pid": 4242}), docker=False
    )
    assert (run_id, pid) == (RUN_ID, 4242)


def test_missing_binary_raises_file_not_found():
    answer = _answer(
        409,
        {
            "detail": "spawn failed",
            "errno": 2,
            "strerror": "No such file or directory",
            "filename": "vllm",
        },
    )
    with pytest.raises(FileNotFoundError) as exc:
        lmw_driver.spawn_result(answer, docker=False)
    # Byte-identical to what asyncio.create_subprocess_exec raised before.
    assert exc.value.errno == errno.ENOENT
    assert exc.value.strerror == os.strerror(errno.ENOENT)
    assert exc.value.filename == "vllm"
    assert str(exc.value) == "[Errno 2] No such file or directory: 'vllm'"


def test_spawn_409_without_errno_raises_unavailable():
    answer = _answer(
        409,
        {
            "detail": "spawn failed",
            "errno": None,
            "strerror": "could not open the engine log",
            "filename": "vllm",
        },
    )
    with pytest.raises(lmw_internal.Unavailable) as exc:
        lmw_driver.spawn_result(answer, docker=False)
    assert not isinstance(exc.value, OSError)
    assert "could not open the engine log" in str(exc.value)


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
def test_spawn_other_failures_raise_unavailable(status, body):
    with pytest.raises(lmw_internal.Unavailable) as exc:
        lmw_driver.spawn_result(_answer(status, body), docker=False)
    assert str(exc.value).startswith(lmw_driver.SPAWN_PREFIX)


# ---- contract, host --------------------------------------------------------


def test_driver_shape(tmp_path):
    drv = LmwSubprocessDriver(log_dir=str(tmp_path))
    assert drv.supports_engine_image is False
    assert drv.engine_host("qwen") == "127.0.0.1"
    assert isinstance(drv, EngineDriver)


# ---- selection -------------------------------------------------------------


class _DriverSettings:
    def __init__(self, tmp_path: Path, *, engine_driver: str = "local"):
        self.engine_driver = engine_driver
        self.hf_cache_dir = "/root/.cache/huggingface"
        self.data_dir = tmp_path
        self.engine_log_max_bytes = 777


@pytest.mark.parametrize("behind", [True, False])
def test_selection(monkeypatch, tmp_path, behind):
    from app.main import _build_engine_driver

    # Whatever VW_BEHIND_LMW says, the driver is the lmw one.
    if behind:
        monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    else:
        monkeypatch.delenv(lmw_internal.ENV_BEHIND, raising=False)
    drv = _build_engine_driver(_DriverSettings(tmp_path))
    assert type(drv) is LmwSubprocessDriver
    assert drv._log_dir == str(tmp_path / "logs")
    assert drv._log_max_bytes == 777

    # The docker driver too: lmw runs the containers (test_lmw_docker_driver.py).
    monkeypatch.setenv("VLLM_ENGINE_IMAGE", "img:tag")
    assert (
        type(_build_engine_driver(_DriverSettings(tmp_path, engine_driver="docker")))
        is LmwDockerDriver
    )


# ---- the supervisor over this driver ---------------------------------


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


async def _settle() -> None:
    for _ in range(50):
        await asyncio.sleep(0)


async def test_supervisor_load_and_unload_with_lmw_driver(monkeypatch, tmp_path):
    """The supervisor runs this driver's engines through lmw's model table
    (tests/unit/runtime/fake_lmw.py): the load's spawn is this driver's body; an
    exit reaches ``on_exit`` and frees the claim and the port; an unload ends the
    run without a second ``on_exit``."""
    from app.runtime.lmw_supervisor import LmwPortAllocator
    from app.runtime.supervisor import ModelState
    from tests.unit.runtime.lmw_sup import make_supervisor, stop_watchers

    ports = LmwPortAllocator()
    driver = LmwSubprocessDriver(log_dir=str(tmp_path / "logs"))
    sup, fake = make_supervisor(_Settings(tmp_path), monkeypatch, driver=driver, ports=ports)
    fake.pid = 5151

    # Load, then the engine dies on its own: on_exit(-9), claim and port released.
    exits: list[int] = []

    async def on_exit(rc: int) -> None:
        exits.append(rc)

    port = ports.allocate()
    await sup.load(_M(), port=port, on_exit=on_exit)
    [body] = fake.bodies("models/qwen/load")
    assert set(body["spawn"]) == {"model_id", "argv", "env", "log_dir", "log_max_bytes"}
    assert body["spawn"]["log_dir"] == os.path.abspath(tmp_path / "logs")
    assert sup.get_state("qwen") is ModelState.LOADING
    assert sup.get_pid("qwen") == 5151
    assert sup.is_running("qwen")
    assert sup.gpus.all_claims() == {0: "qwen"}
    fake.exit_engine("qwen", -9)
    await asyncio.wait_for(sup._watchers["qwen"], timeout=5)
    assert exits == [-9]
    assert sup.gpus.all_claims() == {}
    assert sup.is_running("qwen") is False
    assert ports.allocate() == port

    # Load again, then unload: lmw ends the run.
    await sup.load(_M(), port=port, on_exit=on_exit)
    await _settle()
    await sup.unload("qwen", force=True)
    assert fake.bodies("models/qwen/unload") == [{"force": True}]
    assert sup.gpus.all_claims() == {}
    assert sup.is_running("qwen") is False
    assert exits == [-9]  # unload cancels the watcher: no second on_exit
    assert ports.allocate() == port
    await stop_watchers()
