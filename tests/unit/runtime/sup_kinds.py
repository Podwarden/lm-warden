"""Run a supervisor test against both supervisors: ``Supervisor`` (the state in
Python) and ``LmwSupervisor`` (the state in ``lmw``, here the stand-in
``FakeLmw`` from tests/unit/runtime/fake_lmw.py).

``Harness.register`` puts a running model in a given state the way each one
can: the Python supervisor by its private tables (as these tests always did),
``LmwSupervisor`` through its public ``load`` and marks. ``Harness.terminated``
says how the engine was stopped: ``os.killpg`` signals for the Python one, the
``unload`` calls ``lmw`` received for the other.
"""

from __future__ import annotations

import asyncio
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.runtime.engine.local_subprocess import LocalHandle
from app.runtime.supervisor import ModelState, Supervisor
from app.system import lmw_internal
from tests.unit.runtime.fake_lmw import FakeLmw

KINDS = ("python", "lmw")
SECRET = "ef" * 32


class _Row:
    hf_repo = "Qwen/Qwen3.5-9B"
    hf_revision = "main"
    max_model_len = 8192
    dtype = "auto"
    gpu_memory_utilization = 0.90
    extra_env: dict = {}

    def __init__(self, model_id: str, gpus: list[int]) -> None:
        self.id = model_id
        self.served_model_name = f"{model_id}-served"
        self.gpu_indices = list(gpus)
        self.tensor_parallel_size = len(gpus)


class Harness:
    def __init__(
        self, kind: str, settings: Any, monkeypatch: pytest.MonkeyPatch, **kw: Any
    ) -> None:
        self.kind = kind
        self.fake: FakeLmw | None = None
        if kind == "python":
            self.sup: Any = Supervisor(settings, **kw)
            return
        from app.runtime import lmw_supervisor
        from app.runtime.engine.lmw_driver import LmwSubprocessDriver
        from app.runtime.lmw_supervisor import LmwSupervisor

        monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
        monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
        monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
        lmw_internal.take_env()
        self.fake = FakeLmw(secret=SECRET)
        monkeypatch.setattr(lmw_internal, "_transport", self.fake.transport())
        monkeypatch.setattr(lmw_supervisor, "RETRY_S", 0.0)
        kw.setdefault("driver", LmwSubprocessDriver(log_dir=str(settings.data_dir)))
        self.sup = LmwSupervisor(settings, **kw)

    async def register(
        self,
        model_id: str = "m1",
        state: ModelState | None = ModelState.LOADING,
        gpus: tuple[int, ...] = (0,),
        port: int = 10001,
    ) -> Any:
        """A running engine for ``model_id`` in ``state``; the Python kind's proc mock."""
        if self.kind == "python":
            proc = MagicMock()
            proc.pid = 4242
            proc.returncode = None

            async def fake_wait() -> int:
                proc.returncode = 0
                return 0

            proc.wait = AsyncMock(side_effect=fake_wait)
            self.sup._handles[model_id] = LocalHandle(proc)
            self.sup._ports[model_id] = port
            if state is not None:
                self.sup._state[model_id] = state
            self.sup.gpus.claim(model_id, list(gpus))
            return proc
        await self.sup.load(_Row(model_id, list(gpus)), port=port)
        if state in (ModelState.WARMING, ModelState.READY):
            await self.sup.mark_warming(model_id)
        if state is ModelState.READY:
            await self.sup.mark_ready(model_id)
        return None

    async def exit(self, model_id: str = "m1", rc: int = 0) -> None:
        """The engine exits by itself; returns once the supervisor saw it."""
        if self.kind == "python":
            await self.sup._watch_exit(model_id, None)
            return
        assert self.fake is not None
        watcher = self.sup._watchers[model_id]
        self.fake.exit_engine(model_id, rc)
        await asyncio.wait_for(watcher, timeout=5)

    @contextmanager
    def terminated(self) -> Iterator[list[Any]]:
        """Collects how engines were stopped inside the block: ``(pid, signal)``
        for the Python kind, ``(model_id, force)`` for lmw."""
        if self.kind == "python":
            sent: list[Any] = []
            with patch("os.killpg", side_effect=lambda pid, sig: sent.append((pid, sig))):
                yield sent
            return
        assert self.fake is not None
        n = len(self.fake.requests)
        out: list[Any] = []
        yield out
        for _, path, body in self.fake.requests[n:]:
            if path.endswith("/unload"):
                out.append((path.split("/")[1], body["force"]))

    def sigterm(self, model_id: str = "m1", *, force: bool) -> Any:
        """What ``terminated`` holds after one unload of ``model_id``."""
        return (4242, signal.SIGTERM) if self.kind == "python" else (model_id, force)

    async def close(self) -> None:
        tasks = [t for t in self.sup._watchers.values() if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks)


def lmw_skip(kind: str, why: str) -> None:
    if kind == "lmw":
        pytest.skip(f"LmwSupervisor: {why}")
