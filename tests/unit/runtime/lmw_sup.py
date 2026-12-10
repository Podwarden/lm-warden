"""Build an ``LmwSupervisor`` for a unit test, its state in the stand-in ``FakeLmw``
(tests/unit/runtime/fake_lmw.py) served through ``lmw_internal._transport``.

``make_supervisor`` returns the supervisor and the fake. Its default driver is a
``RecordingDriver``: an ``LmwSubprocessDriver`` that keeps every ``EngineSpec`` the
supervisor turns into a spawn (``spawned``), and, like the stand-in drivers these
tests used before, says whether it can swap the engine image and which image it
runs by default. ``register`` puts a running model in a given state through the
public ``load`` and marks; ``unloads`` collects the unload calls ``lmw`` received.
Supervisors made here are stopped by ``stop_watchers`` (their exit watchers
long-poll the fake until then).
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest

from app.runtime import lmw_supervisor
from app.runtime.engine import EngineSpec
from app.runtime.engine.lmw_driver import LmwDockerDriver, LmwSubprocessDriver
from app.runtime.lmw_supervisor import LmwSupervisor
from app.runtime.supervisor import ModelState
from app.system import lmw_internal
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "ef" * 32
URL = "http://127.0.0.1:9"

_made: list[LmwSupervisor] = []


class _Recording:
    """Keeps every spec turned into a spawn body."""

    spawned: list[EngineSpec]

    def spawn_body(self, spec: EngineSpec) -> dict[str, Any]:
        self.spawned.append(spec)
        return super().spawn_body(spec)  # type: ignore[misc]

    @property
    def spec(self) -> EngineSpec | None:
        """The last spec, or None when nothing was spawned."""
        return self.spawned[-1] if self.spawned else None


class RecordingDriver(_Recording, LmwSubprocessDriver):
    """``LmwSubprocessDriver`` that records its specs. ``supports_engine_image``
    (False for the real subprocess driver) and ``default_image`` (none) are
    settable, as the stand-in drivers' were."""

    def __init__(
        self,
        *,
        log_dir: str,
        supports_engine_image: bool = True,
        default_image: str | None = None,
    ) -> None:
        super().__init__(log_dir=log_dir)
        self.spawned = []
        self.supports_engine_image = supports_engine_image
        if default_image is not None:
            self.default_image = default_image


class RecordingDockerDriver(_Recording, LmwDockerDriver):
    """``LmwDockerDriver`` that records its specs."""

    def __init__(self, *, image: str, log_dir: str) -> None:
        super().__init__(image=image, log_dir=log_dir)
        self.spawned = []


def fake_lmw(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> FakeLmw:
    """Point ``lmw_internal`` at a new ``FakeLmw`` (``kw`` are its fields)."""
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET, **kw)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    monkeypatch.setattr(lmw_supervisor, "RETRY_S", 0.0)
    return fake


def make_supervisor(
    settings: Any, monkeypatch: pytest.MonkeyPatch, **kw: Any
) -> tuple[LmwSupervisor, FakeLmw]:
    """An ``LmwSupervisor`` over a new ``FakeLmw``; ``kw`` go to the supervisor
    (default driver: a ``RecordingDriver`` logging under ``settings.data_dir``)."""
    fake = fake_lmw(monkeypatch)
    kw.setdefault("driver", RecordingDriver(log_dir=str(settings.data_dir)))
    sup = LmwSupervisor(settings, **kw)
    _made.append(sup)
    return sup, fake


class Row:
    """A model row with what a load reads."""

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


async def register(
    sup: LmwSupervisor,
    model_id: str = "m1",
    state: ModelState = ModelState.LOADING,
    gpus: tuple[int, ...] = (0,),
    port: int = 10001,
) -> None:
    """A running engine for ``model_id`` in ``state``, through ``load`` and the marks."""
    await sup.load(Row(model_id, list(gpus)), port=port)
    if state in (ModelState.WARMING, ModelState.READY):
        await sup.mark_warming(model_id)
    if state is ModelState.READY:
        await sup.mark_ready(model_id)


@contextmanager
def unloads(fake: FakeLmw) -> Iterator[list[tuple[str, bool]]]:
    """``(model_id, force)`` of each unload ``lmw`` received inside the block."""
    n = len(fake.requests)
    out: list[tuple[str, bool]] = []
    yield out
    for _, path, body in fake.requests[n:]:
        if path.endswith("/unload"):
            out.append((path.split("/")[1], body["force"]))


async def stop_watchers() -> None:
    """Cancel the exit watchers the supervisors made here left polling."""
    loop = asyncio.get_running_loop()
    tasks = [
        t for sup in _made for t in sup._watchers.values() if not t.done() and t.get_loop() is loop
    ]
    _made.clear()
    for t in tasks:
        t.cancel()
    if tasks:
        await asyncio.wait(tasks)
