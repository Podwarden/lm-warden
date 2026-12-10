"""What the supervisor (``app.runtime.lmw_supervisor.LmwSupervisor``) and its
readers share: the model states, the unload refusal, the engine checks a load
makes before any claim, and the engine health wait (also the stress runner's).
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from enum import Enum
from typing import Any

import httpx

from app.runtime.backends import registry
from app.runtime.backends.vllm.images import resolve_image

UNLOAD_GRACE_SECONDS = 30.0


def _resolve_engine_image(model) -> str | None:
    """Engine image for a model's optional engine axis (#161-min).

    Returns None for legacy models with no engine axis so the driver uses
    its own default (the in-container path is unaffected). An explicit
    ``engine_image`` pin wins; otherwise ``(engine_channel,
    engine_vllm_version)`` resolves to an upstream tag. Read defensively
    via getattr because the DB columns land in P3/#162."""
    engine_image = getattr(model, "engine_image", None)
    if engine_image:
        return engine_image
    channel = getattr(model, "engine_channel", None)
    vllm_version = getattr(model, "engine_vllm_version", None)
    if channel and vllm_version:
        return resolve_image(channel, vllm_version)
    return None


# #99 — Default ceiling on how long ``wait_for_health`` waits for the
# vLLM ``/health`` endpoint to return 200 after a load. Surfaced as a
# module-level constant so callers (settings layer, tests) can reference
# the single source of truth instead of parroting the magic number. The
# production load runner overrides this via ``settings.load_timeout_s``;
# this default applies when callers (e.g. ad-hoc scripts, the
# integration suite) do not pass ``timeout_s`` explicitly.
DEFAULT_HEALTH_TIMEOUT_S: float = 600.0


class ModelState(str, Enum):
    LOADING = "loading"
    WARMING = "warming"
    READY = "ready"
    UNLOADING = "unloading"


class EnginePinUnsupported(Exception):
    """Raised by load() when a model carries an engine image/version pin
    that the active driver cannot honor (e.g. the in-container subprocess
    driver, whose vLLM version is fixed by the warden image). Surfaced to
    the operator instead of silently launching the wrong engine version."""


class UnloadRefused(Exception):
    """Raised when unload() is called on a model whose supervisor state
    is not READY and the caller did not pass ``force=True``.

    The exception message names the current state so the HTTP layer can
    translate to a 409 with a useful body.
    """

    def __init__(self, model_id: str, state: ModelState) -> None:
        self.model_id = model_id
        self.state = state
        super().__init__(
            f"refusing to unload model {model_id!r}: state is {state.name}, "
            f"not READY (pass force=True to override)"
        )


def require_installed_engine(model: Any, driver_name: str = "local") -> None:
    """Raise ``UnknownBackendError`` ("engine module 'x' not installed", "engine modules
    unavailable", or a module version pin that is not installed) when the model's engine is
    not one this install has, and
    ``EngineDriverMismatch`` when ``driver_name`` cannot run its engine module."""
    name = getattr(model, "backend", None)
    missing = registry.missing_engine_reason(name)
    if missing is not None:
        raise registry.UnknownBackendError(missing)
    version = registry.pin_of(model)
    unpinnable = registry.version_refusal(name, version)
    if unpinnable is not None:
        raise registry.UnknownBackendError(unpinnable)
    refusal = registry.load_refusal(name, driver_name, version)
    if refusal is not None:
        raise registry.EngineDriverMismatch(refusal)


async def _http_get(url: str, timeout: float):  # noqa: ASYNC109
    async with httpx.AsyncClient(timeout=timeout) as c:
        return await c.get(url)


async def wait_for_health(
    *,
    port: int,
    host: str = "127.0.0.1",
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    interval_s: float = 2.0,
    alive: Callable[[], bool] | None = None,
    hard_timeout_s: float | None = None,
    on_soft_timeout: Callable[[], Awaitable[None]] | None = None,
    stop: asyncio.Event | None = None,
    path: str = "/health",
) -> bool:
    """Poll the engine's health endpoint until it answers 200, the engine
    dies, time runs out, or ``stop`` is set.

    Without ``alive``/``hard_timeout_s`` this is the original fixed-deadline
    wait: give up at ``timeout_s`` no matter what. Passing both extends the
    deadline to ``hard_timeout_s`` for as long as the engine process is still
    alive (per ``alive()``) -- a slow-but-live load (NVFP4/Blackwell GEMM
    autotuning routinely runs past 600s, see #275) keeps getting polled
    instead of being marked failed while it is about to come up on its own.
    ``alive`` is also checked every tick even before the soft deadline: a
    process that has already exited will never answer /health, so there is
    no reason to keep polling it out to ``timeout_s``.

    ``on_soft_timeout`` fires once, the first tick at or past ``timeout_s``
    while still polling past it (i.e. only relevant when the hard deadline
    extends the wait) -- callers use it to make the extended wait visible
    (e.g. write a progress note) since a caller otherwise sees no signal at
    all until this function finally returns.

    ``stop`` (model-load-progress, 2026-10-18): when set, the loop returns
    ``False`` on its next tick.  The caller sets it after a give-up
    so the health wait returns promptly instead of running out its own
    deadline.  ``False`` from a stop is not a health failure — the caller
    distinguishes the two by checking the verdict before acting on a
    ``False`` return.

    ``path``: the URL path to poll.  Defaults to ``"/health"`` (the vLLM and
    llama.cpp default).  Callers that know the backend's health path
    (``backend.capabilities.health_path``) pass it explicitly so a future
    backend with a different path does not need a code change here.
    """
    deadline = time.monotonic() + timeout_s
    hard_deadline = deadline
    if alive is not None and hard_timeout_s is not None:
        hard_deadline = time.monotonic() + hard_timeout_s
    url = f"http://{host}:{port}{path}"
    soft_timeout_fired = False
    while time.monotonic() < hard_deadline:
        if stop is not None and stop.is_set():
            return False
        if alive is not None and not alive():
            return False
        try:
            r = await _http_get(url, timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        if not soft_timeout_fired and time.monotonic() >= deadline:
            soft_timeout_fired = True
            if on_soft_timeout is not None:
                await on_soft_timeout()
        await asyncio.sleep(interval_s)
    return False
