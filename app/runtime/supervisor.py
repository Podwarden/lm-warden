import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from app.config import Settings
from app.db.database import open_db
from app.runtime.backends import registry
from app.runtime.backends.llamacpp.slot_dir import (
    clear_default_slot_dir,
    set_disk_root,
    usable_disk_root,
)
from app.runtime.backends.paths import resolve_model_paths
from app.runtime.backends.vllm.engines import (
    bundled_engine_bin,
    bundled_pin,
    list_bundled_engines,
)
from app.runtime.backends.vllm.images import resolve_image
from app.runtime.engine import EngineSpec
from app.runtime.engine.local_subprocess import LocalSubprocessDriver
from app.runtime.gpu_ownership import GpuOwnership
from app.runtime.kv_store import (
    DEFAULT_NVME_CAP_GB,
    REATTACH_WINDOW_S,
    KvRevisionUnresolved,
    check_kv_driver,
    kv_enabled,
    kv_launch_kwargs,
    without_kv,
)
from app.runtime.variants import Variant, runtime_facts, variant_of

UNLOAD_GRACE_SECONDS = 30.0


def _driver_engine_host(driver, model_id: str) -> str:
    """Host the control-plane reaches a driver's engine on. Drivers that
    predate the ``engine_host`` protocol method (or third-party stand-ins
    in tests) fall back to loopback — the historical in-container default."""
    fn = getattr(driver, "engine_host", None)
    if fn is None:
        return "127.0.0.1"
    return fn(model_id)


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
    """Raise ``UnknownBackendError`` ("engine module 'x' not installed", or "engine modules
    unavailable") when the model's engine is not one this install has, and
    ``EngineDriverMismatch`` when ``driver_name`` cannot run its engine module."""
    name = getattr(model, "backend", None)
    missing = registry.missing_engine_reason(name)
    if missing is not None:
        raise registry.UnknownBackendError(missing)
    refusal = registry.load_refusal(name, driver_name)
    if refusal is not None:
        raise registry.EngineDriverMismatch(refusal)


class Supervisor:
    def __init__(
        self,
        settings: Settings,
        *,
        driver: Any = None,
        on_wrapper_spawn: Callable[[str, int], None] | None = None,
        admission: Any = None,
        ports: Any = None,
        kv_store: Any = None,
    ) -> None:
        self.settings = settings
        # KvStoreSupervisor (or None): a load with kv_store on waits for its
        # daemon so the engine's connector does not fail open for the whole run.
        self._kv_store = kv_store
        # model_id -> (daemon generation the engine loaded under, why its tier is off).
        # Only for engines whose row has kv_store on; cleared with the other per-engine
        # state. A generation of None, or a reason, means the tier is off until reload.
        self._kv_loads: dict[str, tuple[int | None, str | None]] = {}
        on_restart = getattr(kv_store, "on_restart", None)
        if callable(on_restart):
            on_restart(self._kv_daemon_restarted)
        set_running = getattr(kv_store, "set_running_workers_probe", None)
        if callable(set_running):
            set_running(self._kv_running_workers)
        set_attached = getattr(kv_store, "set_attached_probe", None)
        if callable(set_attached):
            # The daemon stays up while an engine loaded with a working tier still runs.
            set_attached(self._kv_engine_attached)
        # The engine port pool (verified finding #3). Once load() registers an engine, the
        # supervisor owns its port and returns it on every way the engine goes away: unload
        # (including a force-unload mid-spawn) and exit. Callers release only a port that never
        # reached a registered engine (a failed spawn).
        self._port_pool = ports
        # Load admission (Metal design s10): GpuOwnership (one model per
        # discrete GPU) unless the caller injects another collaborator with the
        # same claim/release shape -- UnifiedMemoryAdmission on a Mac, where
        # every row is gpu [0] and the question is bytes, not ownership. Chosen
        # once by the caller; no platform check here.
        self.gpus = admission if admission is not None else GpuOwnership()
        self._driver = driver or LocalSubprocessDriver(
            log_dir=str(Path(settings.data_dir) / "logs")
        )
        # Called with (model_id, wrapper pid) the moment a spawn registers its
        # handle. The watchdog's session ledger subscribes here so a wrapper
        # that dies before the next tick's sample is still attributable
        # (#278 slice 3). A hook rather than an import: the watchdog already
        # reads this supervisor (type-only), and inverting that edge would
        # cycle the runtime package against its own DB layer.
        self._on_wrapper_spawn = on_wrapper_spawn
        # model_id -> EngineHandle (driver-owned live engine reference).
        self._handles: dict[str, object] = {}
        self._ports: dict[str, int] = {}
        # model_id -> host the control-plane reaches the engine on. Driver-
        # owned (loopback for the subprocess driver, the engine container's
        # DNS name for the docker driver). Populated at spawn alongside the
        # port; consumed by the health probe, warmup and the client proxy.
        self._hosts: dict[str, str] = {}
        # Per-model overrides dict (the kwarg passed to ``load``). Tracks
        # the LIVE configuration of each running model so callers can
        # snapshot it before reloading and restore it later. ``None`` means
        # "row defaults" (load was called with overrides=None); a dict means
        # those keys override row defaults.
        # Populated by ``load()``; cleared by ``unload()`` / ``_watch_exit``.
        self._overrides: dict[str, dict | None] = {}
        # model_id -> the VARIANT the running engine was launched as
        # (app/runtime/variants.py). Fixed at spawn, so a later edit of the
        # models row does not re-attribute the engine's traffic until it is
        # restarted. Cleared with the other per-engine state.
        self._variants: dict[str, Variant] = {}
        # model_id -> the id the running engine serves (Backend.engine_model_id
        # with the SAME resolved paths plan() used: MLX's id is the local path,
        # which only the launch knows). Fixed at spawn like the variant, read
        # by the proxy on every request -- a dict lookup, no disk. Cleared with
        # the other per-engine state.
        self._engine_ids: dict[str, str] = {}
        self._watchers: dict[str, asyncio.Task] = {}
        self._state: dict[str, ModelState] = {}
        # model_id -> load-attempt counter, bumped by ``load()`` on each
        # successful spawn and never reset or reused. A load runner
        # (routes_api.start_engine) captures the value ``load()`` returns and
        # re-checks it against ``get_generation()`` before writing a terminal
        # status, so a runner whose load was superseded (force-unloaded while
        # still spawning) can never clobber a NEWER load's row once its own
        # health-wait eventually gives up (#275 root cause).
        self._generation: dict[str, int] = {}
        # model_id -> the load runner task (health wait + warmup) started for
        # its current/last load attempt. unload() cancels this directly so a
        # force-unloaded load's wait_for_health does not keep running against
        # an engine that is already gone, racing a later load for the same
        # model_id (#275 root cause; get_generation() above is the backstop).
        self._load_runners: dict[str, asyncio.Task[None]] = {}
        # model_id -> holder name ("load" | "watchdog"): the per-model claim
        # that serializes an operator /load against the watchdog's restart.
        # Both writers claim BEFORE touching the model; the loser backs off
        # (#278 slice 1). Synchronous — it is held across awaits, so a lock
        # would be wrong here, and single-writer-per-holder by construction.
        self._claims: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def _watch_exit(
        self,
        model_id: str,
        on_exit: Callable[[int], Awaitable[None]] | None,
    ) -> None:
        handle = self._handles.get(model_id)
        if handle is None:
            return
        try:
            rc = await handle.wait()
        except asyncio.CancelledError:
            return  # unload() cancelled us; it'll clean up
        async with self._lock:
            if model_id not in self._handles:
                return  # unload() got there first
            self._handles.pop(model_id, None)
            self._release_port(self._ports.pop(model_id, None))
            self._hosts.pop(model_id, None)
            self._overrides.pop(model_id, None)
            self._variants.pop(model_id, None)
            had_kv = self._kv_loads.pop(model_id, None) is not None
            self._engine_ids.pop(model_id, None)
            self._watchers.pop(model_id, None)
            self._state.pop(model_id, None)
            self.gpus.release(model_id)
        if had_kv:  # before on_exit, which may load the model again
            await self._release_kv_owner(model_id)
        if on_exit is not None:
            await on_exit(rc)

    async def _prepare_kv(
        self, model: Any
    ) -> tuple[Any, dict[str, Any], tuple[int | None, str | None] | None]:
        """The KV steps a load takes before its lock: the driver check, the daemon wait and
        the KV launch kwargs. Returns ``(plan_model, kv_kwargs, kv_load)``."""
        # Before anything else: a docker-driver engine cannot reach the daemon, so a
        # kv_store row is refused rather than launched with a connector that cannot work.
        check_kv_driver(model, getattr(self.settings, "engine_driver", "local"))
        kv_load: tuple[int | None, str | None] | None = None
        if self._kv_store is not None and kv_enabled(model):
            # Before the lock: a slow daemon boot must not stall other loads.
            if await self._kv_store.ensure_running():
                kv_load = (self._kv_store.generation(), None)
            else:
                kv_load = (None, "the KV store daemon was not healthy when the model loaded")
                logging.getLogger(__name__).warning(
                    "kv store daemon is not healthy; model %s loads with its KV tier off "
                    "until it is reloaded",
                    model.id,
                )
        # The KV plan kwargs, with the revision resolved to the commit the engine loads.
        # Off the loop (it reads the HF cache). A revision with no known commit runs this
        # load with the tier off, never keyed by a branch name that can move.
        plan_model = model
        kv_kwargs: dict[str, Any] = {}
        if kv_enabled(model):
            try:
                kv_kwargs = await asyncio.to_thread(kv_launch_kwargs, self.settings, model)
            except KvRevisionUnresolved as exc:
                plan_model = without_kv(model)
                kv_load = (None, f"the KV tier is off for this load: {exc}")
                logging.getLogger(__name__).warning(
                    "kv store: model %s loads with its KV tier off until it is reloaded: %s",
                    model.id,
                    exc,
                )
        return plan_model, kv_kwargs, kv_load

    def _check_pins(self, model: Any) -> str | None:
        """Resolve the engine-image pin and refuse the pins this driver or image cannot
        honour. Returns the engine image (reused for ``EngineSpec``)."""
        # Resolve the engine-image pin once (reused for EngineSpec below)
        # and refuse it up front — BEFORE claiming any GPU — when the
        # active driver cannot swap the engine image. Otherwise the pin is
        # silently discarded and the warden-baked vLLM launches instead
        # (the #177 bug). Unknown/test stand-in drivers default to capable.
        engine_image = _resolve_engine_image(model)
        if engine_image and not getattr(self._driver, "supports_engine_image", True):
            raise EnginePinUnsupported(
                f"engine version pin ({engine_image}) cannot be honored: "
                "this deployment runs the in-container subprocess engine, "
                "whose vLLM version is fixed by the warden image. Clear the "
                "engine pin on this model, or run LM Warden with "
                "VW_ENGINE_DRIVER=docker to select engine versions."
            )
        # A bare engine_vllm_version names a bundled install. A pin naming
        # an install this image does not carry is refused BEFORE any GPU is
        # claimed, the same way the image pin above is: a load that is going
        # to fail must not hold a card.
        pin = bundled_pin(model)
        if pin and bundled_engine_bin(pin) is None:
            raise EnginePinUnsupported(
                f"bundled vLLM engine '{pin}' is not in this image "
                f"(present: {', '.join(list_bundled_engines()) or 'none'})"
            )
        return engine_image

    async def _build_launch(
        self,
        model: Any,
        plan_model: Any,
        *,
        port: int,
        overrides: dict[str, Any] | None,
        kv_kwargs: dict[str, Any],
        engine_image: str | None,
    ) -> tuple[EngineSpec, Variant, str]:
        """Everything a load decides before the spawn: the backend plan, the launch
        preparation, the ``EngineSpec``, the variant and the engine's model id."""
        hf_token_path = Path(self.settings.hf_token_path)

        def _read_hf_token() -> str:
            return hf_token_path.read_text().strip() if hf_token_path.exists() else ""

        hf_token = await asyncio.to_thread(_read_hf_token)
        # D6 — models.backend is nullable and NULL decodes to "vllm";
        # registry.get owns that default. An unknown name raises
        # UnknownBackendError here, INSIDE the try that releases the
        # GPU claim below, so a row asking for a backend this build
        # does not have fails before anything is spawned rather than
        # silently launching vLLM under the operator's chosen name.
        backend_name = getattr(model, "backend", None)
        backend = registry.get(backend_name)
        # #211 / #210 — the DRIVER decides how wide the engine binds
        # its (unauthenticated) OpenAI server and whether the shm
        # mitigation applies; the BACKEND decides what the flag and the
        # env are called. getattr so stand-in settings in tests still
        # resolve to the safe local/loopback default.
        driver_name = getattr(self.settings, "engine_driver", "local")
        # Resolve the row's pinned files ONCE, here, so Backend.plan()
        # stays pure and so a missing file is reported as itself rather
        # than as a subprocess that exits rc=1 forty seconds later. This
        # runs inside the try/except that releases the GPU claim, so a
        # mistyped filename cannot leave a card reserved.
        #
        # ONLY for a backend that actually needs a path. vLLM takes a
        # repo id and does its own lookup, so resolving on its behalf is
        # a cache scan of a directory it never opens -- and Path.is_dir()
        # propagates EACCES, so an unreadable hf_cache_dir would fail a
        # vLLM load that has no business reading that directory at all.
        # Gated on the CAPABILITY, never on the backend's name: a name
        # check here is per-backend branching in the control plane, which
        # is the O(n*m) multiplication decision D1 exists to remove.
        resolved = None
        if backend.capabilities.needs_local_model_path:
            resolved = await asyncio.to_thread(
                resolve_model_paths,
                model,
                hf_cache_dir=self.settings.hf_cache_dir,
            )
        if backend.capabilities.needs_local_model_path:
            await self._refresh_slot_disk_root()
        # Off the loop: a module's plan asks lmw over HTTP, and this runs under the lock.
        plan = await asyncio.to_thread(
            functools.partial(
                backend.plan,
                plan_model,
                port=port,
                bind_host=backend.bind_host(driver_name),
                overrides=overrides,
                resolved=resolved,
                hf_token=hf_token,
                hf_cache_dir=str(self.settings.hf_cache_dir),
                engine_driver=driver_name,
                image=engine_image,
                load_max_s=self.settings.load_max_s,
                **kv_kwargs,
            )
        )
        # Backend-specific work that must only happen when the engine really starts
        # (never for the argv preview): llama.cpp's slot-state directory.
        prep = getattr(backend, "prepare_launch", None)
        if callable(prep):
            await asyncio.to_thread(prep, plan_model, plan)
        spec = EngineSpec(
            model_id=model.id,
            model_arg=model.hf_repo,
            argv=plan.argv,
            env=plan.env,
            port=plan.port,
            image=plan.image,
            gpu_indices=plan.gpu_indices,
            backend=backend.capabilities.name,
        )
        # The variant this launch IS (app/runtime/variants.py): the row
        # and overrides plus what the plan resolved -- the image the
        # driver will actually run (the pin, else the driver's default)
        # or the in-container engine's baked version, and the commit
        # the revision points at. Before the spawn, so nothing after
        # it can fail.
        default_image = getattr(self._driver, "default_image", None)
        image_used = plan.image or (default_image if isinstance(default_image, str) else None)
        facts = await asyncio.to_thread(
            runtime_facts,
            backend=backend.capabilities.name,
            image=image_used,
            hf_cache_dir=getattr(self.settings, "hf_cache_dir", None),
            hf_repo=getattr(model, "hf_repo", None),
            revision=getattr(model, "hf_revision", None),
        )
        variant = variant_of(model, overrides, facts)
        # Before the spawn, inside the try that releases the GPU claim:
        # a backend that cannot name its id fails the load, not every
        # later request.
        engine_id = backend.engine_model_id(model, resolved)
        return spec, variant, engine_id

    async def load(
        self,
        model,
        *,
        port: int,
        on_exit: Callable[[int], Awaitable[None]] | None = None,
        overrides: dict | None = None,
    ) -> None:
        plan_model, kv_kwargs, kv_load = await self._prepare_kv(model)
        async with self._lock:
            if model.id in self._handles:
                raise RuntimeError(f"model {model.id} already running")
            # Before any GPU is claimed: an engine this install does not have (a module
            # that was uninstalled), or one this driver cannot run, refuses the load.
            require_installed_engine(model, getattr(self.settings, "engine_driver", "local"))
            engine_image = self._check_pins(model)
            # Pass the served name so a refusal can say which model is in the
            # way; the id alone is meaningless to whoever reads last_error.
            self.gpus.claim(
                model.id,
                model.gpu_indices,
                label=getattr(model, "served_model_name", None),
                model=model,
                overrides=overrides,
            )
            try:
                spec, variant, engine_id = await self._build_launch(
                    model,
                    plan_model,
                    port=port,
                    overrides=overrides,
                    kv_kwargs=kv_kwargs,
                    engine_image=engine_image,
                )
                handle = await self._driver.spawn(spec)

                self._handles[model.id] = handle
                # Spawn-time record of the wrapper pid (#278 slice 3): the
                # ledger's tick-based sample misses a wrapper that dies and is
                # replaced within one interval, and this is the only moment its
                # pid is certain to be the one the driver just started.
                if self._on_wrapper_spawn is not None and handle.pid is not None:
                    self._on_wrapper_spawn(model.id, handle.pid)
                self._ports[model.id] = port
                self._hosts[model.id] = _driver_engine_host(self._driver, model.id)
                self._overrides[model.id] = overrides
                self._variants[model.id] = variant
                if kv_load is not None:
                    self._kv_loads[model.id] = kv_load
                self._engine_ids[model.id] = engine_id
                self._state[model.id] = ModelState.LOADING
                self._watchers[model.id] = asyncio.create_task(self._watch_exit(model.id, on_exit))
                self._generation[model.id] = self._generation.get(model.id, 0) + 1
            except Exception:
                self.gpus.release(model.id)
                raise

    def kv_tier(self, model_id: str) -> dict[str, Any] | None:
        """The KV tier of a running engine whose row has kv_store on, else None.

        ``state`` is ``on``; ``unavailable`` (the daemon does not answer right now);
        ``reattaching`` (the daemon restarted after the model loaded: the engine skips the
        tier meanwhile and attaches to the new daemon by itself, which the api sees when
        the engine registers with it again, and then it is ``on``); or ``off_until_reload``
        (the engine's connector is off until the model is reloaded: the daemon was not up
        when it loaded, or the engine did not register with a restarted daemon within
        ``REATTACH_WINDOW_S``, an older build or a failed reattach). ``reason`` says why
        for every state but ``on``.
        """
        rec = self._kv_loads.get(model_id)
        if rec is None or self._kv_store is None:
            return None
        gen, reason = rec
        current = self._kv_store.generation()
        if reason is None and gen != current:
            if self._kv_reattached(model_id):
                self._kv_loads[model_id] = (current, None)  # it registered with the new daemon
                gen = current
            else:
                since = getattr(self._kv_store, "healthy_since", None)
                waited = time.monotonic() - since() if callable(since) else REATTACH_WINDOW_S
                if self._kv_store.healthy() and waited < REATTACH_WINDOW_S:
                    return {
                        "state": "reattaching",
                        "reason": self._kv_reattach_reason(),
                        "generation": gen,
                    }
                reason = (
                    "the KV store daemon restarted and the engine did not reattach to it "
                    "(an older build, or the reattach failed)"
                )
        if reason is not None:
            return {"state": "off_until_reload", "reason": reason, "generation": gen}
        if not self._kv_store.healthy():
            return {
                "state": "unavailable",
                "reason": "the KV store daemon does not answer",
                "generation": gen,
            }
        return {"state": "on", "reason": None, "generation": gen}

    def _kv_running_workers(self) -> int:
        """Engine workers of running engines that use the KV store: the GPUs they hold. The
        daemon's pool sizing reserves memory only for workers that have not started."""
        claims = getattr(self.gpus, "all_claims", None)
        if not callable(claims):
            return 0
        try:
            return sum(1 for owner in claims().values() if owner in self._kv_loads)
        except Exception:  # noqa: BLE001
            return 0

    def _kv_reattach_reason(self) -> str:
        """Why an engine is not back yet: the daemon has no RAM pool (and why), or the engine
        has not registered with it."""
        pool = getattr(self._kv_store, "daemon_pool", None)
        got = pool() if callable(pool) else None
        if got is not None and not got[0]:
            return (
                "the KV store daemon restarted and has no RAM pool yet"
                + (f" ({got[1]})" if got[1] else "")
                + "; the engine attaches once it has one"
            )
        return "the KV store daemon restarted; the engine is attaching to the new one"

    def _kv_reattached(self, model_id: str) -> bool:
        """Has the engine of ``model_id`` registered with the current daemon again?"""
        owners = getattr(self._kv_store, "owners", None)
        got = owners() if callable(owners) else None
        return got is not None and model_id in got

    def _kv_engine_attached(self) -> bool:
        """A running engine loaded against a healthy daemon (its connector may still use it)."""
        return any(gen is not None and reason is None for gen, reason in self._kv_loads.values())

    def kv_tiers(self) -> dict[str, dict[str, Any]]:
        """``kv_tier`` for every running engine whose row has kv_store on."""
        out = {}
        for model_id in sorted(self._kv_loads):
            tier = self.kv_tier(model_id)
            if tier is not None:
                out[model_id] = tier
        return out

    def _kv_daemon_restarted(self, generation: int) -> None:
        """A new daemon is up: every engine loaded under an older one is attaching to it."""
        for model_id, (gen, reason) in sorted(self._kv_loads.items()):
            if reason is None and gen != generation:
                logging.getLogger(__name__).warning(
                    "kv store: model %s loaded under daemon generation %s; its KV tier is "
                    "off until the engine reattaches (the daemon is now at generation %d); "
                    "reload the model if it does not",
                    model_id,
                    gen,
                    generation,
                )

    def _release_port(self, port: int | None) -> None:
        if port is not None and self._port_pool is not None:
            self._port_pool.release(port)

    def get_port(self, model_id: str) -> int | None:
        return self._ports.get(model_id)

    def get_host(self, model_id: str) -> str | None:
        """Host the control-plane reaches this model's engine on, or
        ``None`` if no engine is registered. Loopback for the in-container
        subprocess driver; the engine container's DNS name for the docker
        driver. Consumed by the health probe, warmup and the client proxy."""
        return self._hosts.get(model_id)

    def get_pid(self, model_id: str) -> int | None:
        """Live PID of the running vLLM subprocess, or ``None`` if no
        process is registered (e.g. unload happened between caller's
        health-ok check and this read).

        Callers should treat ``None`` as "process crashed mid-operation"
        and classify accordingly. Public replacement for the previous
        ``sup._processes[model_id].pid`` private-state read.
        """
        h = self._handles.get(model_id)
        return h.pid if h is not None else None

    def get_handle(self, model_id: str) -> object | None:
        """The driver-owned live engine reference for ``model_id``, or
        ``None`` if no engine is registered.

        Public accessor so the load-progress vitals sampler can reach the
        driver's ``stats(handle)`` for the docker driver without breaking
        the encapsulation of ``_handles``.  Returns the same object
        :meth:`load` stored; callers MUST NOT mutate it.
        """
        return self._handles.get(model_id)

    @property
    def driver(self) -> Any:
        """The engine driver (local-subprocess or docker-socket).  Public
        read so the load-progress vitals sampler can call
        ``driver.stats(handle)`` on the docker driver without breaking the
        encapsulation of ``_driver``.  Callers MUST NOT mutate the driver
        or call ``spawn`` / ``terminate`` through it.
        """
        return self._driver

    def get_state(self, model_id: str) -> ModelState | None:
        """Current supervisor lifecycle state for ``model_id``.

        ``None`` if no process is registered. Public read for callers
        that need to display lifecycle (e.g. the UI status badge).
        """
        return self._state.get(model_id)

    def get_generation(self, model_id: str) -> int:
        """Load-attempt counter for ``model_id`` (0 if never loaded).

        A load runner reads this once, right after ``load()`` returns, and
        compares it again before writing a terminal ('failed'/'loaded')
        status; a mismatch means a newer load has since started for this
        model_id and the write must be dropped (#275 root cause).
        """
        return self._generation.get(model_id, 0)

    def register_load_runner(self, model_id: str, task: asyncio.Task[None]) -> None:
        """Track the health-wait/warmup task for model_id's current load, so
        unload() can cancel it directly instead of leaving it to run to its
        own timeout against an engine unload() already tore down (#275)."""
        self._load_runners[model_id] = task

    def claim(self, model_id: str, holder: str) -> str | None:
        """Take model_id's per-model claim for ``holder`` (#278 slice 1).

        Returns ``None`` when the claim was granted (free, or already held by
        ``holder`` — re-claiming is idempotent so a restart may re-enter),
        or the name of the holder that has it. The caller that loses must
        back off instead of touching the model."""
        current = self._claims.get(model_id)
        if current is None or current == holder:
            self._claims[model_id] = holder
            return None
        return current

    def release_claim(self, model_id: str, holder: str) -> None:
        """Release model_id's claim, but only when ``holder`` still holds it,
        so a slow loser can never free a claim a faster winner took."""
        if self._claims.get(model_id) == holder:
            del self._claims[model_id]

    async def mark_warming(self, model_id: str) -> None:
        """Transition ``model_id`` from LOADING to WARMING.

        Called by the load runner after ``wait_for_health`` succeeds and
        before the warmup verification probe runs.
        """
        async with self._lock:
            cur = self._state.get(model_id)
            if cur is not ModelState.LOADING:
                raise RuntimeError(f"cannot mark warming from state {cur}: expected LOADING")
            self._state[model_id] = ModelState.WARMING

    async def mark_ready(self, model_id: str) -> None:
        """Transition ``model_id`` from WARMING to READY.

        Called by the load runner after the warmup probe succeeds.
        After this transition, ``unload()`` is permitted without force.
        """
        async with self._lock:
            cur = self._state.get(model_id)
            if cur is not ModelState.WARMING:
                raise RuntimeError(f"cannot mark ready from state {cur}: expected WARMING")
            self._state[model_id] = ModelState.READY

    def get_overrides(self, model_id: str) -> dict | None:
        """Snapshot of the overrides dict in effect for ``model_id``.

        Returns the same shape the caller passed to :meth:`load`:
        ``None`` if the model was loaded with row defaults, a dict
        otherwise. Returns ``None`` if no model is registered — callers
        in that state should treat the absence as "nothing to restore".
        """
        return self._overrides.get(model_id)

    def get_variant(self, model_id: str) -> Variant | None:
        """The variant ``model_id``'s engine was launched as, or None when it
        was not launched by this supervisor (or is not running)."""
        return self._variants.get(model_id)

    def get_engine_model_id(self, model_id: str) -> str | None:
        """The id ``model_id``'s engine serves (fixed at launch), or None when
        it was not launched by this supervisor (or is not running)."""
        return self._engine_ids.get(model_id)

    def is_running(self, model_id: str) -> bool:
        h = self._handles.get(model_id)
        return h is not None and h.returncode is None

    def parent_pid_to_model(self) -> dict[int, str]:
        """Snapshot of {parent_pid: model_id} for live PID→model attribution.

        Only includes engines still running (``returncode is None``). Used by
        the live GPU probe to label nvidia-smi compute holders.
        """
        out: dict[int, str] = {}
        for model_id, h in self._handles.items():
            if h.returncode is None and h.pid is not None:
                out[h.pid] = model_id
        return out

    def live_engine_ids(self) -> set[str]:
        """The model ids whose engine handle is still running.

        Call this on the event-loop thread: ``_handles`` is owned by the
        loop (load and unload mutate it), so reading it from a worker
        thread races them — a concurrent mutation raises 'dictionary
        changed size during iteration'. The watchdog builds the set here
        and sends only the returned set to the worker thread.
        """
        return {mid for mid, h in self._handles.items() if getattr(h, "returncode", None) is None}

    def sweep_engine_logs(self, live: set[str]) -> int:
        """Rotate in-run engine logs that have grown past the cap (#216).

        The in-container subprocess driver is the only one that implements
        the sweep: its spawn-time rename cannot touch a log whose engine
        still holds the fd, so it copy-truncates instead. Drivers without
        the capability (the docker driver mirrors the log itself) are left
        alone. Only models in ``live`` are passed through — a stopped
        model's log must not be rotated. This method does file work only
        and is safe on a worker thread; the caller builds ``live`` on the
        event loop via :meth:`live_engine_ids`.
        """
        sweep: Callable[[set[str]], int] | None = getattr(self._driver, "sweep_engine_logs", None)
        if sweep is None:
            return 0
        return sweep(live)

    async def ensure_unloadable(self, model_id: str, *, force: bool = False) -> None:
        """Fast pre-flight check: raise :class:`UnloadRefused` if the model is
        in a transient state (LOADING/WARMING/…) and ``force`` is not set.

        #166 — split out from :meth:`unload` so the route can surface the
        refusal **synchronously** (HTTP 409) while running the slow engine
        teardown in a background task. Does no teardown and holds the lock only
        briefly. :meth:`unload` re-checks under the same lock, so this is an
        advisory pre-flight, not a substitute for the in-``unload`` guard.
        """
        async with self._lock:
            cur = self._state.get(model_id)
            if cur is not None and cur is not ModelState.READY and not force:
                raise UnloadRefused(model_id, cur)

    async def _refresh_slot_disk_root(self) -> None:
        """Where session states go for this load: under the KV disk folder when one is set.

        The folder and its cap are runtime settings; a read failure means the HF cache
        fallback. The cap is the one the block tier uses (``kv_store_nvme_cap_gb``).
        """
        root = None
        cap = None
        try:
            from app.db.repos.settings import SettingsRepo

            async with open_db(self.settings.db_path) as db:
                kv = await SettingsRepo(db).get_many(
                    ["kv_store_nvme_dir", "kv_store_nvme_cap_gb", "kv_store_nvme_marker"]
                )
            marker = str(kv.get("kv_store_nvme_marker") or "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            root = usable_disk_root(str(kv.get("kv_store_nvme_dir") or "").strip(), marker)
            if root is not None:
                try:
                    cap = int(float(kv.get("kv_store_nvme_cap_gb") or DEFAULT_NVME_CAP_GB) * 1e9)
                except (TypeError, ValueError):
                    cap = int(DEFAULT_NVME_CAP_GB * 1e9)
        except Exception:  # noqa: BLE001 -- the tier never fails a load
            logging.getLogger(__name__).debug(
                "slot tier: could not read the KV disk settings", exc_info=True
            )
        set_disk_root(root, cap)

    async def unload(self, model_id: str, *, force: bool = False) -> None:
        had_kv: list[bool] = []
        try:
            await self._unload(model_id, force=force, had_kv=had_kv)
        finally:
            # Saved slot states are only valid for the engine run that wrote them.
            await asyncio.to_thread(clear_default_slot_dir, model_id)
            if had_kv and had_kv[0]:
                await self._release_kv_owner(model_id)

    async def _release_kv_owner(self, model_id: str) -> None:
        """The engine of a ``kv_store`` row went away: drop its owner from the daemon's
        namespaces (I3), so a ``ram`` row no longer keeps NVMe off. Best effort."""
        # Late: app.kv imports the DB repos, which import this package.
        from app.kv.policy_sync import release_owner

        await release_owner(self._kv_store, model_id)

    async def _unload(self, model_id: str, *, force: bool, had_kv: list[bool]) -> None:
        async with self._lock:
            cur = self._state.get(model_id)
            if cur is not None and cur is not ModelState.READY and not force:
                raise UnloadRefused(model_id, cur)
            # Past the refusal gate the model is being torn down for good. The
            # GPU ownership + lifecycle bookkeeping MUST be released even if
            # ``terminate()`` raises or the await is cancelled (client/proxy
            # disconnect): the old code released GPUs only as its trailing
            # statement, so a teardown exception stranded the claim and left
            # the GPUs permanently "already claimed" by a model that is gone —
            # unrecoverable without a control-plane restart (#166-adjacent
            # leak, observed in production). Release in ``finally`` to close that gap.
            try:
                watcher = self._watchers.pop(model_id, None)
                if watcher is not None and not watcher.done():
                    watcher.cancel()
                # #275 root cause — a force-unload of a model stuck in
                # LOADING kills the engine here, but the load runner
                # (routes_api.start_engine) is separately awaiting
                # wait_for_health with its OWN timeout (up to
                # VW_LOAD_TIMEOUT_S) and knows nothing of this unload. Left
                # running, it eventually times out and writes 'failed' onto
                # whatever row now owns model_id — possibly a newer load that
                # has since superseded this one, while the just-terminated
                # engine's replacement keeps running unaffected. Cancel it
                # here so it never reaches that write; get_generation() is
                # the backstop for the window before this cancellation lands.
                runner = self._load_runners.pop(model_id, None)
                if runner is not None and not runner.done():
                    runner.cancel()
                handle = self._handles.get(model_id)
                if handle is None:
                    return
                self._state[model_id] = ModelState.UNLOADING
                if handle.returncode is None:
                    await self._driver.terminate(handle, grace_s=UNLOAD_GRACE_SECONDS)
            finally:
                self._handles.pop(model_id, None)
                self._release_port(self._ports.pop(model_id, None))
                self._hosts.pop(model_id, None)
                self._overrides.pop(model_id, None)
                self._variants.pop(model_id, None)
                had_kv.append(self._kv_loads.pop(model_id, None) is not None)
                self._engine_ids.pop(model_id, None)
                self._state.pop(model_id, None)
                self.gpus.release(model_id)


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
    ``False`` on its next tick.  The stall watcher sets it after a give-up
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
