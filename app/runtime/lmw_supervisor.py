"""The supervisor behind ``lmw``: the model table, the port pool and the GPU
admission live in ``lmw`` (lmw/src/engine/supervisor/), and this module is
their client.

``LmwSupervisor`` keeps the whole public surface of ``Supervisor`` (it is a
subclass), so no caller changes. Python still decides *what* to launch: the KV
checks, the pins, the backend plan, the ``EngineSpec``, the variant, the
engine's model id, and on Apple the admission sizes, all with ``Supervisor``'s
own code. ``lmw`` owns the rest: ``POST models/<id>/load`` takes the GPU claim
and spawns under one lock, the state moves in ``lmw``, ``lmw`` releases the
port and the GPUs when the engine exits or is unloaded, and ``lmw`` keeps the
generations and the per-model claims.

The getters the proxy calls on every request (``get_port``, ``get_host``,
``get_variant``, ``get_overrides``, ``get_engine_model_id``,
``get_generation``, ``is_running``, ``get_state``, ``get_pid``) read a local
mirror and never call ``lmw``. The mirror has one writer, this object: the
answers to its own load, mark and unload calls, and the exit long-poll
(``GET models/<id>/exit?generation=``), which plays ``_watch_exit``'s part.

A load given ``runner`` (``meta.runner``, MR4b-2) is run by lmw after the
spawn: the health wait, the log watcher, the stall policy and the give-up
decision. ``wait_load_outcome`` long-polls what it decided, ``mark_ready_times``
returns the load's timings with the ``ready`` mark, and ``end_load`` stops it.
``start_engine`` (app/models/routes_api.py) drives these and makes every
database write itself.

``LmwPortAllocator`` is ``PortAllocator`` over ``POST ports/allocate`` and
``ports/release``. ``configure_admission`` tells ``lmw`` at startup whether it
admits by GPU ownership or, on the Apple profile, by the unified-memory budget
Python computes today.

Selected by ``app.main`` behind ``lmw`` unless ``VW_ENGINE_SPAWN=python``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard
from urllib.parse import quote

from app.config import Settings
from app.runtime.engine.lmw_driver import SPAWN_TIMEOUT_S, LmwHandle, spawn_result
from app.runtime.gpu_ownership import GpuConflict, conflict_message
from app.runtime.port_alloc import PortExhausted
from app.runtime.supervisor import (
    UNLOAD_GRACE_SECONDS,
    ModelState,
    Supervisor,
    UnloadRefused,
    require_installed_engine,
    wait_for_health,
)
from app.runtime.unified_admission import (
    KV_FALLBACK_DIVISOR,
    KvReserve,
    budget_unknown_message,
    over_budget_message,
    size_unknown_message,
)
from app.system import lmw_internal

__all__ = [
    "LmwAdmission",
    "LoadOutcome",
    "ReadyTimes",
    "behind_lmw",
    "LmwPortAllocator",
    "LmwSupervisor",
    "configure_admission",
    "wait_for_health",
]

logger = logging.getLogger(__name__)

AdmissionKind = Literal["gpus", "unified"]

# How long one exit long poll asks lmw to hold the request, and the slack on
# the client's timeout above it.
EXIT_POLL_S = 30.0
EXIT_SLACK_S = 10.0
# Seconds between exit polls after a transport error or a 5xx.
RETRY_S = 1.0
# The unload call: lmw terminates with a 30 s grace; a docker run's stop, code
# and remove are bounded by lmw at 60 s each (lmw_driver._docker_terminate_timeout).
UNLOAD_TIMEOUT_S = UNLOAD_GRACE_SECONDS + (UNLOAD_GRACE_SECONDS + 60.0) + 10.0 + 60.0 + 30.0
# A local load: lmw's fork, after any unload lmw is finishing under its load
# lock (the unload's grace), with the MR2 spawn's own bound and slack. A docker
# load has no read timeout: it may pull the image first.
LOCAL_LOAD_TIMEOUT_S = SPAWN_TIMEOUT_S + UNLOAD_GRACE_SECONDS + 30.0
# Claims, marks, ports: lmw answers these from memory.
SHORT_TIMEOUT_S = 10.0
# How long one load-outcome long poll asks lmw to hold the request, and the
# least time between two polls (an early "not done" cannot make the loop spin).
OUTCOME_POLL_S = 30.0
OUTCOME_MIN_INTERVAL_S = 0.5
# Ending a load's runner (start_engine's ``finally``): lmw answers from memory.
END_LOAD_TIMEOUT_S = 2.0
#: How long ``engine_still_running`` lets lmw wait for the run's exit. lmw's runner can
#: record ``stopped`` (it saw the run dead) a moment before the exit is recorded; with no
#: wait, that gap answers ``exited: false`` and the exit text (#282) would be lost. An exit
#: answers at once, so this only delays the genuine "lmw stopped watching" path.
ENGINE_EXIT_WAIT_S = 2.0
OUTCOME_KINDS = ("healthy", "health_timeout", "gave_up", "stopped")

_DEFAULT: Any = object()


def _is_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _detail(body: Any) -> str | None:
    if isinstance(body, dict) and isinstance(body.get("detail"), str):
        return str(body["detail"])
    return None


def _kind(answer: lmw_internal.RawAnswer) -> str | None:
    body = answer.body
    if answer.status == 409 and isinstance(body, dict) and isinstance(body.get("kind"), str):
        return str(body["kind"])
    return None


def _reason(answer: lmw_internal.RawAnswer) -> str:
    if answer.status == 200:
        return "bad response"
    detail = _detail(answer.body)
    return f"HTTP {answer.status}: {detail}" if detail else f"HTTP {answer.status}"


def _path(model_id: str, verb: str) -> str:
    return f"models/{quote(model_id, safe='')}/{verb}"


def _json_safe(value: Any) -> Any:
    """``value`` as plain JSON (a dataclass or another object becomes its ``str``)."""
    return json.loads(json.dumps(value, default=_jsonable))


def _jsonable(value: Any) -> Any:
    fields = getattr(value, "__dataclass_fields__", None)
    if fields is not None:
        return {name: getattr(value, name) for name in fields}
    return str(value)


def behind_lmw(sup: Any) -> TypeGuard[LmwSupervisor]:
    """Whether ``sup`` is the supervisor behind ``lmw``: lmw runs its loads
    after the spawn and keeps their progress (``VW_ENGINE_SPAWN=python`` or no
    ``lmw``: the Python ``Supervisor``, and everything stays in Python)."""
    return isinstance(sup, LmwSupervisor)


@dataclass(frozen=True)
class LoadOutcome:
    """What lmw's load runner decided (``GET models/<id>/load-outcome``):
    ``healthy`` (the health endpoint answered 200), ``health_timeout`` (the hard
    deadline passed while the engine still runs), ``gave_up`` (the stall policy
    or the engine's own fatal load line; ``reason`` and ``fatal`` are the
    verdict's) or ``stopped`` (the engine exited or was unloaded, or a newer
    load took the model). ``elapsed_s`` from the runner's start."""

    kind: str
    reason: str | None
    fatal: bool
    elapsed_s: float


@dataclass(frozen=True)
class ReadyTimes:
    """The ``ready`` mark's answer for a load with a runner: the seconds from
    the load's start to ready, and each step's duration (``Step`` values)."""

    total_s: float
    step_durations: dict[str, float]


def _outcome(body: Any) -> LoadOutcome | None:
    """The outcome in a ``load-outcome`` answer; ``None`` when it is not one."""
    if not isinstance(body, dict) or body.get("done") is not True:
        return None
    kind, reason, elapsed = body.get("kind"), body.get("reason"), body.get("elapsed_s")
    if kind not in OUTCOME_KINDS or not (reason is None or isinstance(reason, str)):
        return None
    if not isinstance(elapsed, int | float) or isinstance(elapsed, bool):
        return None
    return LoadOutcome(
        kind=str(kind), reason=reason, fatal=body.get("fatal") is True, elapsed_s=float(elapsed)
    )


def _ready_times(body: Any) -> ReadyTimes | None:
    if not isinstance(body, dict):
        return None
    total, steps = body.get("total_s"), body.get("step_durations")
    if not isinstance(total, int | float) or isinstance(total, bool) or not isinstance(steps, dict):
        return None
    out: dict[str, float] = {}
    for key, value in steps.items():
        if isinstance(value, int | float) and not isinstance(value, bool):
            out[str(key)] = float(value)
    return ReadyTimes(total_s=float(total), step_durations=out)


class LmwPortAllocator:
    """``PortAllocator`` with the pool in ``lmw`` (10000-10999, lowest first, a
    released port first in line again). Synchronous, as its callers use it.

    It counts the outstanding holders of each port it handed out: ``allocate``
    adds one, ``release`` and ``forget`` take one, never below zero, and only
    the ``release`` that brings a port to zero gives it back to ``lmw``. So a
    release of a port that is not out (released already, or returned by ``lmw``
    with its model) is a no-op, as ``PortAllocator.release`` of a port not in
    use is; and a late ``forget`` of an exited model's port cannot take the
    port away from the load ``lmw`` handed it to next."""

    def __init__(self) -> None:
        self._out: dict[int, int] = {}
        self._lock = threading.Lock()

    def allocate(self) -> int:
        answer = lmw_internal.post_blocking("ports/allocate", {}, timeout=SHORT_TIMEOUT_S)
        body = answer.body
        if answer.status == 200 and isinstance(body, dict) and _is_int(body.get("port")):
            port = int(body["port"])
            with self._lock:
                self._out[port] = self._out.get(port, 0) + 1
            return port
        if _kind(answer) == "port_exhausted":
            raise PortExhausted(_detail(answer.body) or "no free ports in subprocess range")
        raise lmw_internal.note_failure(f"lmw could not allocate a port: {_reason(answer)}")

    def _take(self, port: int) -> bool:
        """One holder fewer; whether that was the last one. Caller holds the lock."""
        n = self._out.get(port, 0)
        if n <= 0:
            return False
        if n == 1:
            del self._out[port]
            return True
        self._out[port] = n - 1
        return False

    def release(self, port: int) -> None:
        with self._lock:
            if not self._take(port):
                return
        try:
            answer = lmw_internal.post_blocking(
                "ports/release", {"port": port}, timeout=SHORT_TIMEOUT_S
            )
        except lmw_internal.Unavailable:
            return  # logged by the client
        if answer.status != 200:
            lmw_internal.note_failure(f"lmw could not release port {port}: {_reason(answer)}")

    def forget(self, port: int) -> None:
        """``lmw`` returned ``port`` to its pool itself (the model's engine exited
        or was unloaded): one holder fewer, with no call to ``lmw``."""
        with self._lock:
            self._take(port)


@dataclass(frozen=True)
class LmwAdmission:
    """How ``lmw`` admits loads: ``kind``, the ``POST admission`` ``body``, and
    whether ``lmw`` has taken it yet."""

    kind: AdmissionKind
    body: dict[str, Any]
    configured: bool


async def _post_admission(body: dict[str, Any]) -> str | None:
    """``POST admission``; ``None`` when lmw took it, else why not."""
    try:
        answer = await lmw_internal.post("admission", body, timeout=SHORT_TIMEOUT_S)
    except lmw_internal.Unavailable as e:
        return e.reason
    if answer.status != 200:
        return _reason(answer)
    return None


async def configure_admission(profile: str) -> LmwAdmission:
    """Tell ``lmw`` how to admit loads: ``{"kind": "gpus"}`` (one model per GPU),
    or on the Apple profile ``{"kind": "unified", "budget_bytes": n}`` with the
    budget ``admission_for_profile`` computes.

    Never raises: the app starts even while the internal API is down (as the
    GPU readers degrade). When ``lmw`` does not take it now, the answer says so
    (``configured=False``), and ``LmwSupervisor`` sends it again before its
    next load, which fails with the reason while ``lmw`` still refuses: no load
    runs on the wrong ledger."""
    if profile == "apple":
        from app.runtime.unified_admission import unified_budget

        kind: AdmissionKind = "unified"
        body: dict[str, Any] = {"kind": "unified", "budget_bytes": int(await unified_budget())}
    else:
        kind = "gpus"
        body = {"kind": "gpus"}
    why = await _post_admission(body)
    if why is not None:
        logger.warning(
            "lmw could not set the load admission (%s); retrying before the next load", why
        )
    return LmwAdmission(kind=kind, body=body, configured=why is None)


class _LmwGpus:
    """``Supervisor.gpus`` behind ``lmw``: who owns which GPU, read from the
    mirror (filled from load answers, emptied on exit and unload). ``lmw`` takes
    and releases the claims itself, inside the load and on exit or unload, so
    ``claim`` and ``release`` are not for callers and raise."""

    def __init__(self) -> None:
        self._owner: dict[int, str] = {}
        self._lock = threading.Lock()

    def claim(self, model_id: str, gpu_indices: list[int], **_: Any) -> None:
        raise RuntimeError("behind lmw, a model's GPUs are claimed inside its load")

    def release(self, model_id: str) -> None:
        raise RuntimeError("behind lmw, a model's GPUs are released by its unload or exit")

    def owner_of(self, gpu_idx: int) -> str | None:
        with self._lock:
            return self._owner.get(gpu_idx)

    def all_claims(self) -> dict[int, str]:
        with self._lock:
            return dict(self._owner)

    def _set(self, model_id: str, gpu_indices: list[int]) -> None:
        with self._lock:
            for g in gpu_indices:
                self._owner[g] = model_id

    def _drop(self, model_id: str) -> None:
        with self._lock:
            self._owner = {g: m for g, m in self._owner.items() if m != model_id}


class LmwSupervisor(Supervisor):
    """``Supervisor`` whose state lives in ``lmw``; see the module docstring.

    ``driver`` is ``LmwSubprocessDriver`` or ``LmwDockerDriver`` (its
    ``spawn_body`` is the load's spawn). ``admission_kind`` is what
    ``configure_admission`` set in ``lmw``; ``admission_pending`` its body when
    ``lmw`` has not taken it yet (sent again before the next load). On ``"unified"`` each load sends
    its sizes, measured with ``estimate`` (``model -> bytes``) and
    ``kv_estimate`` (``(model, overrides) -> KvReserve | None``), by default
    the estimators ``admission_for_profile`` uses; ``kv_estimate=None`` means no
    KV estimator (no KV is charged), as in ``UnifiedMemoryAdmission``."""

    def __init__(
        self,
        settings: Settings,
        *,
        driver: Any,
        on_wrapper_spawn: Callable[[str, int], None] | None = None,
        admission_kind: AdmissionKind = "gpus",
        admission_pending: dict[str, Any] | None = None,
        budget_bytes: int | None = None,
        kv_store: Any = None,
        ports: Any = None,
        estimate: Callable[[Any], int] | None = _DEFAULT,
        kv_estimate: Callable[[Any, dict[str, Any] | None], KvReserve | None] | None = _DEFAULT,
    ) -> None:
        if admission_kind not in ("gpus", "unified"):
            raise ValueError(f"unknown admission kind {admission_kind!r}")
        if not callable(getattr(driver, "spawn_body", None)):
            raise TypeError("LmwSupervisor needs an lmw engine driver (with spawn_body)")
        self._lmw_gpus = _LmwGpus()
        self._lmw_driver: Any = driver
        super().__init__(
            settings,
            driver=driver,
            on_wrapper_spawn=on_wrapper_spawn,
            admission=self._lmw_gpus,
            ports=ports,
            kv_store=kv_store,
        )
        self._admission_kind: AdmissionKind = admission_kind
        # The ``POST admission`` body lmw has not taken yet (configure_admission
        # could not reach it at startup); sent before the next load.
        self._admission_pending = admission_pending
        # The unified-memory budget lmw was given, for the refusals Python makes
        # before the plan (None: not known here; lmw alone decides).
        self._budget_bytes = budget_bytes
        # model_id -> (label, firm bytes) of the running models on unified
        # memory, first claimed first: lmw's ledger as this mirror knows it.
        self._unified: dict[str, tuple[str, int]] = {}
        if admission_kind == "unified":
            from app.runtime.unified_admission import (
                _config_kv_estimate,
                _loaded_files_estimate,
            )

            if estimate is _DEFAULT:
                estimate = _loaded_files_estimate(settings.hf_cache_dir)
            if kv_estimate is _DEFAULT:
                kv_estimate = _config_kv_estimate(settings.hf_cache_dir)
        self._estimate = None if estimate is _DEFAULT else estimate
        self._kv_estimate = None if kv_estimate is _DEFAULT else kv_estimate
        # model_id -> the generation of the entry in the mirror (what its exit
        # watcher watches); gone with the entry. ``_generation`` (the public
        # counter) keeps the last load's generation for good.
        self._entry_gen: dict[str, int] = {}
        # model_id -> the newest generation lmw is known to have given the model,
        # including one a load whose answer was lost registered (see _reconcile).
        self._lmw_gen: dict[str, int] = {}
        # model_id -> the on_exit its load was given (a refused unload restarts
        # the watcher with it).
        self._on_exits: dict[str, Callable[[int], Awaitable[None]] | None] = {}

    # ---- load -------------------------------------------------------------

    async def load(
        self,
        model: Any,
        *,
        port: int,
        on_exit: Callable[[int], Awaitable[None]] | None = None,
        overrides: dict[str, Any] | None = None,
        runner: dict[str, Any] | None = None,
    ) -> None:
        """``Supervisor.load`` in lmw. ``runner``: the load's ``meta.runner``
        (lmw then runs the load after the spawn; see ``wait_load_outcome``)."""
        plan_model, kv_kwargs, kv_load = await self._prepare_kv(model)
        async with self._lock:
            if model.id in self._handles:
                raise RuntimeError(f"model {model.id} already running")
            # Before any claim.
            require_installed_engine(model, getattr(self.settings, "engine_driver", "local"))
            engine_image = self._check_pins(model)
            await self._ensure_admission()
            label = getattr(model, "served_model_name", None)
            # Python claimed the GPUs here, before the plan: a GPU taken by
            # another model is refused with its text first, as before. lmw's
            # claim inside the load stays the authority.
            if self._admission_kind == "gpus":
                await self._gpu_precheck(model)
            claim = await self._claim_body(model, overrides, label)
            firm = self._unified_precheck(model.id, label, claim)
            spec, variant, engine_id = await self._build_launch(
                model,
                plan_model,
                port=port,
                overrides=overrides,
                kv_kwargs=kv_kwargs,
                engine_image=engine_image,
            )
            spawn = self._lmw_driver.spawn_body(spec)
            docker = spawn.get("driver") == "docker"
            meta_in: dict[str, Any] = {
                "overrides": overrides,
                "variant": variant,
                "engine_model_id": engine_id,
                "kv_load": list(kv_load) if kv_load is not None else None,
                "label": label,
                "load_id": uuid.uuid4().hex,
            }
            if runner is not None:
                meta_in["runner"] = runner
            meta = _json_safe(meta_in)
            body = {"port": port, "claim": claim, "spawn": spawn, "meta": meta}
            run_id, pid, host, generation = await self._call_load(model.id, body, port, docker)

            handle = LmwHandle(run_id=run_id, pid=pid)
            self._handles[model.id] = handle
            # Spawn-time record of the wrapper pid (#278 slice 3), as Supervisor.load.
            if self._on_wrapper_spawn is not None and handle.pid is not None:
                self._on_wrapper_spawn(model.id, handle.pid)
            self._ports[model.id] = port
            self._hosts[model.id] = host
            self._overrides[model.id] = overrides
            self._variants[model.id] = variant
            if kv_load is not None:
                self._kv_loads[model.id] = kv_load
            self._engine_ids[model.id] = engine_id
            self._state[model.id] = ModelState.LOADING
            self._generation[model.id] = generation
            self._entry_gen[model.id] = generation
            self._lmw_gen[model.id] = max(generation, self._lmw_gen.get(model.id, 0))
            if self._admission_kind == "gpus":
                self._lmw_gpus._set(model.id, list(model.gpu_indices))
            elif firm is not None:
                self._unified[model.id] = (label or model.id, firm)
            self._on_exits[model.id] = on_exit
            self._watchers[model.id] = asyncio.create_task(
                self._watch_lmw_exit(model.id, generation, handle, on_exit)
            )

    async def _ensure_admission(self) -> None:
        """Send the admission lmw did not take at startup; a load refuses until it does."""
        if self._admission_pending is None:
            return
        why = await _post_admission(self._admission_pending)
        if why is not None:
            raise lmw_internal.Unavailable(f"lmw could not set the load admission: {why}")
        self._admission_pending = None

    def _unified_precheck(
        self, model_id: str, label: str | None, claim: dict[str, Any]
    ) -> int | None:
        """On unified memory, refuse before the plan with today's texts, as
        ``UnifiedMemoryAdmission.claim`` did before the build: budget unknown,
        size unknown, or over budget next to the running models (this mirror's
        view of lmw's ledger; lmw's claim inside the load stays the authority).
        Returns the load's firm bytes; None when not on unified memory or the
        budget is not known here."""
        if self._admission_kind != "unified" or self._budget_bytes is None:
            return None
        name = label or model_id
        budget = self._budget_bytes
        if budget <= 0:
            raise GpuConflict(budget_unknown_message(name))
        weights = int(claim["weights_bytes"] or 0)
        if weights <= 0:
            raise GpuConflict(size_unknown_message(name))
        kv_body = claim["kv"]
        if kv_body is None:
            kv = KvReserve(nbytes=weights // KV_FALLBACK_DIVISOR, context=0, firm=False)
        else:
            kv = KvReserve(
                nbytes=int(kv_body["nbytes"]),
                context=int(kv_body["context"]),
                firm=bool(kv_body["firm"]),
            )
        firm = weights + (kv.nbytes if kv.firm else 0)
        holders = list(self._unified.values())
        used = sum(b for _, b in holders)
        if used + firm > budget:
            raise GpuConflict(over_budget_message(name, firm, used, weights, kv, budget, holders))
        return firm

    async def _gpu_precheck(self, model: Any) -> None:
        """Refuse a load whose GPUs another model holds, with ``GpuConflict``'s
        text, from lmw's table. Advisory: a table that cannot be read skips it."""
        try:
            snap = await lmw_internal.models_snapshot()
        except lmw_internal.Unavailable:
            return
        owners: dict[int, str] = {}
        for idx, owner in snap["gpus"].items():
            try:
                owners[int(idx)] = str(owner)
            except (TypeError, ValueError):
                continue
        conflicts = [g for g in model.gpu_indices if g in owners and owners[g] != model.id]
        if not conflicts:
            return
        models = snap["models"]

        def occupant(gpu: int) -> str:
            owner = owners[gpu]
            meta = (models.get(owner) or {}).get("meta")
            label = meta.get("label") if isinstance(meta, dict) else None
            return label if isinstance(label, str) and label else owner

        raise GpuConflict(conflict_message(conflicts, occupant))

    async def _claim_body(
        self, model: Any, overrides: dict[str, Any] | None, label: str | None
    ) -> dict[str, Any]:
        """The load's claim: the GPUs and, on unified memory, the sizes
        ``UnifiedMemoryAdmission.claim`` measured (lmw decides with them)."""
        claim: dict[str, Any] = {
            "gpu_indices": list(model.gpu_indices),
            "label": label,
            "weights_bytes": None,
            "kv": None,
        }
        if self._admission_kind != "unified":
            return claim
        weights = 0
        if self._estimate is not None:
            try:
                weights = int(await asyncio.to_thread(self._estimate, model))
            except Exception as error:  # noqa: BLE001 -- fail closed in lmw, as in Python
                logger.warning("unified admission: estimate for %s failed: %s", model.id, error)
                weights = 0
        claim["weights_bytes"] = weights
        if self._kv_estimate is None:
            claim["kv"] = {"nbytes": 0, "context": 0, "firm": False}
            return claim
        try:
            kv = await asyncio.to_thread(self._kv_estimate, model, overrides)
        except Exception as error:  # noqa: BLE001 -- lmw takes the soft fallback
            logger.warning("unified admission: KV estimate for %s failed: %s", model.id, error)
            kv = None
        if kv is not None:
            claim["kv"] = {"nbytes": int(kv.nbytes), "context": int(kv.context), "firm": kv.firm}
        return claim

    async def _call_load(
        self, model_id: str, body: dict[str, Any], port: int, docker: bool
    ) -> tuple[str, int | None, str, int]:
        """``POST models/<id>/load``: the run id, pid, host and generation, or the
        error Python raised for the same failure. No read timeout for a docker
        load (it may pull its image first); ``LOCAL_LOAD_TIMEOUT_S`` for a local one. When the outcome is unknown (the
        connection failed or this task was cancelled after the request went
        out), ``_reconcile`` settles the model and the port before this raises."""
        path = _path(model_id, "load")
        try:
            answer = await lmw_internal.post(
                path, body, timeout=None if docker else LOCAL_LOAD_TIMEOUT_S
            )
        except asyncio.CancelledError:
            await _settle(self._reconcile(model_id, port))
            raise
        except lmw_internal.Unavailable as e:
            await self._reconcile(model_id, port)
            raise lmw_internal.Unavailable(f"lmw could not load the model: {e.reason}") from None
        got = answer.body
        if answer.status == 200:
            ok = (
                isinstance(got, dict)
                and isinstance(got.get("host"), str)
                and got["host"]
                and _is_int(got.get("generation"))
            )
            try:
                run_id, pid, _ = spawn_result(answer, docker=docker)
            except lmw_internal.Unavailable:
                ok = False
            if not ok:
                await self._reconcile(model_id, port)
                raise lmw_internal.Unavailable("lmw could not load the model: bad response")
            return run_id, pid, str(got["host"]), int(got["generation"])
        kind = _kind(answer)
        if kind == "already_running":
            raise RuntimeError(_detail(got) or f"model {model_id} already running")
        if kind == "gpu_conflict":
            raise GpuConflict(_detail(got) or "")
        if answer.status >= 500 and answer.status != 503:
            await self._reconcile(model_id, port)
        if 400 <= answer.status < 500 and answer.status != 409:
            # Not a spawn failure: lmw did not take the request (a bad body).
            raise lmw_internal.Unavailable(f"lmw refused the load: {_reason(answer)}")
        # A spawn failure (409, 503 stopping, 5xx), mapped as the lmw drivers map it.
        spawn_result(answer, docker=docker)
        raise lmw_internal.Unavailable(f"lmw could not load the model: {_reason(answer)}")

    async def _reconcile(self, model_id: str, port: int) -> None:
        """A load whose answer was lost may have registered the model in lmw.
        A forced unload waits for that load in lmw (both take its load lock)
        and tears the model down if it registered, which returns the port to
        lmw's pool; lmw's generation then says which it was. Not registered:
        the port goes back here.

        When the settling itself fails, nobody can say who holds the port: lmw
        may still register the model on it, or may already have returned it and
        handed it to another load. So the port is written off (``forget``: the
        caller's own release is a no-op) and left out of lmw's pool for good; a
        leaked port is the safe failure."""
        before = self._lmw_gen.get(model_id, 0)
        why: str | None = None
        snap: dict[str, Any] | None = None
        try:
            answer = await lmw_internal.post(
                _path(model_id, "unload"), {"force": True}, timeout=UNLOAD_TIMEOUT_S
            )
            if answer.status != 200:
                why = _reason(answer)
            else:
                snap = await lmw_internal.models_snapshot()
        except lmw_internal.Unavailable as e:
            why = e.reason
        if snap is None:
            self._forget_port(port)
            lmw_internal.note_failure(
                f"could not settle the lost load of {model_id} ({why}); "
                f"port {port} stays out of the pool"
            )
            return
        now: Any = snap["generations"].get(model_id)
        if _is_int(now) and now > before:
            self._lmw_gen[model_id] = int(now)
            logger.warning(
                "the load of %s lost its answer after lmw started the engine; "
                "the engine was stopped",
                model_id,
            )
            self._forget_port(port)
        elif self._port_pool is not None:
            self._port_pool.release(port)

    # ---- exit -------------------------------------------------------------

    async def _wait_exit(self, model_id: str, generation: int) -> int:
        """Long-poll lmw until the model's run of ``generation`` exits; its code.
        Transport errors and 5xx are retried every ``RETRY_S``."""
        path = _path(model_id, "exit")
        params = {"generation": str(generation), "timeout_s": f"{EXIT_POLL_S:g}"}
        while True:
            try:
                answer = await lmw_internal.call_raw(
                    "GET", path, params=params, timeout=EXIT_POLL_S + EXIT_SLACK_S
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
                    return int(rc)
            if answer.status < 500:
                lmw_internal.note_failure(f"engine exit of {model_id}: {_reason(answer)}")
            await asyncio.sleep(RETRY_S)

    async def _watch_lmw_exit(
        self,
        model_id: str,
        generation: int,
        handle: LmwHandle,
        on_exit: Callable[[int], Awaitable[None]] | None,
    ) -> None:
        """``_watch_exit`` behind lmw: lmw already freed the port and the GPUs.
        ``on_exit`` runs once, and only when the run of ``generation`` exited
        while it was still the registered one (an unload cancels this first)."""
        try:
            rc = await self._wait_exit(model_id, generation)
        except asyncio.CancelledError:
            return  # unload() cancelled us; it cleans up
        handle._returncode = rc
        if self._entry_gen.get(model_id) == generation:
            # lmw has freed the port already: stop the proxy routing to it now,
            # before waiting for the lock (this task is the mirror's only writer
            # between here and there; nothing awaits in between).
            self._forget_port(self._ports.pop(model_id, None))
            self._hosts.pop(model_id, None)
        async with self._lock:
            if self._entry_gen.get(model_id) != generation:
                return  # unload() got there first, or a newer load is registered
            self._watchers.pop(model_id, None)
            had_kv = self._drop(model_id)
        if had_kv:  # before on_exit, which may load the model again
            await self._release_kv_owner(model_id)
        if on_exit is not None:
            await on_exit(rc)

    def _drop(self, model_id: str) -> bool:
        """Empty the mirror for ``model_id`` (lmw has removed it); whether it had a
        KV tier. Keeps the generation. Caller holds the lock."""
        self._handles.pop(model_id, None)
        self._forget_port(self._ports.pop(model_id, None))
        self._hosts.pop(model_id, None)
        self._overrides.pop(model_id, None)
        self._variants.pop(model_id, None)
        had_kv = self._kv_loads.pop(model_id, None) is not None
        self._engine_ids.pop(model_id, None)
        self._state.pop(model_id, None)
        self._entry_gen.pop(model_id, None)
        self._on_exits.pop(model_id, None)
        self._lmw_gpus._drop(model_id)
        self._unified.pop(model_id, None)
        return had_kv

    def _forget_port(self, port: int | None) -> None:
        forget = getattr(self._port_pool, "forget", None)
        if port is not None and callable(forget):
            forget(port)

    def _release_port(self, port: int | None) -> None:
        # lmw returns a registered model's port itself.
        self._forget_port(port)

    # ---- the load runner (MR4b-2) -----------------------------------------

    async def wait_load_outcome(
        self, model_id: str, generation: int, *, skip: str | None = None
    ) -> LoadOutcome:
        """Long-poll lmw until its runner of the model's load of ``generation``
        has an outcome; ``skip`` (an outcome kind) is not an answer yet
        (``"healthy"``: wait for a give-up during the warm-up). Transport errors
        and 5xx are retried every ``RETRY_S``, as the exit watcher's; cancelling
        the caller cancels the poll."""
        path = _path(model_id, "load-outcome")
        params = {"generation": str(generation), "timeout_s": f"{OUTCOME_POLL_S:g}"}
        if skip is not None:
            params["skip"] = skip
        loop = asyncio.get_running_loop()
        while True:
            sent = loop.time()
            try:
                answer = await lmw_internal.call_raw(
                    "GET", path, params=params, timeout=OUTCOME_POLL_S + EXIT_SLACK_S
                )
            except lmw_internal.Unavailable:
                await asyncio.sleep(RETRY_S)
                continue
            body = answer.body
            if answer.status == 200 and isinstance(body, dict):
                if body.get("done") is False:
                    left = OUTCOME_MIN_INTERVAL_S - (loop.time() - sent)
                    if left > 0:
                        await asyncio.sleep(left)
                    continue
                got = _outcome(body)
                if got is not None:
                    return got
            if answer.status < 500:
                lmw_internal.note_failure(f"load outcome of {model_id}: {_reason(answer)}")
            await asyncio.sleep(RETRY_S)

    async def engine_still_running(self, model_id: str, generation: int) -> bool | None:
        """Whether lmw says the model's run of ``generation`` has not exited
        (``GET models/<id>/exit``, waiting up to ``ENGINE_EXIT_WAIT_S`` for an exit);
        ``None`` when lmw cannot say."""
        try:
            answer = await lmw_internal.call_raw(
                "GET",
                _path(model_id, "exit"),
                params={"generation": str(generation), "timeout_s": str(ENGINE_EXIT_WAIT_S)},
                timeout=SHORT_TIMEOUT_S,
            )
        except lmw_internal.Unavailable:
            return None
        body = answer.body
        if answer.status == 200 and isinstance(body, dict) and isinstance(body.get("exited"), bool):
            return not body["exited"]
        lmw_internal.note_failure(f"engine exit of {model_id}: {_reason(answer)}")
        return None

    async def end_load(self, model_id: str, generation: int) -> None:
        """``POST models/<id>/load-end``: lmw stops the runner of the load of
        ``generation`` and drops its progress (a newer load is not touched).
        Never raises: a failure is logged, and lmw's runner then ends with the
        engine or its own deadline."""
        try:
            answer = await lmw_internal.post(
                _path(model_id, "load-end"), {"generation": generation}, timeout=END_LOAD_TIMEOUT_S
            )
        except lmw_internal.Unavailable:
            return  # logged by the client
        if answer.status != 200:
            lmw_internal.note_failure(
                f"lmw could not end the load of {model_id}: {_reason(answer)}"
            )

    async def mark_ready_times(self, model_id: str) -> ReadyTimes | None:
        """``mark_ready``, returning lmw's timings of a load with a runner (None
        when its answer has none)."""
        return _ready_times(await self._mark(model_id, ModelState.READY))

    # ---- marks, claims ----------------------------------------------------

    async def _mark(self, model_id: str, to: ModelState) -> Any:
        """Mark the model ``to`` in lmw; lmw's answer body."""
        async with self._lock:
            answer = await lmw_internal.post(
                _path(model_id, "state"), {"to": to.value}, timeout=SHORT_TIMEOUT_S
            )
            if answer.status == 200:
                if model_id in self._state:
                    self._state[model_id] = to
                return answer.body
            if _kind(answer) == "bad_state":
                raise RuntimeError(_detail(answer.body) or "")
            raise lmw_internal.note_failure(
                f"lmw could not mark {model_id} {to.value}: {_reason(answer)}"
            )

    async def mark_warming(self, model_id: str) -> None:
        await self._mark(model_id, ModelState.WARMING)

    async def mark_ready(self, model_id: str) -> None:
        await self._mark(model_id, ModelState.READY)

    def claim(self, model_id: str, holder: str) -> str | None:
        """``Supervisor.claim`` with the claims in lmw (a short blocking call:
        its callers are synchronous)."""
        answer = lmw_internal.post_blocking(
            _path(model_id, "claim"), {"holder": holder}, timeout=SHORT_TIMEOUT_S
        )
        body = answer.body
        if answer.status == 200 and isinstance(body, dict) and "holder" in body:
            got = body["holder"]
            if got is None or isinstance(got, str):
                return got
        raise lmw_internal.note_failure(f"lmw could not claim {model_id}: {_reason(answer)}")

    def release_claim(self, model_id: str, holder: str) -> None:
        """``Supervisor.release_claim`` with the claims in lmw. Never raises (it
        runs in ``finally`` blocks and done-callbacks); a failure is logged."""
        try:
            answer = lmw_internal.post_blocking(
                _path(model_id, "release-claim"), {"holder": holder}, timeout=SHORT_TIMEOUT_S
            )
        except lmw_internal.Unavailable:
            return  # logged by the client
        if answer.status != 200:
            lmw_internal.note_failure(
                f"lmw could not release the claim on {model_id}: {_reason(answer)}"
            )

    # ---- unload -----------------------------------------------------------

    async def _unload(self, model_id: str, *, force: bool, had_kv: list[bool]) -> None:
        async with self._lock:
            cur = self._state.get(model_id)
            if cur is not None and cur is not ModelState.READY and not force:
                raise UnloadRefused(model_id, cur)
            # lmw records an unload as an exit: the watcher goes first, so its
            # on_exit cannot fire for this unload.
            watcher = self._watchers.pop(model_id, None)
            if watcher is not None and not watcher.done():
                watcher.cancel()
                await asyncio.wait({watcher})
            # #275 -- the load runner too, as Supervisor._unload.
            runner = self._load_runners.pop(model_id, None)
            if runner is not None and not runner.done():
                runner.cancel()
            got = self._handles.get(model_id)
            handle = got if isinstance(got, LmwHandle) else None
            if handle is not None:
                self._state[model_id] = ModelState.UNLOADING
            refused = False
            try:
                # Nothing in the mirror: nothing for lmw to refuse either (Python's
                # unload of an unknown model succeeds); lmw still drops a stale claim.
                try:
                    answer = await lmw_internal.post(
                        _path(model_id, "unload"),
                        {"force": force or cur is None},
                        timeout=UNLOAD_TIMEOUT_S,
                    )
                except lmw_internal.Unavailable as e:
                    # The outcome is unknown, but the mirror is dropped below as
                    # Python released in its finally. lmw runs an unload it received
                    # to the end by itself; if it never received it, the model is
                    # still registered there and not in the mirror, so the next
                    # unload of it sends force=True (``cur is None``) and tears it
                    # down, and the next load is answered already_running until then.
                    raise lmw_internal.Unavailable(
                        f"lmw could not unload the model: {e.reason}"
                    ) from None
                if _kind(answer) == "unload_refused":
                    refused = True
                    state = (answer.body or {}).get("state")
                    st = (
                        ModelState[state]
                        if isinstance(state, str) and state in ModelState.__members__
                        else cur
                    )
                    raise UnloadRefused(model_id, st or ModelState.LOADING)
                rc = (answer.body or {}).get("returncode") if answer.status == 200 else None
                if handle is not None and _is_int(rc):
                    handle._returncode = rc
                if answer.status != 200:
                    raise lmw_internal.note_failure(
                        f"lmw could not unload the model: {_reason(answer)}"
                    )
            finally:
                if refused:
                    # lmw still has it: the mirror stays, and so does a watcher.
                    if cur is not None:
                        self._state[model_id] = cur
                    gen = self._entry_gen.get(model_id)
                    if handle is not None and gen is not None:
                        self._watchers[model_id] = asyncio.create_task(
                            self._watch_lmw_exit(
                                model_id, gen, handle, self._on_exits.get(model_id)
                            )
                        )
                else:
                    self._watchers.pop(model_id, None)
                    had_kv.append(self._drop(model_id))


async def _settle(coro: Awaitable[None]) -> None:
    """Run ``coro`` to its end even if this task is cancelled meanwhile (a
    cancelled load still settles what it left in lmw)."""
    task = asyncio.ensure_future(coro)
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
        except Exception:  # noqa: BLE001 -- logged below
            break
    if task.done() and not task.cancelled() and task.exception() is not None:
        logger.warning("settling a cancelled load failed: %s", task.exception())
