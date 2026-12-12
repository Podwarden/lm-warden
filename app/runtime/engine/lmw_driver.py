"""The engine drivers: ``lmw`` spawns, watches and stops the engine processes (or
sibling containers). A driver here says *how* an engine is spawned: its
``spawn_body`` is the ``spawn`` part of ``POST models/<id>/load``, which
``LmwSupervisor`` sends, and ``spawn_result`` reads lmw's answer to it.

``LmwSubprocessDriver`` starts the engine as a process of ``lmw``: log file,
run sentinel, rotation, new session and return codes are all done by ``lmw``
(lmw/src/engine/). ``spec.env`` is sent verbatim (built by
``build_subprocess_env``, never from ``os.environ``), and ``lmw`` clears its own
environment for the child, so the internal API's secret never reaches an engine.
``spec.image`` and ``spec.gpu_indices`` are not sent (``CUDA_VISIBLE_DEVICES`` is
already in ``spec.env``). The spawn answers ``{"run_id", "pid"}``; a failed
``exec`` answers 409 with ``errno``, raised by ``spawn_result`` as the
``OSError`` Python would have raised. Selected by
``app.main._build_engine_driver`` with the local driver.

``LmwDockerDriver``: ``lmw`` runs the sibling engine container over the Docker
socket (lmw/src/engine/docker/), and this driver sends the spec with
``"driver": "docker"``, the resolved image and the three env knobs. Its
spawn answers ``{"run_id", "pid": int | null, "host"}`` (the container's host pid
and name). Selected with the docker driver. ``lmw`` rotates no log of a
docker engine: the log is truncated per spawn.
"""

from __future__ import annotations

import os
from typing import Any, NamedTuple, TypeGuard

from app.runtime.engine import EngineSpec
from app.system import lmw_internal

# Where the engine container sees the model cache. This is the path every
# shipped deployment shape gives the WARDEN too (docker-compose.yml and the
# PodWarden Hub catalogue template's compose both mount the cache volume
# here, and settings.hf_cache_dir defaults to it), which is what makes
# HF_HUB_CACHE — set from settings.hf_cache_dir by the backend's env builder —
# resolve to the same bytes on both sides. app/main.py says so out loud at
# startup if a deployment has moved VW_HF_CACHE_DIR away from it.
HFCACHE_MOUNT = "/root/.cache/huggingface"

# THE WARDEN'S DATA VOLUME IS DELIBERATELY NOT MOUNTED HERE (#265).
#
# Until this change the driver mounted ``vllm-warden-data`` at ``/data`` with
# mode "rw" in every engine container. That volume holds ``vllm-warden.db`` —
# api tokens, the admin-token audit trail, models, sessions — and the
# auto-minted ``jwt_secret`` (app/config.py). The engine container runs a
# model's code, under an image an operator or an admin token names
# (``engine_image``), with argv an admin token can extend (``extra_args``), so
# that mount handed every engine read AND write access to the control plane's
# own state: read the database, mint a session, edit the audit trail. It also
# made the docker driver no more isolated from warden state than the
# local-subprocess driver, which shares the warden's filesystem by nature.
#
# The engine needs nothing there. Its env carries no path under /data
# (``HF_HUB_CACHE`` points at the cache volume above; see
# app/runtime/backends/*/env.py), its argv names files only inside the model
# cache (app/runtime/backends/paths.py), and the per-model log file under
# ``<data_dir>/logs`` is written by the WARDEN — lmw's log pump
# streams the container's logs from outside and writes it, exactly as the
# watchdog assembles crash bundles from outside. The container writes to its
# own stdout/stderr and nothing else.
#
# The one path that ever did write there was the model cache, before the
# 2026-06-15 ENOSPC incident pointed it at its own volume (the comment in
# app/runtime/backends/vllm/env.py records it). Re-adding this mount would
# re-open both.

# vLLM tensor-parallel workers talk over POSIX shared memory (the
# shm_broadcast message queue + custom-all-reduce CUDA-IPC handles). A
# sibling engine container's default 64MB /dev/shm is far too small for
# TP>1, and the workers hang at the distributed-init barrier with no crash
# and no error — the model just sits in "loading" forever. The engine
# container therefore gets an enlarged /dev/shm of its own
# (VLLM_ENGINE_SHM_SIZE, default 16g) in a private IPC namespace
# (VLLM_ENGINE_IPC_MODE, default "private"): all of an engine's
# tensor-parallel workers run in the one container, so they share that
# /dev/shm without sharing the host's. Both knobs are env-overridable:
# VLLM_ENGINE_IPC_MODE=host restores the host IPC namespace, and an empty
# value leaves the IPC mode to the Docker daemon's default.

# A sibling engine container lands on the default bridge by default — a
# DIFFERENT network from the control-plane's compose network, so the API
# container cannot reach it at all (no shared subnet, no shared DNS) and
# every health probe/proxy hangs while the model sits in "loading" forever.
# Attach the engine to the control-plane's network instead; docker's
# embedded DNS then resolves the engine by its container name
# (``vllm-warden-engine-<model_id>``), which is exactly what engine_host()
# hands the supervisor. Empty => no network is named: the engine lands on
# the daemon's default bridge, where container names do not resolve, so the
# warden cannot reach it by engine_host() unless something outside LM Warden
# maps the name (the contract tests do, through a proxy). No shipped setup
# sets it empty. The engine port is published on the host's loopback only
# and is never how the warden reaches the engine.


class EngineKnobs(NamedTuple):
    """The three engine-container knobs above; an empty value means "not set"."""

    shm_size: str
    ipc_mode: str
    network: str


def read_engine_knobs() -> EngineKnobs:
    """Read ``VLLM_ENGINE_SHM_SIZE``, ``VLLM_ENGINE_IPC_MODE`` and
    ``VW_ENGINE_NETWORK`` from the environment. This module reads them once, at
    import, into the constants below; ``LmwDockerDriver`` reads them again when
    it is built and sends them to ``lmw``."""
    return EngineKnobs(
        shm_size=os.environ.get("VLLM_ENGINE_SHM_SIZE", "16g"),
        ipc_mode=os.environ.get("VLLM_ENGINE_IPC_MODE", "private"),
        network=os.environ.get("VW_ENGINE_NETWORK", "vllm-warden_default"),
    )


_IMPORT_KNOBS = read_engine_knobs()
ENGINE_SHM_SIZE = _IMPORT_KNOBS.shm_size
ENGINE_IPC_MODE = _IMPORT_KNOBS.ipc_mode
ENGINE_NETWORK = _IMPORT_KNOBS.network

ENGINE_NAME_PREFIX = "vllm-warden-engine-"

# Backends whose engine container keeps the historical, un-suffixed name.
# ``None`` is decision D6's NULL-means-vLLM; "vllm" is the same thing spelled
# out. Both must map to the old name or every running container is orphaned.
_UNSUFFIXED_BACKENDS = (None, "", "vllm")


def _engine_name(model_id: str, backend: str | None = None) -> str:
    """Container name for one model's engine.

    ``backend`` is a per-model column an operator can switch. Switching it leaves the previous
    engine's container behind under a name the new engine would claim, and the
    two are different programs.

    The vLLM name is BYTE-IDENTICAL to what shipped, so no running container is
    orphaned; only a non-default backend adds a segment. The
    ``vllm-warden-engine-`` prefix itself does not change -- that identity
    belongs to the rename (§8.3, sub-project A).
    """
    suffix = "" if backend in _UNSUFFIXED_BACKENDS else f"-{backend}"
    return f"{ENGINE_NAME_PREFIX}{model_id}{suffix}"


# A local spawn: a fork, answered in well under a second (``LmwSupervisor``'s
# local load timeout is built on it).
SPAWN_TIMEOUT_S = 30.0
# The text every spawn failure through lmw starts with.
SPAWN_PREFIX = "lmw could not spawn the engine"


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
    whose container never published its host pid. ``LmwSupervisor`` sets the
    return code when lmw reports the exit."""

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


def spawn_result(answer: lmw_internal.RawAnswer, *, docker: bool) -> tuple[str, int | None, Any]:
    """Read the spawn inside ``POST models/<id>/load``'s answer: the run id, the
    pid and the body. A 409 with an ``errno`` raises the ``OSError`` Python would
    have raised (a missing binary, an unreachable Docker socket). A docker run's
    409 without one raises ``lmw_internal.Unavailable`` with lmw's text alone
    (``docker: <status> <daemon message>``, or the ``DOCKER_HOST`` refusal): it
    is the load's ``last_error``, as docker-py's ``APIError`` text was. Any other
    failure raises ``Unavailable("lmw could not spawn the engine: ...")``. A local
    run's pid must be a positive int; a docker run's may be ``None``."""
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


class LmwSubprocessDriver:
    # The engine is a process in the warden container, as with the local
    # driver: its version is the image's, so ``EngineSpec.image`` cannot apply.
    supports_engine_image = False

    def __init__(self, *, log_dir: str, log_max_bytes: int = 0) -> None:
        # Absolute: lmw resolves a relative path against its own working directory.
        self._log_dir = os.path.abspath(log_dir)
        self._log_max_bytes = log_max_bytes

    def spawn_body(self, spec: EngineSpec) -> dict[str, Any]:
        """The spawn JSON for ``spec``: the ``spawn`` part of ``POST
        models/<id>/load``."""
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


class LmwDockerDriver:
    """The engine is a sibling container that lmw creates, starts, follows (the
    log pump), waits for and stops. The log is truncated per spawn and not
    rotated."""

    # The image is chosen per spawn, so an engine-version pin is honoured.
    supports_engine_image = True

    def __init__(self, *, image: str, log_dir: str) -> None:
        self._image = image
        # Absolute: lmw resolves a relative path against its own working directory.
        self._log_dir = os.path.abspath(log_dir)
        self._knobs = read_engine_knobs()

    @property
    def default_image(self) -> str:
        """The image an engine runs when its spec pins none (recorded in the
        model's variant)."""
        return self._image

    def engine_host(self, model_id: str) -> str:
        # The un-suffixed container name on the shared network. The supervisor
        # keeps the name lmw answered for each load (it depends on the backend).
        return _engine_name(model_id)

    def spawn_body(self, spec: EngineSpec) -> dict[str, Any]:
        """The spawn JSON for ``spec``: the ``spawn`` part of ``POST
        models/<id>/load``."""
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
