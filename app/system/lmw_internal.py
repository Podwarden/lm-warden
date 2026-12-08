"""The client side of ``lmw``'s internal API (lmw/src/internal.rs).

When this process runs behind ``lmw`` (``VW_BEHIND_LMW=1``), ``lmw`` owns the
GPU probe and the system facts, and the Python readers in ``gpu.py``,
``gpu_nvml.py``, ``system_info.py`` and ``apple/memory.py`` ask it here instead
of probing in-process. Without ``VW_BEHIND_LMW`` (a dev run, the unit suite,
any Python started without ``lmw``) nothing in this module is used.

The GPU and system calls (``call``, ``call_blocking``) are
``GET {LMW_INTERNAL_URL}/internal/v1/<path>`` with
``Authorization: Bearer <LMW_INTERNAL_SECRET>``. A 200 answers
``{"result": <value>, "gpu_probe_health": {state, error, since, checked_at}}``;
the health replaces ``gpu._gpu_probe_health`` (one assignment) so ``gpu_probe_health()``
(``/healthz``, ``/api/stats/*``) keeps reading memory only, and ``result`` is
returned. Anything else raises ``Unavailable``: the caller returns what it
returns today when its probe fails (degrade, never raise), and the mirror keeps
its last value. A failure reason is logged once while it lasts, and recovery
once.

The engine routes (``app/runtime/engine/lmw_driver.py``) use ``call_raw`` /
``post`` and their blocking twins instead: their body is the result itself (no
envelope), and the caller reads the status code.

The secret is never logged. ``LMW_INTERNAL_URL`` and ``LMW_INTERNAL_SECRET``
are for this process only: ``take_env`` moves them out of ``os.environ`` into
this module, at import and again in ``app.main.build_app`` (as ``VW_SHELL_TOKEN``
is popped there), so no child spawned later inherits them, whoever spawns it.
``VW_BEHIND_LMW`` stays in the environment: it carries no secret and other code
reads it.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, overload

import httpx

logger = logging.getLogger(__name__)

ENV_BEHIND = "VW_BEHIND_LMW"
ENV_URL = "LMW_INTERNAL_URL"
ENV_SECRET = "LMW_INTERNAL_SECRET"

# Above lmw's worst case for one call: NVML 5 s + live nvidia-smi 5 s + the
# parallel optional probes 5 s + a second throttle spelling 5 s = 20 s.
CALL_TIMEOUT_S = 30.0
# gpu/nvml only: lmw caps NVML at 5 s (as gpu_nvml.PROBE_TIMEOUT_S does).
NVML_TIMEOUT_S = 6.0
# An engine call with no timeout (``timeout=None``: a docker spawn, which may pull
# the image) still gives up on connecting after this long.
CONNECT_TIMEOUT_S = 10.0

_PREFIX = "/internal/v1/"

# Test hook: an httpx transport (e.g. ``httpx.MockTransport``) used instead of
# the network for both the sync and the async client.
_transport: Any = None

_HEALTH_STATES = ("unknown", "ok", "failing", "absent")

T = TypeVar("T")


class Unavailable(Exception):
    """The internal call gave no usable answer; ``reason`` says why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def enabled() -> bool:
    """Whether this process runs behind ``lmw``. Read per call."""
    return os.environ.get(ENV_BEHIND) == "1"


# The internal API's URL and secret, moved here out of ``os.environ`` by
# ``take_env``. ``None``: not given.
_url: str | None = None
_secret: str | None = None
_env_lock = threading.Lock()


def take_env() -> None:
    """Move ``LMW_INTERNAL_URL`` and ``LMW_INTERNAL_SECRET`` from ``os.environ``
    into this module (popped), so a child spawned later never inherits them.
    Idempotent: a variable not in the environment (already taken) keeps the
    value held."""
    global _url, _secret
    with _env_lock:
        if ENV_URL in os.environ:
            _url = os.environ.pop(ENV_URL)
        if ENV_SECRET in os.environ:
            _secret = os.environ.pop(ENV_SECRET)


class _Notes:
    """One warning per distinct failure reason, one on recovery."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._logged: str | None = None

    def failed(self, reason: str) -> None:
        with self._lock:
            if reason == self._logged:
                return
            self._logged = reason
        logger.warning("lmw internal API unavailable: %s", reason)

    def answered(self) -> None:
        with self._lock:
            if self._logged is None:
                return
            self._logged = None
        logger.warning("lmw internal API: answering again")

    def reset(self) -> None:
        with self._lock:
            self._logged = None


_notes = _Notes()


def reset() -> None:
    """Test hook: forget the logged failure reason and the URL and secret
    held, then take them from the environment again (a test sets the two
    variables, then calls this)."""
    global _url, _secret
    _notes.reset()
    with _env_lock:
        _url = _secret = None
    take_env()


def _target(path: str) -> tuple[str, dict[str, str]]:
    base = (_url or "").strip()
    if not base:
        raise Unavailable(f"{ENV_URL} not set")
    secret = _secret or ""
    url = base.rstrip("/") + _PREFIX + path.lstrip("/")
    return url, {"Authorization": f"Bearer {secret}"}


def _transport_reason(exc: httpx.HTTPError | httpx.InvalidURL, timeout: float | None) -> str:
    if isinstance(exc, httpx.InvalidURL | httpx.UnsupportedProtocol):
        return f"{ENV_URL} is not a usable URL"
    if isinstance(exc, httpx.TimeoutException):
        if timeout is None:
            return f"timed out connecting after {CONNECT_TIMEOUT_S:g} s"
        return f"timed out after {timeout:g} s"
    if isinstance(exc, httpx.ConnectError):
        return "connection refused"
    if isinstance(exc, httpx.TransportError):
        # The listener closed or reset the connection after it was made
        # (RemoteProtocolError "Server disconnected", ReadError, WriteError).
        return "connection reset"
    return "bad response"  # e.g. a body that would not decode


def _mirror_health(raw: Any) -> None:
    from app.system import gpu

    # One new object swapped in by a single assignment: ``gpu_probe_health()``
    # returns the module global, so a reader (on the loop or a worker thread)
    # sees either the previous envelope's health or this one, never a mix.
    gpu._gpu_probe_health = gpu.GpuProbeHealth(
        state=raw["state"],
        error=raw["error"],
        since=raw["since"],
        checked_at=raw["checked_at"],
    )


def _is_time(value: Any) -> bool:
    return value is None or (isinstance(value, int | float) and not isinstance(value, bool))


def _valid_health(raw: Any) -> bool:
    """The envelope's ``gpu_probe_health``: all four keys, each of its type."""
    if not isinstance(raw, dict) or not {"state", "error", "since", "checked_at"} <= raw.keys():
        return False
    return (
        raw["state"] in _HEALTH_STATES
        and (raw["error"] is None or isinstance(raw["error"], str))
        and _is_time(raw["since"])
        and _is_time(raw["checked_at"])
    )


def _settle(
    response: httpx.Response | None,
    exc: httpx.HTTPError | httpx.InvalidURL | None,
    timeout: float,
    parse: Callable[[Any], Any] | None,
) -> Any:
    """Turn one HTTP outcome into the result, or raise ``Unavailable``."""
    try:
        if exc is not None:
            raise Unavailable(_transport_reason(exc, timeout))
        assert response is not None
        if response.status_code != 200:
            raise Unavailable(f"HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError:
            raise Unavailable("bad response") from None
        if not isinstance(body, dict) or "result" not in body:
            raise Unavailable("bad response")
        health = body.get("gpu_probe_health")
        if not _valid_health(health):
            raise Unavailable("bad response")
        result = body["result"]
        if parse is not None:
            try:
                result = parse(result)
            except Exception:  # a shape the rebuilder does not accept
                raise Unavailable("bad response") from None
    except Unavailable as unavailable:
        _notes.failed(unavailable.reason)
        raise
    _mirror_health(health)
    _notes.answered()
    return result


def _fail_early(reason: str) -> Unavailable:
    _notes.failed(reason)
    return Unavailable(reason)


@overload
async def call(path: str, *, timeout: float = ..., parse: Callable[[Any], T]) -> T: ...  # noqa: ASYNC109
@overload
async def call(path: str, *, timeout: float = ..., parse: None = None) -> Any: ...  # noqa: ASYNC109
async def call(
    path: str,
    *,
    timeout: float = CALL_TIMEOUT_S,  # noqa: ASYNC109
    parse: Callable[[Any], Any] | None = None,
) -> Any:
    """``GET`` one internal call and return its ``result`` (through ``parse``
    when given; a ``parse`` that raises is a "bad response"). Raises
    ``Unavailable`` on any failure."""
    try:
        url, headers = _target(path)
    except Unavailable as e:
        raise _fail_early(e.reason) from None
    response: httpx.Response | None = None
    err: httpx.HTTPError | httpx.InvalidURL | None = None
    try:
        async with httpx.AsyncClient(
            transport=_transport, trust_env=False, timeout=timeout
        ) as client:
            response = await client.get(url, headers=headers)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        err = e
    return _settle(response, err, timeout, parse)


@overload
def call_blocking(path: str, *, timeout: float = ..., parse: Callable[[Any], T]) -> T: ...
@overload
def call_blocking(path: str, *, timeout: float = ..., parse: None = None) -> Any: ...
def call_blocking(
    path: str,
    *,
    timeout: float = CALL_TIMEOUT_S,
    parse: Callable[[Any], Any] | None = None,
) -> Any:
    """``call`` for synchronous callers; blocks the calling thread."""
    try:
        url, headers = _target(path)
    except Unavailable as e:
        raise _fail_early(e.reason) from None
    response: httpx.Response | None = None
    err: httpx.HTTPError | httpx.InvalidURL | None = None
    try:
        with httpx.Client(transport=_transport, trust_env=False, timeout=timeout) as client:
            response = client.get(url, headers=headers)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        err = e
    return _settle(response, err, timeout, parse)


# ---- the engine routes: any method, the raw answer ---------------------------
#
# The engine routes (``engines``, ``engines/<run>/wait``, ``.../terminate``,
# ``engines/sweep-logs``) answer their result as the body itself, with no
# ``gpu_probe_health`` envelope, and their callers act on the status code
# (a 404 run, a 409 spawn failure). So these helpers return the status and the
# decoded JSON and leave the meaning to the caller. A transport failure raises
# ``Unavailable``; a 5xx is returned, and logged as a failure; any other answer
# logs recovery (the same warning-once logger as the GET calls).


@dataclass(frozen=True)
class RawAnswer:
    """One HTTP answer from the internal API: its status and its JSON body
    (``None`` when the body is not JSON)."""

    status: int
    body: Any


def note_failure(reason: str) -> Unavailable:
    """Log ``reason`` once while it lasts and return the ``Unavailable`` to raise."""
    return _fail_early(reason)


def _raw_timeout(timeout: float | None) -> httpx.Timeout:
    """``timeout`` for every phase, or with ``None`` only the connect bounded
    (``CONNECT_TIMEOUT_S``): the answer may take as long as it takes."""
    if timeout is None:
        return httpx.Timeout(None, connect=CONNECT_TIMEOUT_S)
    return httpx.Timeout(timeout)


def _raw(response: httpx.Response) -> RawAnswer:
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if response.status_code >= 500:
        _notes.failed(f"HTTP {response.status_code}")
    else:
        _notes.answered()
    return RawAnswer(response.status_code, body)


async def call_raw(
    method: str,
    path: str,
    *,
    body: Any = None,
    params: dict[str, str] | None = None,
    timeout: float | None = CALL_TIMEOUT_S,  # noqa: ASYNC109
) -> RawAnswer:
    """One internal call with ``method`` (``body`` sent as JSON when not
    ``None``); returns the status and the JSON body. Raises ``Unavailable`` on
    a transport failure only. ``timeout=None``: no limit on the answer, only
    on the connect (``CONNECT_TIMEOUT_S``)."""
    try:
        url, headers = _target(path)
    except Unavailable as e:
        raise _fail_early(e.reason) from None
    try:
        async with httpx.AsyncClient(
            transport=_transport, trust_env=False, timeout=_raw_timeout(timeout)
        ) as client:
            response = await client.request(method, url, headers=headers, json=body, params=params)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise _fail_early(_transport_reason(e, timeout)) from None
    return _raw(response)


def call_raw_blocking(
    method: str,
    path: str,
    *,
    body: Any = None,
    params: dict[str, str] | None = None,
    timeout: float = CALL_TIMEOUT_S,
) -> RawAnswer:
    """``call_raw`` for synchronous callers; blocks the calling thread."""
    try:
        url, headers = _target(path)
    except Unavailable as e:
        raise _fail_early(e.reason) from None
    try:
        with httpx.Client(transport=_transport, trust_env=False, timeout=timeout) as client:
            response = client.request(method, url, headers=headers, json=body, params=params)
    except (httpx.HTTPError, httpx.InvalidURL) as e:
        raise _fail_early(_transport_reason(e, timeout)) from None
    return _raw(response)


async def post(path: str, body: Any, *, timeout: float | None = CALL_TIMEOUT_S) -> RawAnswer:  # noqa: ASYNC109
    """``POST`` ``body`` as JSON to one internal route; see ``call_raw``."""
    return await call_raw("POST", path, body=body, timeout=timeout)


def post_blocking(path: str, body: Any, *, timeout: float = CALL_TIMEOUT_S) -> RawAnswer:
    """``post`` for synchronous callers; blocks the calling thread."""
    return call_raw_blocking("POST", path, body=body, timeout=timeout)


# ---- the model table (lmw/src/engine/supervisor/api.rs) ----------------------
#
# ``GET models`` answers the whole table: ``{"models": {id: {run_id, port, host,
# state, generation, meta, pid}}, "generations": {id: int}, "claims": {id:
# holder}, "gpus": {"<idx>": id}}``. For startup, tests and the readers that are
# not on the hot path; the proxy reads ``LmwSupervisor``'s mirror instead.

MODELS_TIMEOUT_S = 10.0


def _models_body(answer: RawAnswer) -> dict[str, Any]:
    body = answer.body
    if answer.status == 200 and isinstance(body, dict):
        if all(isinstance(body.get(k), dict) for k in ("models", "generations", "claims", "gpus")):
            return body
    reason = "bad response" if answer.status == 200 else f"HTTP {answer.status}"
    raise note_failure(f"model table: {reason}")


async def models_snapshot(*, timeout: float = MODELS_TIMEOUT_S) -> dict[str, Any]:  # noqa: ASYNC109
    """``GET models``: lmw's model table. Raises ``Unavailable`` on any failure."""
    return _models_body(await call_raw("GET", "models", timeout=timeout))


def models_snapshot_blocking(*, timeout: float = MODELS_TIMEOUT_S) -> dict[str, Any]:
    """``models_snapshot`` for synchronous callers; blocks the calling thread."""
    return _models_body(call_raw_blocking("GET", "models", timeout=timeout))


# ---- load progress (lmw/src/engine/supervisor/api.rs) --------------------------
#
# Behind lmw the load runner and its progress registry live in lmw: ``GET
# load-progress`` answers a list of raw snapshots (the MR4b-1 ``build_snapshot``
# dict, ``layout`` and ``vitals.gpu_mem_total_mib`` null, plus the load's
# ``generation`` and the tracker's ``dp_size``), ``GET load-progress/<id>`` one,
# or 404 when the model has no active load. A UI poll and the 503 estimate read
# them, so the timeout is short: their callers degrade to "no active load".

PROGRESS_TIMEOUT_S = 2.0


async def load_progress_all(*, timeout: float = PROGRESS_TIMEOUT_S) -> list[dict[str, Any]]:  # noqa: ASYNC109
    """``GET load-progress``: the raw snapshots of every active load. Raises
    ``Unavailable`` on any failure."""
    answer = await call_raw("GET", "load-progress", timeout=timeout)
    body = answer.body
    if answer.status == 200 and isinstance(body, list) and all(isinstance(s, dict) for s in body):
        return body
    reason = "bad response" if answer.status == 200 else f"HTTP {answer.status}"
    raise note_failure(f"load progress: {reason}")


async def load_progress(
    model_id: str,
    *,
    timeout: float = PROGRESS_TIMEOUT_S,  # noqa: ASYNC109
) -> dict[str, Any] | None:
    """``GET load-progress/<id>``: the raw snapshot of the model's active load,
    ``None`` when it has none (404). Raises ``Unavailable`` on any failure."""
    from urllib.parse import quote

    answer = await call_raw("GET", f"load-progress/{quote(model_id, safe='')}", timeout=timeout)
    body = answer.body
    if answer.status == 200 and isinstance(body, dict):
        return body
    if answer.status == 404:
        return None
    reason = "bad response" if answer.status == 200 else f"HTTP {answer.status}"
    raise note_failure(f"load progress of {model_id}: {reason}")


# At import: the readers that use this module (gpu, gpu_nvml, system_info,
# apple.memory) are imported by app.main before anything spawns a child.
take_env()
