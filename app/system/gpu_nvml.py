"""NVML GPU probe through the ``lmw_gpu`` native extension (native/lmw_gpu).

``app/system/gpu.py`` asks this module first and falls back to nvidia-smi
when it returns None. That happens when the extension is not installed (a
source checkout, the test container, macOS), when NVML cannot initialise (no
driver, a container without the GPU grant), when ``VW_GPU_PROBE=nvidia-smi``
forces the old path, or when NVML errored or did not answer in time.

NVML runs in-process, so a wedged driver cannot be killed the way a hung
nvidia-smi child is. Two rules contain that:

* the call runs on its own DAEMON thread and the caller stops waiting after
  ``PROBE_TIMEOUT_S`` (the thread is left behind; it cannot be cancelled). Not
  the default executor: its worker threads are joined at interpreter exit, so
  one call stuck in the driver would hang the API's shutdown until killed;
* while that thread is still stuck, no new one is started -- every probe goes
  straight to nvidia-smi, whose own timeout and kill then report the driver
  as failing, as before this module existed.

Concurrent callers (the stats sampler and the /api/system/gpus endpoint) share
one in-flight call instead of each starting a thread.

``snapshot_blocking()`` serves the synchronous callers: ``/api/system/info``
and the watchdog's orphan reaper, both of which call it on a worker thread
(``asyncio.to_thread``), never on the event loop: it blocks for about 40 ms,
never more than ``PROBE_TIMEOUT_S`` (behind ``lmw``, ``NVML_TIMEOUT_S``). It obeys the same two rules and shares the "stuck" state
with the async path: the extension serialises NVML calls behind one lock, so
while any call is stuck in the driver every new one would queue behind it.

Behind ``lmw`` (``VW_BEHIND_LMW=1``) ``lmw`` owns the NVML session: both
functions ask its internal API (``gpu/nvml``, ``lmw_internal.NVML_TIMEOUT_S``)
and return None when it does not answer, and this process never imports
``lmw_gpu``.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import threading
from types import ModuleType
from typing import Any

from app.system import lmw_internal

logger = logging.getLogger(__name__)

PROBE_TIMEOUT_S = 5.0

# "auto" (default): NVML when available, else nvidia-smi.
# "nvidia-smi": never use NVML -- the escape hatch if a driver's NVML
# misreports something nvidia-smi gets right.
PROBE_ENV = "VW_GPU_PROBE"
_PROBE_MODES = ("auto", "nvidia-smi")


def _load_extension() -> ModuleType | None:
    try:
        return importlib.import_module("lmw_gpu")
    except ImportError:
        return None


def _run_on_daemon_thread(fn: Any) -> asyncio.Future[Any]:
    """Run ``fn()`` on a new daemon thread; its result or error lands on the
    returned future. A daemon thread is not joined at exit, so a call that never
    returns cannot hold the process up (see the module docstring)."""
    loop = asyncio.get_running_loop()
    fut: asyncio.Future[Any] = loop.create_future()

    def settle(ok: bool, value: Any) -> None:
        if fut.done():
            return
        if ok:
            fut.set_result(value)
        else:
            fut.set_exception(value)

    def run() -> None:
        try:
            result = fn()
        except BaseException as exc:  # handed to the awaiting coroutine
            ok, value = False, exc
        else:
            ok, value = True, result
        try:
            loop.call_soon_threadsafe(settle, ok, value)
        except RuntimeError:
            pass  # the loop closed while the call was stuck: nobody is waiting

    threading.Thread(target=run, name="lmw-gpu-nvml", daemon=True).start()
    return fut


class _NvmlProbe:
    def __init__(self) -> None:
        self._module: ModuleType | None = None
        self._loaded = False
        self._inflight: asyncio.Future[dict[str, Any]] | None = None
        self._stuck = False
        self._blocking_stuck: threading.Thread | None = None
        self._lock = threading.Lock()
        self._logged: str | None = None

    def reset(self, module: ModuleType | None = None, *, loaded: bool = False) -> None:
        """Test hook. ``loaded=True`` pins ``module`` (None = not installed)
        instead of importing the real extension on first use."""
        self._module = module
        self._loaded = loaded
        self._inflight = None
        self._stuck = False
        self._blocking_stuck = None
        self._logged = None

    def _extension(self) -> ModuleType | None:
        if not self._loaded:
            self._module = _load_extension()
            self._loaded = True
        return self._module

    def _note(self, message: str) -> None:
        """Log a fallback reason once per distinct reason, not per probe."""
        if message != self._logged:
            self._logged = message
            logger.warning("GPU probe: %s; using nvidia-smi", message)

    def _usable_extension(self) -> ModuleType | None:
        """The extension when this probe may call NVML now, else None."""
        mode = os.environ.get(PROBE_ENV, "auto").strip().lower() or "auto"
        if mode not in _PROBE_MODES:
            self._note(f"{PROBE_ENV}={mode!r} is not one of {', '.join(_PROBE_MODES)}")
            return None
        if mode == "nvidia-smi":
            return None
        return self._extension()

    def _any_call_stuck(self) -> bool:
        if self._stuck and self._inflight is not None and not self._inflight.done():
            return True
        stuck = self._blocking_stuck
        if stuck is not None and stuck.is_alive():
            return True
        self._blocking_stuck = None
        return False

    def _failed(self, ext: ModuleType, exc: BaseException) -> None:
        unavailable = getattr(ext, "NvmlUnavailable", None)
        if unavailable is not None and isinstance(exc, unavailable):
            # No driver / no grant: the expected state of a CPU-only host.
            # nvidia-smi then reports it as absent or failing.
            logger.debug("NVML unavailable: %s", exc)
        else:
            self._note(f"NVML probe failed: {exc}")

    def _answered(self, raw: Any) -> dict[str, Any]:
        if self._logged is not None:
            logger.warning("GPU probe: NVML answering again")
            self._logged = None
        return dict(raw)

    def snapshot_blocking(self) -> dict[str, Any] | None:
        """The same reading for a synchronous caller. Blocks the calling
        thread up to ``PROBE_TIMEOUT_S``; None means use nvidia-smi."""
        ext = self._usable_extension()
        if ext is None:
            return None
        with self._lock:
            if self._any_call_stuck():
                return None
            box: dict[str, Any] = {}

            def run() -> None:
                try:
                    box["raw"] = ext.snapshot()
                except BaseException as exc:  # handed to the waiting caller
                    box["exc"] = exc

            worker = threading.Thread(target=run, name="lmw-gpu-nvml", daemon=True)
            worker.start()
            worker.join(PROBE_TIMEOUT_S)
            if worker.is_alive():
                self._blocking_stuck = worker
                self._note(f"NVML did not answer within {PROBE_TIMEOUT_S:g} s")
                return None
        if "exc" in box:
            self._failed(ext, box["exc"])
            return None
        return self._answered(box["raw"])

    async def snapshot(self) -> dict[str, Any] | None:
        ext = self._usable_extension()
        if ext is None:
            return None
        if self._any_call_stuck():
            return None

        if self._inflight is None or self._inflight.done():
            self._stuck = False
            self._inflight = _run_on_daemon_thread(ext.snapshot)
            # A call abandoned on timeout may still finish with an error that
            # nobody awaits; retrieve it so asyncio does not log it at GC.
            self._inflight.add_done_callback(lambda f: f.cancelled() or f.exception())
        fut = self._inflight
        try:
            raw = await asyncio.wait_for(asyncio.shield(fut), timeout=PROBE_TIMEOUT_S)
        except TimeoutError:
            self._stuck = True
            self._note(f"NVML did not answer within {PROBE_TIMEOUT_S:g} s")
            return None
        except Exception as exc:
            self._failed(ext, exc)
            return None
        return self._answered(raw)


_probe = _NvmlProbe()


def _nvml_from_json(raw: Any) -> dict[str, Any] | None:
    """lmw's ``gpu/nvml`` result: the ``lmw_gpu.snapshot()`` dict, or null."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("not an NVML snapshot")
    return raw


async def snapshot() -> dict[str, Any] | None:
    """One NVML reading of every GPU as plain dicts, or None to use nvidia-smi."""
    if lmw_internal.enabled():
        try:
            return await lmw_internal.call(
                "gpu/nvml", timeout=lmw_internal.NVML_TIMEOUT_S, parse=_nvml_from_json
            )
        except lmw_internal.Unavailable:
            return None
    return await _probe.snapshot()


def snapshot_blocking() -> dict[str, Any] | None:
    """``snapshot()`` for synchronous callers; see ``_NvmlProbe.snapshot_blocking``.
    Behind ``lmw`` a blocking call to ``gpu/nvml`` (up to ``NVML_TIMEOUT_S``)."""
    if lmw_internal.enabled():
        try:
            return lmw_internal.call_blocking(
                "gpu/nvml", timeout=lmw_internal.NVML_TIMEOUT_S, parse=_nvml_from_json
            )
        except lmw_internal.Unavailable:
            return None
    return _probe.snapshot_blocking()


def reset(module: ModuleType | None = None, *, loaded: bool = False) -> None:
    """Test hook; see ``_NvmlProbe.reset``."""
    _probe.reset(module, loaded=loaded)
