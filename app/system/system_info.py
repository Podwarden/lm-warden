"""Hardware + OS + Docker inventory for ``GET /api/system/info`` (#148).

The stats page needs static system context (CPU model, total RAM, GPU model
+ VRAM + driver/CUDA versions, OS, Docker runtime) to make the live numbers
on the same page interpretable. ``lmw`` collects it (lmw/src/sysinfo.rs) and
this module asks its internal API. None of these values change
minute-to-minute, so the assembled response is cached in-process for 60 s.

When ``lmw`` does not answer, the readers degrade to placeholders rather than
raising, so the endpoint never 500s; the placeholders are served but not
cached.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from app.system import lmw_internal

# 60s cache — issue #148 AC: "Cache the response for 60 seconds (hardware
# does not change minute-to-minute)."
CACHE_TTL_SECONDS = 60.0


def _list_from_json(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not all(isinstance(g, dict) for g in raw):
        raise ValueError("not a GPU list")
    return raw


def collect_gpus() -> list[dict[str, Any]]:
    """The ``/api/system/info`` GPU list (blocking; call it off the event loop):
    ``lmw``'s (``system/gpus``), and ``[]`` when it does not answer, so the
    endpoint still returns 200 with ``gpus: []`` and the UI renders an empty
    state.
    """
    try:
        return lmw_internal.call_blocking("system/gpus", parse=_list_from_json)
    except lmw_internal.Unavailable:
        return []


# ---------------------------------------------------------------------------
# Aggregator + cache
# ---------------------------------------------------------------------------


# What ``collect_system_info`` answers when lmw does not: every
# slot its placeholder. A function of nothing, so it is safe to share; callers
# get a deep copy.
DEGRADED_SYSTEM_INFO: dict[str, Any] = {
    "cpu": {"model": "unknown", "physical_cores": 0, "threads": 0},
    "ram": {"total_mb": 0},
    "gpus": [],
    "os": {"name": "unknown", "version": "unknown", "kernel": "unknown"},
    "docker": {"version": None, "runtime": None, "available": False},
}

_SYSTEM_INFO_KEYS = frozenset(DEGRADED_SYSTEM_INFO)


class DegradedSystemInfo(dict[str, Any]):
    """The placeholders ``collect_system_info`` serves because ``lmw`` did not
    answer: a plain dict to every reader (the route serialises it as one), and
    the type is the marker ``SystemInfoCache`` checks. Equality is no marker: a
    genuine answer can match every placeholder (a host whose probes all fail)
    and is cached like any other."""


def _info_from_json(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict) or set(raw) != _SYSTEM_INFO_KEYS:
        raise ValueError("not a system-info payload")
    return raw


def collect_system_info() -> dict[str, Any]:
    """Build the full response payload for ``GET /api/system/info``: ``lmw``'s
    (``system/info``). When it does not answer, ``DEGRADED_SYSTEM_INFO`` as a
    ``DegradedSystemInfo`` (never raises), so the frontend renders "unavailable"
    in every slot instead of failing the panel.
    """
    try:
        return lmw_internal.call_blocking("system/info", parse=_info_from_json)
    except lmw_internal.Unavailable:
        return DegradedSystemInfo(copy.deepcopy(DEGRADED_SYSTEM_INFO))


@dataclass
class SystemInfoCache:
    """In-process 60s cache for ``collect_system_info``.

    Lives on ``app.state.system_info_cache`` so tests can inject their own
    instance (e.g. with ``ttl=0`` to disable caching, or a frozen clock).
    Concurrency: the underlying probe is idempotent and cheap on a
    cache-hit, so we don't bother with a lock — the worst case is two
    parallel cache-misses both running collect_system_info and racing to
    write _cached. The result is identical either way.
    """

    ttl: float = CACHE_TTL_SECONDS
    clock: Any = field(default=time.monotonic)
    collector: Any = field(default=collect_system_info)
    _cached: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _cached_at: float = field(default=-1e9, init=False, repr=False)
    invocations: int = field(default=0, init=False)  # exposed for tests

    def get(self) -> dict[str, Any]:
        now = self.clock()
        if self._cached is not None and (now - self._cached_at) < self.ttl:
            return self._cached
        self.invocations += 1
        payload: dict[str, Any] = self.collector()
        if isinstance(payload, DegradedSystemInfo):
            # lmw did not answer: serve the placeholders but keep nothing, so
            # the next request asks again instead of waiting out the TTL.
            return payload
        self._cached = payload
        self._cached_at = now
        return payload
