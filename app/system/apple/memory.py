"""Apple memory telemetry (Metal design s8): ``vm_stat``, ``vm.swapusage`` and
``kern.memorystatus_level``, read by ``lmw`` (lmw/src/gpu/apple.rs) and asked
for over its internal API.

Same contract as ``app/system/gpu.py``: every unreadable field is None, never
0, and nothing raises.
"""

from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import Any

from app.system import lmw_internal


@dataclass
class MemoryPressure:
    """One memory reading; a field is None when that probe could not read it."""

    free: int | None = None
    active: int | None = None
    inactive: int | None = None
    wired: int | None = None
    compressed: int | None = None
    speculative: int | None = None
    swap_total_bytes: int | None = None
    swap_used_bytes: int | None = None
    swap_free_bytes: int | None = None
    pressure_level: int | None = None


def _pressure_from_json(raw: Any) -> MemoryPressure:
    """lmw's ``apple/memory`` result (``asdict(MemoryPressure)``) back into one."""
    if set(raw) != {f.name for f in dataclass_fields(MemoryPressure)}:
        raise ValueError("not a MemoryPressure")
    return MemoryPressure(**raw)


def memory_pressure() -> MemoryPressure:
    """The current memory reading (blocking; call it off the event loop):
    ``lmw``'s (``apple/memory``), and an all-None ``MemoryPressure()`` when it
    does not answer."""
    try:
        return lmw_internal.call_blocking("apple/memory", parse=_pressure_from_json)
    except lmw_internal.Unavailable:
        return MemoryPressure()
