"""The GPU readings: the value types and the readers that ask ``lmw`` for them.

``lmw`` owns the GPU probe (NVML, nvidia-smi and the Apple ``ioreg`` / ``sysctl``
/ Metal readings; lmw/src/gpu). Each reader here asks its internal API
(``app/system/lmw_internal.py``), rebuilds the answer into the dataclasses below
and degrades, never raises, when ``lmw`` does not answer, which includes a
process started without ``lmw`` (no ``LMW_INTERNAL_URL``). Every answer also
carries the probe health, which ``lmw_internal`` mirrors into
``_gpu_probe_health`` so ``gpu_probe_health()`` reads memory only.
"""

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal

from app.models.capacity import UnifiedCapacity
from app.system import lmw_internal


@dataclass
class GpuInfo:
    index: int
    name: str
    memory_total_mib: int
    memory_used_mib: int
    utilization_pct: int
    # S7 (#124) — current power draw in watts. ``None`` when the driver
    # reports "[Not Supported]" / "[N/A]" or the field can't be parsed.
    # New rows on cards that DO report power get a real float; the sampler
    # only writes to ``power_samples`` when this field is non-None.
    power_w: float | None = None


@dataclass
class GpuLive:
    index: int
    uuid: str
    name: str
    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    utilization_pct: int
    # #176 — CUDA compute capability (e.g. 8.6 for sm_86). ``None`` when the
    # driver reports "[Not Supported]" / "[N/A]" or the field can't be parsed;
    # the capability-warning layer treats None as "can't classify" and emits
    # no warnings rather than fabricating one.
    compute_cap: float | None = None
    # ---- per-card telemetry (lmw's live query, lmw/src/gpu/smi.rs) ---------
    # Each is None when the card/driver reports "[N/A]" / "[Not Supported]"
    # for that field, or the row predates the column. None means "not
    # reported" and is rendered as such; it is never a stand-in for 0.
    bus_id: str | None = None
    temperature_c: int | None = None
    fan_pct: int | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    # True/False when the driver reports "Enabled"/"Disabled"; None when the
    # card has no ECC at all ("[N/A]"). Consumer cards are the None case.
    ecc_enabled: bool | None = None
    pstate: str | None = None
    sm_clock_mhz: int | None = None
    # ---- clock ceilings + memory clock (columns 21-23) ---------------------
    # Each clock is shown against its own maximum. A missing maximum leaves
    # the reading standing alone; it is never invented from the other card.
    sm_clock_max_mhz: int | None = None
    mem_clock_mhz: int | None = None
    mem_clock_max_mhz: int | None = None
    # ---- PCIe link (columns 17-20) ------------------------------------------
    # gen_current sits at 1 on an idle card and is NOT a fault; width_current
    # below width_max is a permanent slot/riser limit and is. gen_max is the
    # NEGOTIATED ceiling — what the link will actually do.
    pcie_gen_current: int | None = None
    pcie_gen_max: int | None = None
    pcie_width_current: int | None = None
    pcie_width_max: int | None = None
    # ---- static facts merged from the separate probes ----------------------
    # Endpoint capabilities (pcie.link.gen.gpumax/hostmax). Shown beside
    # pcie_gen_max only when they exceed it — that is the honest reading of
    # "both ends can do Gen 4 but the link settled at Gen 3".
    pcie_gen_gpu_max: int | None = None
    pcie_gen_host_max: int | None = None
    # From ``nvidia-smi nvlink -s`` (see NvlinkStatus). None when that probe
    # failed or printed nothing for this index — distinct from "unsupported".
    nvlink: "NvlinkStatus | None" = None
    # From ``nvidia-smi -q -d TEMPERATURE``: the driver's own thresholds for
    # this card. ``temp_slowdown_c`` is the clock-throttle point — the limit
    # the temperature reading is shown against.
    temp_slowdown_c: int | None = None
    temp_shutdown_c: int | None = None
    temp_max_operating_c: int | None = None
    # From the throttle-reason query, merged by index on every probe (it is
    # live, not static). None when the probe gave nothing for this card —
    # distinct from "nothing is throttling", which is a ThrottleReasons with
    # every flag False.
    throttle: "ThrottleReasons | None" = None


@dataclass
class ThrottleReasons:
    """Why this card's clocks are where they are, as the driver states it.

    Each flag is True/False when known and None when the driver printed
    "[N/A]" for the column AND the bitmask could not fill it in. ``mask`` is
    the raw ``.active`` value. The named flags are what the panel words —
    thermal, power cap and hardware slowdown are different problems with
    different fixes, so they are never collapsed into one "throttled".
    """

    mask: int | None = None
    sw_thermal: bool | None = None
    hw_thermal: bool | None = None
    sw_power_cap: bool | None = None
    hw_slowdown: bool | None = None
    hw_power_brake: bool | None = None
    idle: bool | None = None


@dataclass
class GpuTopology:
    """The ``nvidia-smi topo -m`` matrix over the GPUs it listed.

    ``indices[i]`` is the GPU number of row/column ``i``; ``matrix[i][j]`` is
    the legend code between them: ``X`` self, ``NV#`` a bond of # NVLinks,
    and PIX / PXB / PHB / NODE / SYS all meaning *no direct link* — the pair
    is routed through PCIe at increasing distance. NIC rows and columns are
    dropped; only GPU-to-GPU cells are kept.
    """

    indices: list[int] = field(default_factory=list)
    matrix: list[list[str]] = field(default_factory=list)


NvlinkState = Literal["unsupported", "inactive", "active"]


@dataclass
class NvlinkStatus:
    """One card's NVLink standing, from ``nvidia-smi nvlink -s``.

    ``unsupported`` — the silicon has no NVLink (RTX A4000, consumer cards).
    ``inactive``    — the card supports it but every link is down (a lone
                      Quadro RTX 5000 with no bridge fitted).
    ``active``      — at least one link is up; ``active_links`` of
                      ``total_links`` carry traffic at ``link_speed_gbs``.
    """

    state: NvlinkState
    active_links: int = 0
    total_links: int = 0
    link_speed_gbs: float | None = None


@dataclass
class GpuComputeApp:
    pid: int
    gpu_uuid: str
    process_name: str
    memory_mib: int


@dataclass
class GpuSnapshot:
    """Result of a live GPU probe: per-GPU stats + compute holders."""

    gpus: list[GpuLive] = field(default_factory=list)
    apps: list[GpuComputeApp] = field(default_factory=list)
    probe_error: str | None = None
    # A relationship BETWEEN cards, so it sits beside the list rather than on
    # each row. None when ``topo -m`` gave nothing.
    topology: GpuTopology | None = None


# CUDA compute capability -> GPU generation. nvidia-smi has no architecture
# field (``--help-query-gpu`` lists none); ``compute_cap`` is the only
# queryable source, and the mapping is a fixed fact of the silicon. Keyed
# exactly: an unrecognised capability returns None and the panel shows the
# raw number and says the generation is not recognised, because the next
# generation's number is not public and inventing an entry would produce a
# confidently wrong label the day one ships.
_ARCH_BY_MAJOR: dict[int, str] = {5: "Maxwell", 6: "Pascal", 10: "Blackwell"}
_ARCH_BY_CAP: dict[tuple[int, int], str] = {
    (7, 0): "Volta",
    (7, 2): "Volta",
    (7, 5): "Turing",
    (8, 0): "Ampere",
    (8, 6): "Ampere",
    (8, 7): "Ampere",
    (8, 9): "Ada Lovelace",
    (9, 0): "Hopper",
    (12, 0): "Blackwell",
}


def architecture_for(compute_cap: float | None) -> str | None:
    """GPU generation for a compute capability, or None when unrecognised."""
    if compute_cap is None or compute_cap < 0:
        return None
    major = int(compute_cap)
    minor = round((compute_cap - major) * 10)
    if (major, minor) in _ARCH_BY_CAP:
        return _ARCH_BY_CAP[(major, minor)]
    return _ARCH_BY_MAJOR.get(major)


GpuProbeState = Literal["unknown", "ok", "failing", "absent"]


@dataclass
class GpuProbeHealth:
    """Whether the warden can currently read its GPUs (#255).

    Tracks only the PRIMARY probes (the per-card query the stats sampler and
    the live snapshot both run). The optional ones -- NVLink, thermal limits,
    PCIe caps, topology, throttle reasons -- legitimately fail on some drivers
    and must not turn a healthy box into a failing one.

      unknown  no primary probe has run yet
      ok       the last primary probe answered
      failing  nvidia-smi is installed but did not answer -- e.g. "Failed to
               initialize NVML: Unknown Error" after a systemd reload revoked
               the container's GPU grant (#254). The engine already running
               keeps serving; the next model load fails.
      absent   no nvidia-smi on PATH: a CPU-only install, not a fault
    """

    state: GpuProbeState = "unknown"
    error: str | None = None
    # Wall-clock time (epoch s) the current state began, and of the last probe.
    since: float | None = None
    checked_at: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "error": self.error,
            "since": self.since,
            "checked_at": self.checked_at,
        }


_gpu_probe_health = GpuProbeHealth()


def gpu_probe_health() -> GpuProbeHealth:
    """The last-known GPU probe state: the health ``lmw`` sent with its last
    answer (``lmw_internal`` mirrors it here). Reads memory only, so /healthz
    can report it on every poll."""
    return _gpu_probe_health


def reset_gpu_probe_health() -> None:
    """Test hook."""
    global _gpu_probe_health
    _gpu_probe_health = GpuProbeHealth()


async def _apple_capacity() -> UnifiedCapacity:
    """The Mac's capacity probes as one ``UnifiedCapacity`` (Metal design s7) — the
    single source of truth behind ``_apple_budget_mib`` (GPU table, shell feed) and
    the unified-memory admission budget. ``lmw``'s (``apple/capacity``); when it does
    not answer, ``UnifiedCapacity(memsize=None)``, whose budget is 0 (fail closed).
    """
    try:
        return await lmw_internal.call("apple/capacity", parse=capacity_from_json)
    except lmw_internal.Unavailable:
        return UnifiedCapacity(memsize=None)  # budget 0: fail closed


async def _apple_budget_mib() -> int:
    """The GPU memory budget for the apple dispatch, in MiB.

    The §7 device budget — ``min(recommendedMaxWorkingSetSize,
    iogpu.wired_limit_mb)`` clamped to ``hw.memsize`` — before the OS
    reserve (that is admission's business). Without a Metal ceiling it is
    the pre-P6 ``hw.memsize`` stand-in; an unreadable ``hw.memsize`` is 0.
    Never raises.
    """
    return (await _apple_capacity()).device_budget // (2**20)


async def detect_gpus() -> list[GpuInfo]:
    """The current per-GPU readings, ``lmw``'s (``gpu/gpus``). Raises
    ``lmw_internal.Unavailable`` when lmw does not answer.

    For a caller that must not take "no answer" for "no GPUs": the setup wizard
    records the allow-list once, and nothing edits it later (#371). An answer
    of [] is an answer, whatever the probe state (a GPU-less host whose
    nvidia-smi exits 6 is "failing" and has no GPU).
    """
    return await lmw_internal.call("gpu/gpus", parse=gpu_infos_from_json)


async def query_gpus() -> list[GpuInfo]:
    """The current per-GPU readings: ``lmw``'s (``gpu/gpus``), and [] when it does
    not answer."""
    try:
        return await detect_gpus()
    except lmw_internal.Unavailable:
        return []


async def query_gpu_snapshot() -> GpuSnapshot:
    """Live probe: per-GPU stats + telemetry + compute holders.

    ``lmw``'s (``gpu/snapshot``); when it does not answer, the snapshot is empty
    with ``probe_error`` "GPU probe unavailable: <reason>", so the API can surface
    the cause without 500'ing.
    """
    try:
        return await lmw_internal.call("gpu/snapshot", parse=snapshot_from_json)
    except lmw_internal.Unavailable as e:
        return GpuSnapshot(
            gpus=[], apps=[], probe_error=f"GPU probe unavailable: {e.reason}", topology=None
        )


# ---- rebuilding lmw's answers ----------------------------------------------
# lmw's internal API answers with ``dataclasses.asdict`` of these values
# (lmw/src/gpu/types.rs keeps the field names). The rebuilders accept exactly
# those fields: an unknown or missing one raises, which the client reports as
# a bad response.


def _exact_fields(cls: type, raw: Any) -> dict[str, Any]:
    """``raw`` when it is a dict with exactly ``cls``'s dataclass fields."""
    names = {f.name for f in dataclasses.fields(cls)}
    if not isinstance(raw, dict) or set(raw) != names:
        raise ValueError(f"not a {cls.__name__}")
    return dict(raw)


def _gpu_live_from_json(raw: Any) -> GpuLive:
    fields = _exact_fields(GpuLive, raw)
    nvlink = fields.pop("nvlink")
    throttle = fields.pop("throttle")
    return GpuLive(
        **fields,
        nvlink=NvlinkStatus(**_exact_fields(NvlinkStatus, nvlink)) if nvlink is not None else None,
        throttle=(
            ThrottleReasons(**_exact_fields(ThrottleReasons, throttle))
            if throttle is not None
            else None
        ),
    )


def snapshot_from_json(raw: Any) -> GpuSnapshot:
    """``asdict(GpuSnapshot)`` back into a GpuSnapshot."""
    fields = _exact_fields(GpuSnapshot, raw)
    topology = fields["topology"]
    return GpuSnapshot(
        gpus=[_gpu_live_from_json(g) for g in fields["gpus"]],
        apps=[GpuComputeApp(**_exact_fields(GpuComputeApp, a)) for a in fields["apps"]],
        probe_error=fields["probe_error"],
        topology=(
            GpuTopology(**_exact_fields(GpuTopology, topology)) if topology is not None else None
        ),
    )


def gpu_infos_from_json(raw: Any) -> list[GpuInfo]:
    """``[asdict(GpuInfo)]`` back into GpuInfo rows."""
    if not isinstance(raw, list):
        raise ValueError("not a GpuInfo list")
    return [GpuInfo(**_exact_fields(GpuInfo, g)) for g in raw]


def capacity_from_json(raw: Any) -> UnifiedCapacity:
    """lmw's ``apple/capacity`` readings (UnifiedReadings) back into a
    UnifiedCapacity."""
    return UnifiedCapacity(**_exact_fields(UnifiedCapacity, raw))
