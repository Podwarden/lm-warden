"""``GET /api/kv/metrics``: the KV store's numbers in the Prometheus text format (admin only).

The same figures as ``/api/kv/live`` and ``/api/kv/usage``, for an operator who already runs
Prometheus and Grafana. It reads the daemon's cached ``stats`` (``app.kv.usage.fetch_stats``,
5 s), so scraping it costs no more than the page does; it never asks the daemon for more.

Cardinality is bounded by construction. Every label value is one of a fixed list written in
this file (tier, outcome, operation, state, codec); nothing is a session, a block key, a model,
a namespace or a tenant, however many of those exist, and an unknown name from a newer daemon
is dropped. A counter is a counter of the daemon since it started (``lmw_kv_daemon_start_time
_seconds`` says when): Prometheus handles the reset to 0 when the daemon restarts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from app.kv import warm

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

#: ``stats.timings.ops`` names that get a label; any other is counted as ``other``.
OPS = (
    "hello", "register_ns", "lookup", "lookup_many", "begin_save", "begin_saves", "commit_save",
    "commit_saves", "abort_save", "abort_saves", "begin_load", "end_load", "record_hits",
    "pop_hits", "stats", "release_owner", "retire_scopes", "set_policy", "top_reused",
    "reclaim_nvme", "calib_sample", "record_decision", "prefetch", "pin", "note_session",
    "record_shadow",
)  # fmt: skip
#: ``stats.losses`` keys that get a label.
LOSSES = (
    "evicted_not_durable", "save_refused_noslot", "save_refused_fair", "reclaim_cascade_dropped",
    "write_requeued", "parent_refused",
)  # fmt: skip
PIN_EVENTS = (
    "requests", "pinned_blocks", "extended", "released", "expired", "refused_global",
    "refused_tenant", "refused_off", "stale",
)  # fmt: skip
PREFETCH = ("queued", "promoted", "already_ram", "refused_no_room", "failed")
ENGINE_STATES = ("on", "unavailable", "reattaching", "off_until_reload")
CODECS = ("none", "zstd")  # any other name is reported as "other"


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, int | float) and v == v and abs(v) != float("inf"):
        return float(v)
    return None


class Exposition:
    """Builds the text: a family's HELP and TYPE once, then its samples."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._seen: set[str] = set()

    def add(
        self,
        name: str,
        kind: str,
        help_: str,
        samples: Iterable[tuple[Mapping[str, str], Any]],
    ) -> None:
        rows: list[tuple[Mapping[str, str], float]] = []
        for lab, v in samples:
            n = _num(v)
            if n is not None:
                rows.append((lab, n))
        if not rows:
            return
        if name not in self._seen:
            self._seen.add(name)
            self._lines.append(f"# HELP {name} {help_}")
            self._lines.append(f"# TYPE {name} {kind}")
        for lab, v in rows:
            if lab:
                body = ",".join(f'{k}="{_esc(str(x))}"' for k, x in lab.items())
                self._lines.append(f"{name}{{{body}}} {_fmt(v)}")
            else:
                self._lines.append(f"{name} {_fmt(v)}")

    def text(self) -> str:
        return "\n".join(self._lines) + "\n"


def _fmt(v: float) -> str:
    return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)


def _m(d: Any) -> Mapping[str, Any]:
    return d if isinstance(d, Mapping) else {}


def render(
    stats: Mapping[str, Any] | None,
    *,
    engines: Mapping[str, Any] | None = None,
    warm_counts: Mapping[str, int] | None = None,
) -> str:
    """The exposition for one ``stats`` reply (None: the daemon does not answer), the engines'
    tier states (``supervisor.kv_tiers()``) and the api's own keep-warm counts."""
    x = Exposition()
    x.add("lmw_kv_up", "gauge", "1 when the KV store daemon answered, else 0.",
          [({}, 1 if stats is not None else 0)])  # fmt: skip
    states = [str(_m(v).get("state")) for v in _m(engines).values()]
    x.add(
        "lmw_kv_engines", "gauge", "Engines with a KV tier, by the state of their connection.",
        [({"state": s}, states.count(s)) for s in ENGINE_STATES],
    )  # fmt: skip
    if stats is None:
        return x.text()
    st = _m(stats)
    x.add("lmw_kv_daemon_start_time_seconds", "gauge", "When the daemon started (unix time).",
          [({}, st.get("started_at"))])  # fmt: skip
    x.add("lmw_kv_policy_info", "gauge", "The eviction policy in force (value 1).",
          [({"policy": str(st.get("policy")) if st.get("policy") in ("lru", "fair") else "other"}, 1)])  # fmt: skip
    # tiers
    x.add("lmw_kv_tier_capacity_bytes", "gauge", "Capacity of each tier.",
          [({"tier": "ram"}, st.get("ram_bytes")),
           ({"tier": "nvme"}, st.get("nvme_cap_effective_bytes") if st.get("nvme_enabled") else 0)])  # fmt: skip
    x.add("lmw_kv_tier_used_bytes", "gauge", "Bytes in use in each tier.",
          [({"tier": "ram"}, st.get("ram_used")), ({"tier": "nvme"}, st.get("nvme_used"))])  # fmt: skip
    dead = _m(st.get("dead_bytes"))
    x.add("lmw_kv_tier_dead_bytes", "gauge", "Bytes of blocks that no model can use any more.",
          [({"tier": "ram"}, dead.get("ram")), ({"tier": "nvme"}, dead.get("nvme"))])  # fmt: skip
    x.add("lmw_kv_blocks", "gauge", "Blocks stored (RAM-only plus NVMe).", [({}, st.get("blocks"))])
    x.add("lmw_kv_evictions_total", "counter", "Blocks evicted, by tier.",
          [({"tier": "ram"}, st.get("evictions")), ({"tier": "nvme"}, st.get("nvme_evictions"))])  # fmt: skip
    nv = _m(st.get("reuse"))
    x.add("lmw_kv_nvme_bytes_total", "counter", "Bytes written to and read from the disk tier.",
          [({"direction": "written"}, nv.get("nvme_bytes_written")),
           ({"direction": "read"}, nv.get("nvme_bytes_read"))])  # fmt: skip
    # hits and misses by tier
    lk = _m(st.get("lookups"))
    found = sum(_num(lk.get(k)) or 0 for k in ("blocks_ram", "blocks_nvme", "blocks_untiered"))
    asked = _num(lk.get("blocks_asked"))
    x.add("lmw_kv_lookup_queries_total", "counter",
          "Lookup queries (one namespace, one key list; includes the connector's one-key probes).",
          [({"result": "hit"}, lk.get("queries_hit")),
           ({"result": "miss"}, (_num(lk.get("queries")) or 0) - (_num(lk.get("queries_hit")) or 0)
            if lk else None)])  # fmt: skip
    x.add("lmw_kv_lookup_blocks_total", "counter", "Blocks asked for in lookups, by what was found.",
          [({"result": "ram_hit"}, lk.get("blocks_ram")),
           ({"result": "nvme_hit"}, lk.get("blocks_nvme")),
           ({"result": "untiered_hit"}, lk.get("blocks_untiered")),
           ({"result": "miss"}, max(asked - found, 0) if asked is not None else None)])  # fmt: skip
    cal = _m(st.get("calibration"))
    loaded, skipped = _m(cal.get("loaded")), _m(cal.get("skipped"))
    x.add("lmw_kv_loaded_tokens_total", "counter",
          "Prompt tokens the engines loaded from the store, by the tier they came from.",
          [({"tier": "ram"}, loaded.get("ram_tokens")), ({"tier": "nvme"}, loaded.get("nvme_tokens"))])  # fmt: skip
    x.add("lmw_kv_load_decisions_total", "counter", "Load-or-recompute decisions that loaded.",
          [({}, loaded.get("decisions"))])  # fmt: skip
    x.add("lmw_kv_skipped_load_tokens_total", "counter",
          "Stored tokens not loaded because recomputing was cheaper, by tier.",
          [({"tier": t}, _m(skipped.get(t)).get("tokens")) for t in ("ram", "nvme")])  # fmt: skip
    x.add("lmw_kv_skipped_loads_total", "counter", "Decisions that skipped a load, by tier.",
          [({"tier": t}, _m(skipped.get(t)).get("decisions")) for t in ("ram", "nvme")])  # fmt: skip
    # loads and saves, from the operation counts
    ops = _m(_m(st.get("timings")).get("ops"))
    counts: dict[str, float] = dict.fromkeys(OPS, 0.0)
    other = 0.0
    for name, row in ops.items():
        c = _num(_m(row).get("count")) or 0.0
        if name in counts:
            counts[name] += c
        else:
            other += c
    x.add("lmw_kv_ops_total", "counter",
          "Daemon operations served (loads are begin_load, saves are begin_save and begin_saves).",
          [({"op": o}, c) for o, c in counts.items()] + [({"op": "other"}, other)])  # fmt: skip
    # watermarks, prefetch, losses
    wm = _m(st.get("watermark"))
    x.add("lmw_kv_watermark_passes_total", "counter", "Background eviction passes, by tier.",
          [({"tier": "ram"}, wm.get("ram_passes")), ({"tier": "nvme"}, wm.get("nvme_passes"))])  # fmt: skip
    x.add(
        "lmw_kv_watermark_evicted_blocks_total",
        "counter",
        "Blocks the RAM watermark passes evicted.",
        [({}, wm.get("ram_evicted"))],
    )
    x.add(
        "lmw_kv_watermark_freed_bytes_total",
        "counter",
        "Disk bytes the NVMe watermark passes freed.",
        [({}, wm.get("nvme_freed_bytes"))],
    )
    pf = _m(st.get("prefetch"))
    x.add("lmw_kv_prefetch_total", "counter", "Disk-to-RAM promotions ahead of a load, by result.",
          [({"result": r}, pf.get(r)) for r in PREFETCH])  # fmt: skip
    losses = _m(st.get("losses"))
    x.add("lmw_kv_losses_total", "counter", "Blocks lost or refused under pressure, by kind.",
          [({"kind": k}, losses.get(k) if k in losses else st.get(k)) for k in LOSSES])  # fmt: skip
    # keep-warm pins
    pins = _m(st.get("pins"))
    x.add("lmw_kv_pinned_bytes", "gauge", "Bytes pinned (kept warm), by tier.",
          [({"tier": "ram"}, pins.get("ram_bytes")), ({"tier": "nvme"}, pins.get("nvme_bytes"))])  # fmt: skip
    x.add("lmw_kv_pinned_blocks", "gauge", "Blocks pinned (kept warm), by tier.",
          [({"tier": "ram"}, pins.get("ram_blocks")), ({"tier": "nvme"}, pins.get("nvme_blocks"))])  # fmt: skip
    x.add("lmw_kv_pin_limit_bytes", "gauge", "The most all pins may hold, by tier.",
          [({"tier": "ram"}, pins.get("ram_limit_bytes")), ({"tier": "nvme"}, pins.get("nvme_limit_bytes"))])  # fmt: skip
    x.add("lmw_kv_pin_events_total", "counter", "Keep-warm pin events in the store.",
          [({"event": e}, pins.get(e)) for e in PIN_EVENTS])  # fmt: skip
    wc = warm_counts if warm_counts is not None else warm.COUNTS
    x.add("lmw_kv_warm_requests_total", "counter", "Keep-warm requests the api made, by outcome.",
          [({"result": r}, wc.get(r)) for r in ("requests", "unknown_session", "refused", "errors", "auto_requests")])  # fmt: skip
    # compression
    cp = _m(st.get("compress"))
    codec = str(cp.get("codec"))
    label = codec if codec in CODECS else "other"
    x.add("lmw_kv_compress_raw_bytes_total", "counter", "Record bytes before the disk codec.",
          [({"codec": label}, cp.get("raw_record_bytes"))])  # fmt: skip
    x.add("lmw_kv_compress_stored_bytes_total", "counter", "Record bytes after the disk codec.",
          [({"codec": label}, cp.get("stored_record_bytes"))])  # fmt: skip
    raw, stored = _num(cp.get("raw_record_bytes")), _num(cp.get("stored_record_bytes"))
    x.add("lmw_kv_compress_ratio", "gauge", "Raw over stored record bytes (1 = no gain).",
          [({"codec": label}, raw / stored if raw and stored else None)])  # fmt: skip
    # the shadow measurement of per-chunk window storage
    sh = _m(st.get("shadow"))
    x.add("lmw_kv_shadow_tokens_total", "counter",
          "Per-chunk window storage estimate (see docs/operating.md): tokens matched, tokens that "
          "would have matched, and the difference.",
          [({"kind": "matched"}, sh.get("matched_tokens")),
           ({"kind": "hypothetical"}, sh.get("hypothetical_tokens")),
           ({"kind": "missed"}, sh.get("resumable_tokens_missed"))])  # fmt: skip
    x.add("lmw_kv_shadow_lookups_total", "counter", "Window-model lookups the estimate covers.",
          [({"result": "all"}, sh.get("lookups")), ({"result": "missed"}, sh.get("lookups_missed"))])  # fmt: skip
    # the engines' reattach activity is in lmw_kv_engines{state="reattaching"}
    return x.text()
