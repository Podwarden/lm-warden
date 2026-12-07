"""``GET /api/kv/live``: what the KV Cache Store page draws (admin only).

One call every 2 s from the page, so it is bounded: the store's ``stats`` reply is the
cached one of ``app.kv.usage`` (5 s), the engine's ``/metrics`` is the shared TTL scrape
of the live stats stream, the in-flight requests come from the in-memory registry, and the
finished requests are one indexed range read of ``request_history`` by rowid, at most
``MAX_EVENTS`` rows, after a cursor.

Exact: the tier sizes and usage, the per-key usage, and every request's tier counts as
recorded. Not known (null, never invented): the engine's pool when no engine answers, the
pool's bytes when the engine log has no ``Available KV cache memory`` line, the store's
reuse counters that the daemon only keeps for positions stored now, and a request's tiers
when the row has none (``served_known`` False on the event).

Privacy: no prompt text, no raw session key. A session is the lookup ref the Prompt Lens
session pages use (``s_<ref>``), or ``req:<first 8 of the request id>`` without one.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import aiosqlite
from pydantic import BaseModel

from app.db.database import open_db
from app.db.repos.models import ModelRepo
from app.db.repos.tokens import TokenRepo
from app.kv import usage
from app.runtime.kv_store import KV_TIERS

#: Finished requests in one answer.
MAX_EVENTS = 200
#: With no cursor, the first answer carries the requests that ended in this many seconds.
FIRST_WINDOW_S = 120.0
#: The engine log is read from its start, up to this many bytes, once per engine run.
LOG_HEAD_BYTES = 8 * 1024 * 1024
#: How old an engine scrape may be before the page's call asks again (shared cache TTL).
_GIB = 1 << 30

_KV_MEM_RE = re.compile(r"Available KV cache memory:\s*([0-9]+(?:\.[0-9]+)?)\s*GiB")
# The engine's own pool size. cache_config_info's num_gpu_blocks x block_size undercounts a
# hybrid model whose groups use different block sizes (Inkling on vLLM 0.34: 51,328 against
# the engine's 315,645 tokens), so this line wins when the log has it.
_KV_TOK_RE = re.compile(r"GPU KV cache size:\s*([0-9][0-9,]*)\s*tokens")


# ---- response models (the contract with the page) -----------------------------------------


class LiveCapacity(BaseModel):
    gpu_kv_tokens: int | None
    gpu_kv_bytes: int | None
    gpus: int
    max_running: int | None
    ram_bytes: int
    disk_bytes: int
    bytes_per_token: int | None
    #: What one token costs in the STORE (RAM or disk), measured from the daemon: its bytes over
    #: the positions it charges, times the tokens per position. Smaller than the GPU figure (window
    #: groups are trimmed to the last window per prompt). None: the daemon cannot say yet.
    store_bytes_per_token: int | None = None
    model: str | None
    store: str


class LiveTier(BaseModel):
    used: int | None
    dead: int | None


class LiveKey(BaseModel):
    token_id: str
    name: str
    ram: int
    disk: int


class LiveTiers(BaseModel):
    gpu_used_tokens: int | None
    ram: LiveTier
    disk: LiveTier
    by_key: list[LiveKey]


class LiveCounters(BaseModel):
    saved_positions: int | None
    ram_evictions: int | None
    disk_bytes_written: int | None
    disk_bytes_read: int | None
    reloads: int | None
    ram_reloads: int | None
    disk_reloads: int | None


class LiveRunning(BaseModel):
    request_id: str
    session: str
    key: str | None
    token_id: str | None
    phase: str
    prompt_tokens: int
    started: float


class LiveServed(BaseModel):
    gpu: int
    ram: int
    disk: int
    computed: int


class LiveEvent(BaseModel):
    request_id: str
    session: str
    key: str | None
    token_id: str | None
    model: str | None
    started: float
    first_token: float | None
    ended: float
    prompt_tokens: int
    served: LiveServed
    served_known: bool
    completion_tokens: int | None


class LiveBackfill(LiveEvent):
    """A finished request from before the page opened (a first call only): for the Requests card and the source mix, never replayed."""

    backfill: bool = True


class LiveRecent(BaseModel):
    """One session's last finished request, for the page's first picture: sessions the engine
    probably still holds idle in its prefix cache, which no event after the page opened tells."""

    session: str
    key: str | None
    token_id: str | None
    ended: float
    #: Prompt plus completion of that request: how many tokens the session's prefix was.
    context: int
    prompt_tokens: int
    completion_tokens: int | None
    served: LiveServed
    served_known: bool


class KvLive(BaseModel):
    now: float
    cursor: str
    capacity: LiveCapacity
    tiers: LiveTiers
    counters: LiveCounters
    running: list[LiveRunning]
    events: list[LiveEvent]
    #: Only on a first call (no cursor): sessions active in the last hour, newest first, at most RECENT_MAX.
    recent: list[LiveRecent] = []
    #: When the engine process started (sessions that ended before it are not in VRAM); None when unknown.
    engine_started: float | None = None
    #: The store's load-or-recompute calibration (daemon minor 6): per line (``ram``, ``nvme``
    #: load; ``compute`` prefill) the fit ``a + b * tokens`` in seconds, its sample counts and the
    #: token count above which loading beats recomputing; the loads skipped, by tier; the last
    #: decisions. None when the store is off or the daemon is older than minor 6.
    calibration: dict[str, Any] | None = None
    #: The daemon's own timings (``stats.timings``: per op the queue / lock-wait / lock-held /
    #: run percentiles, queue depths, slots free, the last slow ops). For operators finding a
    #: stall; the page does not show it yet. None when the daemon has none (older than this).
    daemon: dict[str, Any] | None = None
    #: The shadow measurement of per-chunk window storage (daemon minor 8, ``stats.shadow``):
    #: ``matched_tokens`` the lookups of window-group models matched past the GPU's own prefix,
    #: ``hypothetical_tokens`` they would have matched had window groups been stored at every
    #: ``chunk_tokens`` boundary, and ``resumable_tokens_missed`` the difference. An estimate
    #: (see ``docs/operating.md``). None when the store is off or the daemon is older.
    shadow: dict[str, Any] | None = None
    #: Only on a first call: the newest ``BACKFILL_MAX`` finished requests of the last 24 h that ``events`` does not already hold.
    backfill: list[LiveBackfill] = []


# ---- cursor -------------------------------------------------------------------------------


def parse_cursor(after: str | None) -> int | None:
    """The rowid in ``"<unix time>:<rowid>"``; None for no cursor or a bad one (the call
    then answers like a first call, it never fails on a stale cursor)."""
    if not after:
        return None
    _, sep, tail = after.rpartition(":")
    if not sep or not tail.isdigit() or len(tail) > 18:
        return None
    return int(tail)


def make_cursor(now: float, rowid: int) -> str:
    return f"{now:.3f}:{rowid}"


# ---- finished requests --------------------------------------------------------------------

_EVENT_COLS = (
    "rowid, id, kvsig_sess_ref, token_id, token_name, model, finished_at, duration_s, ttft_s, "
    "prompt_tokens, completion_tokens, served_gpu_tokens, served_ram_tokens, served_nvme_tokens, cached_tokens"
)


def session_of(sess_ref: str | None, request_id: str) -> str:
    return sess_ref if sess_ref else "req:" + request_id[:8]


def served_of(
    prompt: int, gpu: int | None, ram: int | None, nvme: int | None
) -> tuple[LiveServed, bool]:
    """The tiers of one request. Any of the three recorded: the missing ones count as 0 and the
    split is known (a row where the store loaded from disk but the engine reported no cached figure is
    still a disk load); all as recorded, clamped so they never pass the prompt, the rest computed.
    None of the three recorded: all computed, ``served_known`` False."""
    if gpu is None and ram is None and nvme is None:
        return LiveServed(gpu=0, ram=0, disk=0, computed=max(prompt, 0)), False
    g, r, d = max(gpu or 0, 0), max(ram or 0, 0), max(nvme or 0, 0)
    total = g + r + d
    if total > prompt:  # a recorded count never exceeds the prompt: scale nothing, cut the tail
        d = max(min(d, prompt - g - r), 0)
        r = max(min(r, prompt - g), 0)
        g = min(g, max(prompt, 0))
    return LiveServed(gpu=g, ram=r, disk=d, computed=max(prompt - g - r - d, 0)), True


def _event(row: Any) -> LiveEvent:
    (_rowid, rid, ref, token_id, token_name, model, finished, dur, ttft) = row[:9]
    prompt = int(row[9] or 0)
    comp = row[10]
    served, known = served_of(prompt, row[11] if row[11] is not None else row[14], row[12], row[13])
    ended = float(finished)
    started = ended - float(dur or 0.0)
    return LiveEvent(
        request_id=rid,
        session=session_of(ref, rid),
        key=token_name,
        token_id=token_id,
        model=model,
        started=round(started, 3),
        first_token=round(started + float(ttft), 3) if ttft is not None else None,
        ended=round(ended, 3),
        prompt_tokens=prompt,
        served=served,
        served_known=known,
        completion_tokens=int(comp) if comp is not None else None,
    )


async def fetch_events(
    db: aiosqlite.Connection, after_rowid: int | None, now: float
) -> tuple[list[LiveEvent], int]:
    """Finished requests after ``after_rowid`` (oldest first, at most ``MAX_EVENTS``) and
    the rowid to continue from. With no cursor: the last ``FIRST_WINDOW_S`` seconds, the
    newest ``MAX_EVENTS`` of them. A full page continues from its last row, so a busy
    store is read in steps and nothing is skipped."""
    cur = await db.execute("SELECT COALESCE(MAX(rowid), 0) FROM request_history")
    top = int((await cur.fetchone() or (0,))[0])
    if after_rowid is not None and after_rowid > top:
        after_rowid = None  # a cursor from before the table was pruned or rebuilt
    if after_rowid is None:
        cur = await db.execute(
            f"SELECT {_EVENT_COLS} FROM request_history WHERE finished_at >= ? "
            "ORDER BY rowid DESC LIMIT ?",
            (now - FIRST_WINDOW_S, MAX_EVENTS),
        )
        rows = list(await cur.fetchall())[::-1]
        nxt = int(rows[-1][0]) if rows else top
    else:
        cur = await db.execute(
            f"SELECT {_EVENT_COLS} FROM request_history WHERE rowid > ? ORDER BY rowid LIMIT ?",
            (after_rowid, MAX_EVENTS),
        )
        rows = list(await cur.fetchall())
        nxt = int(rows[-1][0]) if rows else after_rowid
    return [_event(r) for r in rows], nxt


#: A first call also carries the newest finished requests of this many seconds back (at most ``BACKFILL_MAX``).
BACKFILL_WINDOW_S = 24 * 3600.0
BACKFILL_MAX = 20


async def fetch_backfill(
    db: aiosqlite.Connection, now: float, skip: set[str]
) -> list[LiveBackfill]:
    """The last finished requests (newest first) not already in ``events``: for a quiet server's first picture."""
    cur = await db.execute(
        f"SELECT {_EVENT_COLS} FROM request_history WHERE finished_at >= ? ORDER BY finished_at DESC LIMIT ?",
        (now - BACKFILL_WINDOW_S, BACKFILL_MAX + len(skip)),
    )
    out: list[LiveBackfill] = []
    for row in await cur.fetchall():
        ev = _event(row)
        if ev.request_id in skip:
            continue
        out.append(LiveBackfill(**ev.model_dump()))
        if len(out) >= BACKFILL_MAX:
            break
    return out


#: Sessions older than this are not offered as probably still in VRAM.
RECENT_WINDOW_S = 3600.0
RECENT_MAX = 50


async def fetch_recent(
    db: aiosqlite.Connection, now: float, model_id: str | None
) -> list[LiveRecent]:
    """The newest finished request of each session active in the last hour (at most ``RECENT_MAX``),
    newest first. One indexed read of ``request_history`` (``finished_at``); rows without a session
    reference are single requests, not sessions, and are left out."""
    sql = (
        f"SELECT {_EVENT_COLS} FROM request_history WHERE finished_at >= ? AND kvsig_sess_ref IS NOT NULL"
        + (" AND model_id = ?" if model_id else "")
        + " ORDER BY finished_at DESC LIMIT ?"
    )
    args: list[Any] = [now - RECENT_WINDOW_S]
    if model_id:
        args.append(model_id)
    args.append(RECENT_MAX * 8)
    cur = await db.execute(sql, args)
    out: dict[str, LiveRecent] = {}
    for row in await cur.fetchall():
        ev = _event(row)
        if ev.session in out:
            continue
        out[ev.session] = LiveRecent(
            session=ev.session,
            key=ev.key,
            token_id=ev.token_id,
            ended=ev.ended,
            context=ev.prompt_tokens + (ev.completion_tokens or 0),
            prompt_tokens=ev.prompt_tokens,
            completion_tokens=ev.completion_tokens,
            served=ev.served,
            served_known=ev.served_known,
        )
        if len(out) >= RECENT_MAX:
            break
    return list(out.values())


async def engine_started_at(db_path: Path, model_id: str) -> float | None:
    """When the loaded model's engine process started (``model_runtime.started_at``); None if unknown."""
    from datetime import UTC, datetime

    from app.db.repos.runtime import RuntimeRepo

    try:
        async with open_db(db_path) as db:
            row = await RuntimeRepo(db).get(model_id)
        if row is None or not row.started_at:
            return None
        d = datetime.fromisoformat(row.started_at)
        return round((d if d.tzinfo else d.replace(tzinfo=UTC)).timestamp(), 3)
    except Exception:  # noqa: BLE001 -- unknown, not an error for the page
        return None


# ---- running requests ---------------------------------------------------------------------

#: Registry phases that mean the request is not in the engine yet.
_NOT_IN_ENGINE = frozenset({"queued", "waiting"})


def running_of(registry: Any, now: float) -> list[LiveRunning]:
    """The requests the engine holds now, oldest first. A request waiting at the warden's
    own gate is not in a slot."""
    if registry is None:
        return []
    mono = time.monotonic()
    out: list[LiveRunning] = []
    for r in registry.snapshot():
        if r.phase in _NOT_IN_ENGINE:
            continue
        decode = r.phase != "prefill" and (
            r.phase != "running_no_stream" or r.first_token_monotonic is not None
        )
        out.append(
            LiveRunning(
                request_id=r.id,
                session=session_of(getattr(r, "kvsig_sess_ref", None), r.id),
                key=r.token_name,
                token_id=r.token_id,
                phase="decode" if decode else "prefill",
                prompt_tokens=int(r.prompt_tokens or 0),
                started=round(now - (mono - r.started_monotonic), 3),
            )
        )
    out.sort(key=lambda e: (e.started, e.request_id))
    return out


# ---- the loaded model and its engine ------------------------------------------------------


class Engine:
    """What the page needs of the loaded model: its row, and the engine's pool."""

    def __init__(self) -> None:
        self.model: Any = None
        self.kv_tokens: int | None = None
        self.kv_used_perc: float | None = None
        self.kv_bytes: int | None = None
        self.max_running: int | None = None
        #: ``--block-size`` of the launch, a fallback when the daemon does not report block sizes.
        self.block_size: int | None = None


def _kv_gib_from_log(path: Path) -> float | None:
    """``Available KV cache memory: X GiB`` (per GPU) from the head of an engine log; the
    last one in the head, None when there is none."""
    try:
        with path.open("rb") as fh:
            head = fh.read(LOG_HEAD_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    hits = _KV_MEM_RE.findall(head)
    if not hits:
        return None
    v = float(hits[-1])
    return v if v > 0 else None


def _kv_tokens_from_log(path: Path) -> int | None:
    """``GPU KV cache size: N tokens`` from the head of an engine log; the last one in the
    head, None when there is none."""
    try:
        with path.open("rb") as fh:
            head = fh.read(LOG_HEAD_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    hits = _KV_TOK_RE.findall(head)
    if not hits:
        return None
    v = int(hits[-1].replace(",", ""))
    return v if v > 0 else None


async def _pool_tokens(state: Any, model: Any, epoch: str) -> int | None:
    """The engine's pool in tokens from its log, read once per engine run."""
    cache: dict[str, tuple[str, int | None]] | None = getattr(state, "kv_live_tokens", None)
    if cache is None:
        cache = {}
        try:
            state.kv_live_tokens = cache
        except AttributeError:
            pass
    hit = cache.get(model.id)
    if hit is not None and hit[0] == epoch:
        return hit[1]
    data_dir = getattr(getattr(state, "settings", None), "data_dir", None)
    value = (
        await asyncio.to_thread(_kv_tokens_from_log, Path(data_dir) / "logs" / f"{model.id}.log")
        if data_dir
        else None
    )
    if value is not None:  # a missing line is retried: the log may not have it yet
        cache[model.id] = (epoch, value)
    return value


async def _pool_bytes(state: Any, model: Any, epoch: str) -> int | None:
    """The pool's bytes over every GPU: the engine log's per-GPU figure times the GPUs.
    Read once per engine run."""
    cache: dict[str, tuple[str, int | None]] | None = getattr(state, "kv_live_bytes", None)
    if cache is None:
        cache = {}
        try:
            state.kv_live_bytes = cache
        except AttributeError:
            pass
    hit = cache.get(model.id)
    if hit is not None and hit[0] == epoch:
        return hit[1]
    data_dir = getattr(getattr(state, "settings", None), "data_dir", None)
    gib = (
        await asyncio.to_thread(_kv_gib_from_log, Path(data_dir) / "logs" / f"{model.id}.log")
        if data_dir
        else None
    )
    ranks = max(int(model.tensor_parallel_size or 1), 1) * max(
        int(getattr(model, "data_parallel_size", 1) or 1), 1
    )
    value = int(gib * _GIB * ranks) if gib is not None else None
    if value is not None:  # a missing line is retried: the log may not have it yet
        cache[model.id] = (epoch, value)
    return value


def _max_running(state: Any, model: Any) -> int | None:
    """The most requests the engine runs at once: ``--max-num-seqs`` of the launched
    variant (or the row) times the data-parallel ranks, as the proxy's admission gate reads
    it. Null when no flag says: the engine's own default is not assumed."""
    from app.proxy.scheduler import _flag_value
    from app.runtime.variants import running_variant

    args: list[str] = []
    seqs: Any = None
    try:
        desc = running_variant(state, model).descriptor
        seqs = desc.get("max_num_seqs")
        raw = desc.get("extra_args")
        args = [str(a) for a in raw] if isinstance(raw, list) else []
    except Exception:  # noqa: BLE001 -- no variant: the row
        pass
    if not args:
        args = [str(a) for a in (getattr(model, "extra_args", None) or [])]
    n = seqs if isinstance(seqs, int) and not isinstance(seqs, bool) and seqs > 0 else None
    if n is None:
        n = _flag_value(args, "max-num-seqs")
    if n is None:
        return None
    ranks = max(
        int(getattr(model, "data_parallel_size", 1) or 1),
        _flag_value(args, "data-parallel-size") or 1,
    )
    return int(n) * ranks


def _block_size_flag(state: Any, model: Any) -> int | None:
    """``--block-size`` of the launched variant (or the row); None when no flag says."""
    from app.proxy.scheduler import _flag_value
    from app.runtime.variants import running_variant

    args: list[str] = []
    try:
        raw = running_variant(state, model).descriptor.get("extra_args")
        args = [str(a) for a in raw] if isinstance(raw, list) else []
    except Exception:  # noqa: BLE001 -- no variant: the row
        pass
    if not args:
        args = [str(a) for a in (getattr(model, "extra_args", None) or [])]
    n = _flag_value(args, "block-size")
    return int(n) if isinstance(n, int) and n > 0 else None


async def load_engine(request_state: Any, db_path: Path) -> Engine:
    """The loaded model (one with the store on first, then by name) and its engine's
    reading. Never raises: whatever cannot be read stays None."""
    out = Engine()
    try:
        from app.stats import live_engine

        rows = await live_engine._loaded_models(db_path)  # noqa: SLF001 -- same 'loaded' rule
        if not rows:
            return out
        async with open_db(db_path) as db:
            models = [m for m in [await ModelRepo(db).get(r[0]) for r in rows] if m is not None]
        if not models:
            return out
        models.sort(key=lambda m: (m.kv_store not in KV_TIERS, m.served_model_name))
        out.model = model = models[0]
    except Exception:  # noqa: BLE001 -- the page still draws the store
        return out
    try:
        out.max_running = _max_running(request_state, model)
        out.block_size = _block_size_flag(request_state, model)
    except Exception:  # noqa: BLE001
        pass
    # The engine's figures (metrics scrape, log read) can take a while the first time after a start. The page must not wait for
    # them: past the budget the answer goes out with those figures null and the read goes on in the background, warming the
    # caches for the next poll.
    task = asyncio.ensure_future(_read_engine(request_state, model, out))
    task.add_done_callback(_quiet)
    done, _pending = await asyncio.wait({task}, timeout=READ_BUDGET_S)
    if not done:
        _BACKGROUND.add(task)
        task.add_done_callback(_BACKGROUND.discard)
    return out


#: How long one answer waits for the engine's figures before it goes out without them.
READ_BUDGET_S = 0.4
_BACKGROUND: set[asyncio.Future[None]] = set()


def _quiet(task: asyncio.Future[None]) -> None:
    """A finished read is never an error for the page: whatever it could not read stays None."""
    if not task.cancelled():
        task.exception()


async def _read_engine(state: Any, model: Any, out: Engine) -> None:
    from app.proxy.routes_dp import engine_epoch
    from app.runtime.backends import registry
    from app.stats import live_engine

    sup = getattr(state, "supervisor", None)
    if sup is None:
        return
    port = sup.get_port(model.id)
    if port is None:
        return
    backend = registry.get(getattr(model, "backend", None))
    if backend.capabilities.metrics_path is None:
        return
    cache = getattr(state, "stats_live_cache", None)
    if cache is None:
        cache = live_engine._MetricsCache()  # noqa: SLF001
        state.stats_live_cache = cache
    host = sup.get_host(model.id) or "127.0.0.1"
    res = await cache.get(model.id, host, port, backend)
    r = res.metrics
    if r is None:
        return
    if r.kv_tokens_total is not None:
        out.kv_tokens = int(round(r.kv_tokens_total))
    log_tokens = await _pool_tokens(state, model, engine_epoch(state, model))
    if log_tokens:
        out.kv_tokens = log_tokens
    out.kv_used_perc = r.kv_cache_usage_perc
    if out.kv_tokens:
        out.kv_bytes = await _pool_bytes(state, model, engine_epoch(state, model))


# ---- store --------------------------------------------------------------------------------


def _store_mode(model: Any) -> str:
    mode = getattr(model, "kv_store", "off") if model is not None else "off"
    return mode if mode in KV_TIERS else "off"


def _by_key(stats_usage: Mapping[str, Any]) -> list[LiveKey]:
    """Each key's bytes per tier, summed over the models, biggest first."""
    acc: dict[tuple[str, str], list[int]] = {}
    for m in stats_usage.get("models") or []:
        for t in m.get("tenants") or []:
            cell = acc.setdefault((t["token_id"], t["name"]), [0, 0])
            cell[0] += t["used"]["ram"]
            cell[1] += t["used"]["nvme"]
    rows = [LiveKey(token_id=k[0], name=k[1], ram=v[0], disk=v[1]) for k, v in acc.items()]
    rows.sort(key=lambda e: (-(e.ram + e.disk), e.token_id))
    return [r for r in rows if r.ram or r.disk]


def _counters(stats: Mapping[str, Any]) -> LiveCounters:
    """The daemon's monotonic counters since it started. The reload and saved-position
    counts it keeps are of positions stored now: they fall when a position is evicted, so
    the page cannot diff them and they are null."""
    reuse = stats.get("reuse")
    reuse = reuse if isinstance(reuse, Mapping) else None
    return LiveCounters(
        saved_positions=None,
        ram_evictions=usage._int(stats.get("evictions")) if "evictions" in stats else None,  # noqa: SLF001
        disk_bytes_written=usage._int(reuse.get("nvme_bytes_written")) if reuse else None,  # noqa: SLF001
        disk_bytes_read=usage._int(reuse.get("nvme_bytes_read")) if reuse else None,  # noqa: SLF001
        reloads=None,
        ram_reloads=None,
        disk_reloads=None,
    )


def _daemon(stats: Mapping[str, Any] | None) -> dict[str, Any] | None:
    raw = stats.get("timings") if stats is not None else None
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {"timings": dict(raw)}
    rec = stats.get("reclaim") if stats is not None else None
    if isinstance(rec, Mapping):  # why the NVMe reclaimed what it did (fair policy)
        out["reclaim"] = dict(rec)
    for name in ("losses", "journal"):  # blocks lost or refused (see the store), the journal
        sat = stats.get(name) if stats is not None else None
        if isinstance(sat, Mapping):
            out[name] = dict(sat)
    return out


def _shadow(stats: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The daemon's ``stats.shadow`` as plain numbers; None when it has none."""
    raw = stats.get("shadow") if stats is not None else None
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for k in (
        "lookups",
        "lookups_missed",
        "matched_tokens",
        "hypothetical_tokens",
        "resumable_tokens_missed",
        "chunk_tokens",
    ):
        v = raw.get(k)
        out[k] = v if isinstance(v, int) and not isinstance(v, bool) else 0
    out["feature_on"] = bool(raw.get("feature_on"))
    return out


def _calibration(stats: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The daemon's ``stats.calibration``, shaped for the page; None when it has none."""
    raw = stats.get("calibration") if stats is not None else None
    if not isinstance(raw, Mapping) or not isinstance(raw.get("tiers"), Mapping):
        return None
    tiers = {}
    for kind, row in raw["tiers"].items():
        if not isinstance(row, Mapping):
            continue
        tiers[str(kind)] = {
            "a_s": row.get("a"),
            "b_s_per_token": row.get("b"),
            "tokens_per_s": round(1 / row["b"]) if row.get("b") else None,
            "samples": row.get("samples"),
            "samples_total": row.get("samples_total"),
            "fitted": bool(row.get("fitted")),
            "break_even_tokens": row.get("break_even_tokens"),
        }
    recent = raw.get("recent")
    return {
        "tiers": tiers,
        "skipped": raw.get("skipped") if isinstance(raw.get("skipped"), Mapping) else {},
        "loaded": raw.get("loaded") if isinstance(raw.get("loaded"), Mapping) else {},
        "recent": list(recent)[-20:] if isinstance(recent, list) else [],
        "persisted": bool(raw.get("persisted")),
    }


#: A store figure needs at least this many positions behind it, or one odd prompt skews it.
_MIN_POSITIONS = 4


def _store_bytes_per_token(
    stats: Mapping[str, Any], fallback_block: int | None = None
) -> int | None:
    """Bytes the store keeps per token, from what the daemon actually stores: per model and tier, the
    tier's bytes over the positions charged to its tenants (``reuse.<tenant>.charged.positions``; a
    position in both tiers counts in both), over the tokens per position (the model's block size).
    The tokens per position are the daemon's namespace ``block_size`` (the largest of a hybrid model's groups: the position is
    cut there), else the launch's ``--block-size``. None when the daemon reports no positions or the block size is unknown (the page then falls
    back to the GPU figure and says it is estimated)."""
    blocks = usage._block_tokens(stats)  # noqa: SLF001
    total_bytes = total_tokens = 0
    for hex_model, raw in usage._map(stats.get("by_model")).items():  # noqa: SLF001
        m = usage._map(raw)  # noqa: SLF001
        bs = blocks.get(hex_model) or fallback_block
        if not bs:
            continue
        for tier in ("ram", "nvme"):
            nbytes = usage._int(m.get(f"{tier}_bytes"))  # noqa: SLF001
            pos = sum(
                usage._int(  # noqa: SLF001
                    usage._map(usage._map(usage._map(r).get("charged")).get("positions")).get(tier)  # noqa: SLF001
                )
                for r in usage._map(m.get("reuse")).values()  # noqa: SLF001
            )
            if nbytes > 0 and pos >= _MIN_POSITIONS:
                total_bytes += nbytes
                total_tokens += pos * bs
    return round(total_bytes / total_tokens) if total_tokens else None


async def _store_view(
    request_state: Any, db_path: Path, mode: str
) -> tuple[Mapping[str, Any] | None, list[LiveKey]]:
    if mode == "off":
        return None, []
    stats = await usage.fetch_stats(request_state)
    if stats is None:
        return None, []
    nk = usage.network_key(request_state)
    names: dict[bytes, tuple[str, str]] = {}
    if nk is not None:
        async with open_db(db_path) as db:
            rows = await TokenRepo(db).list_all()
        try:
            names = usage.tenant_names(rows, nk)
        except ImportError:
            names = {}
    return stats, _by_key(usage.kv_usage(stats, names))


# ---- the answer ---------------------------------------------------------------------------


async def build_live(request_state: Any, after: str | None) -> dict[str, Any]:
    """The whole ``/api/kv/live`` body."""
    now = time.time()
    db_path = request_state.settings.db_path
    eng = await load_engine(request_state, db_path)
    mode = _store_mode(eng.model)
    stats, by_key = await _store_view(request_state, db_path, mode)

    cursor_in = parse_cursor(after)
    async with open_db(db_path) as db:
        events, nxt = await fetch_events(db, cursor_in, now)
        recent = (
            await fetch_recent(db, now, eng.model.id if eng.model is not None else None)
            if cursor_in is None
            else []
        )
        backfill = (
            await fetch_backfill(db, now, {e.request_id for e in events})
            if cursor_in is None
            else []
        )
    started = (
        await engine_started_at(db_path, eng.model.id)
        if cursor_in is None and eng.model is not None
        else None
    )

    on = mode != "off"
    dead = usage._map(stats.get("dead_bytes")) if stats is not None else {}  # noqa: SLF001
    ram_cap = usage._int(stats.get("ram_bytes")) if stats is not None else 0  # noqa: SLF001
    disk_cap = usage.nvme_capacity(stats) if stats is not None else 0
    if on and stats is not None:
        ram = LiveTier(used=usage._int(stats.get("ram_used")), dead=usage._int(dead.get("ram")))  # noqa: SLF001
        disk = LiveTier(
            used=usage._int(stats.get("nvme_used")),  # noqa: SLF001
            dead=usage._int(dead.get("nvme")),  # noqa: SLF001
        )
    elif on:  # the store is on for the model but the daemon does not answer
        ram = disk = LiveTier(used=None, dead=None)
    else:
        ram = disk = LiveTier(used=0, dead=0)

    kv_used = (
        int(round(eng.kv_used_perc * eng.kv_tokens))
        if eng.kv_used_perc is not None and eng.kv_tokens is not None
        else None
    )
    bpt = round(eng.kv_bytes / eng.kv_tokens) if eng.kv_bytes and eng.kv_tokens else None
    model = eng.model
    body = KvLive(
        now=round(now, 3),
        cursor=make_cursor(now, nxt),
        capacity=LiveCapacity(
            gpu_kv_tokens=eng.kv_tokens,
            gpu_kv_bytes=eng.kv_bytes,
            gpus=max(int(model.tensor_parallel_size or 1), 1) if model is not None else 0,
            max_running=eng.max_running,
            ram_bytes=ram_cap if on else 0,
            disk_bytes=disk_cap if on else 0,
            bytes_per_token=bpt,
            store_bytes_per_token=_store_bytes_per_token(stats)
            if on and stats is not None
            else None,
            model=model.served_model_name if model is not None else None,
            store=mode,
        ),
        tiers=LiveTiers(gpu_used_tokens=kv_used, ram=ram, disk=disk, by_key=by_key),
        counters=_counters(stats)
        if stats is not None
        else LiveCounters(
            saved_positions=None,
            ram_evictions=None,
            disk_bytes_written=None,
            disk_bytes_read=None,
            reloads=None,
            ram_reloads=None,
            disk_reloads=None,
        ),
        running=running_of(getattr(request_state, "request_registry", None), now),
        events=events,
        recent=recent,
        engine_started=started,
        calibration=_calibration(stats) if on else None,
        daemon=_daemon(stats) if on else None,
        shadow=_shadow(stats) if on else None,
        backfill=backfill,
    )
    return body.model_dump()
