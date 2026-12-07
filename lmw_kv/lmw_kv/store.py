"""The block store: a RAM tier, an NVMe tier, write-through, promotion, eviction.

Layout and rules:

- **RAM slots.** One slot holds one whole block: every KV cache group's payload,
  packed at offsets inside the slot, each group rounded up to ``mmap.PAGESIZE``,
  so every offset handed to a connector is page-aligned (``cudaHostRegister``).
  The pool file is created and every page committed when the store starts, before
  the daemon answers anyone, so ``register_ns`` never allocates (allocating 16 GiB
  takes seconds, longer than a connector waits). It is sized to the smallest of the
  request, ``/dev/shm`` free space less its reserve, and available memory less a
  safety margin (``ram.grant``). The first namespace to register sets the slot size.
  A new store first unlinks any pool file an earlier store left behind,
  so each store has its own inode and never resizes pages an old engine still maps. A namespace whose blocks need a larger slot re-slabs the pool when
  nothing is pinned, saving or queued (RAM copies are dropped; NVMe copies stay;
  the file keeps its size, the page-rounded budget, so a connector's mapping of it
  stays valid; the tail past the last whole slot is unused),
  otherwise it runs without RAM until it registers again. A smaller namespace
  shares the larger slots.
- **NVMe.** Only for a namespace registered with ``nvme=True`` (the default); a
  namespace registered with ``nvme=False`` never writes to NVMe and never reads from
  it, even when its blocks are already there. ``<nvme_dir>/<ns id hex>/`` holds that namespace's segment files and
  manifest; ``<nvme_dir>/data.key`` is the data key. Only one background thread
  writes segments (``SegmentWriter`` has no lock), from a bounded queue.
- **NVMe cap.** ``nvme_cap_bytes`` caps the bytes of the segment files on disk, not
  the live payload: an evicted block's bytes stay in its segment until the whole
  file is deleted. Over the cap, whole segments are reclaimed, oldest first. Every
  block with a record in the segment leaves the NVMe index, and so does every
  descendant that would be left without a present parent (prefix closure; a RAM
  copy of such a descendant is dropped too). A segment whose blocks are busy in RAM
  (pinned, saving, promoting or queued) is skipped for the next oldest.
- **Presence** is RAM (committed) or NVMe (every group recorded). Presence stays
  prefix-closed: a block whose removal changes presence is removed only as a leaf
  (no child present in either tier). Dropping the RAM copy of a block whose NVMe
  write landed does not change presence, so those copies go in plain LRU order.
  A RAM block is not evictable while it is being saved, promoted, pinned by a
  load, or queued for its NVMe write (October spec 7.7).
- **Loads** return a ``LoadHandle``; ``end_load(handle.id)`` releases exactly the
  pins that load took, never another request's.
- **Failure.** Any NVMe error (ENOSPC, a missing or read-only path, a SQLite
  error) switches the NVMe tier off for the life of the store, with one warning;
  RAM keeps working. Too little shared memory or free memory shrinks the pool or
  means no RAM tier, logged once.
  A damaged NVMe record is a miss and is dropped from the manifest.

- **Owners (I3).** A namespace keeps every owner that registered it, with whether that
  owner wants NVMe. NVMe is on for the namespace only if every owner wants it; the legacy
  owner ``""`` keeps step 1's last-registration-wins for itself. ``release_owner`` drops
  an owner everywhere; a namespace left with none is unregistered (``lookup`` 0, no
  loads, its blocks class dead) until it registers again.
- **Attribution.** Every block carries a tenant (who pays), a scope tag (empty for a
  sharing key), the model of its namespace (fixed at the first registration) and a
  position key (``pos``; its own key when none is given, and for step 1 rows). The
  position index ``(model, pos) -> {(ns, key)}`` covers both tiers. Usage is bytes per
  ``(model, tenant)``: a RAM block counts its pool slot, an NVMe block its record bytes on
  disk (what each tier's cap limits). A load with a tenant takes over the charge of every
  loaded position in both tiers ("last user pays").
- **Retired scopes.** A block whose scope tag is retired is never found, loaded or saved
  again, and is class dead. The set lives in memory and, while NVMe is on, in
  ``<nvme_dir>/retired.db``. If that file cannot be read, every isolated block (non-empty
  scope tag) is refused until it can; sharing blocks are unaffected.
- **Policy** (``set_policy``, ``lmw_kv.fair``). ``lru``, the default, is step 1's victim
  order, exactly (``_evict_one``, ``_reclaim_oldest_segment``); attribution only counts.
  Under ``fair`` a RAM victim is a whole position (every RAM member valid, unpinned, not
  queued, and durable or a leaf; all members go in one step), chosen in this order: class
  dead (retired scope or unregistered namespace), class idle (unused longer than
  ``idle_ram_s``), then the over-share ``(model, tenant)`` pairs (``fair.over_order``),
  each pair's least recently used position, and only when none of those has an evictable
  position, the global LRU. A tenant at its RAM cap evicts its own oldest position before
  any allocation for it, or the allocation fails. The leaf test reads an in-memory child
  count, never SQLite.
- **Fair NVMe** (spec 5.1 erratum: the unit is a whole segment). Under ``fair`` the store
  chooses which segment to reclaim by ``_segment_score``: most dead bytes first (retired
  scope, a namespace with no owner or not registered since start, and the bytes of
  records already dropped), then most idle bytes (unused longer than ``idle_nvme_s``),
  then most over-share bytes (weighted by how far over each pair is), then the oldest.
  The writer's current segments come last. Scores are cached in a heap; each reclaim
  rescores only the segments whose maps changed, a rotating slice and the best few, and
  tries at most ``RECLAIM_TRIES`` plans, so its lock-held cost does not grow with the
  number of segments; the lock is let go between reclaims. A tenant at its
  ``max_nvme_pct`` cap reclaims the segment where its share of the live bytes is
  largest; if even there others hold more live bytes than it does, its write is refused
  (stays RAM only). Dropping a block also drops its position's members in the other
  namespaces from their manifests. Scoring reads per-segment byte maps kept in memory;
  SQLite runs only in ``_plan_reclaim`` (indexed lookups). A namespace not registered
  since the store opened becomes dead after ``UNREGISTERED_GRACE_S``.
- **Staging** (disk-only spec 4.2, S1 to S9). A namespace registered ``staging`` by every
  owner, with NVMe wanted, keeps a block in RAM only while it is in flight: saving,
  queued for its write, or pinned by a load. It leaves once on NVMe (or when its write
  cannot land) through ``_drop_staging``, counted in ``stats.staging`` and never as an
  eviction. A staging block stays ``queued`` until ``_write_through`` settles it, so it
  is never a victim. Saves hold at most ``STAGING_SAVE_SHARE`` of the slots; with NVMe
  off they are refused. A staging block is never charged to its tenant's RAM (no cap,
  no share). Other namespaces are untouched by any of this.
- **Reuse counters** (disk-only spec 6, ``lmw_kv.reuse``). One ``PosCounters`` per
  position, from its first commit until it leaves both tiers: loads and reloads (once
  per request tag; a reload only for ``end_load(used=True)``), by tier, decayed. Every
  hook is O(1) under the lock and uses the latest clock reading, never a new one.
  Evictions and reclaims (and NVMe drops) feed the histograms; staging releases, aborts
  and failed promotions never do. Inert (N1): no victim, refusal or admission reads
  them; only ``stats`` and ``top_reused`` do. Labels are keyed by the data key while
  NVMe is on, else by 32 random bytes made at start.

One condition variable guards every index mutation; slot copies and segment I/O
run outside it, and so does every whole-table SQLite read (opening a manifest).
"""

from __future__ import annotations

import bisect
import collections
import heapq
import itertools
import logging
import mmap
import os
import queue
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from lmw_kv import calib, ram, slotframe
from lmw_kv import codec as codecs
from lmw_kv.fair import (
    DEFAULT_OWNER_WEIGHT,
    Policy,
    over_order,
    parts,
    pin_budget,
    pin_floor,
    pin_limit,
    shares,
)
from lmw_kv.format import (
    HEADER_LEN,
    Location,
    ReadBuffer,
    SegmentWriter,
    _existing_segments,
    _seg_path,
    load_or_create_data_key,
    read_records_into,
    record_size,
)
from lmw_kv.keys import Namespace, namespace_id
from lmw_kv.manifest import Entry, Manifest, PosRow
from lmw_kv.pins import Pin, PinBook
from lmw_kv.ram import RamPool, create_pool_file, discard_stale, fit_memory, fit_shm
from lmw_kv.retired import RETIRED_NAME, RetiredScopes, RetiredStoreError
from lmw_kv.reuse import REUSE_NAME, PosCounters, ReuseBook, empty_report
from lmw_kv.reuse_db import ReuseDb, ReuseDbError
from lmw_kv.timing import Recorder, TimedCondition

log = logging.getLogger(__name__)

GIB = 1 << 30
SEGMENT_BYTES = 64 << 20
#: Blocks that may wait for their NVMe write: this many, or ``WRITE_QUEUE_SHARE`` of the
#: pool's slots when that is more. A waiting block is never evicted, so the rest of the
#: pool stays free for loads and for blocks that are already on NVMe. A block committed
#: while the queue is full stays RAM only and is queued when there is room again, if it
#: is still in RAM (it may be evicted as a leaf meanwhile).
WRITE_QUEUE_MAX = 1024
WRITE_QUEUE_SHARE = 0.5
#: Manifest changes (rows of written blocks, deletes, touches) are journalled in memory
#: and applied in one SQLite transaction per namespace outside the store lock, by the
#: journal thread: when this many wait, when a reclaim's files must go, and every
#: ``RECLAIM_POLL_S``.
JOURNAL_MAX = 256
#: The most one ``reclaim_nvme`` call may take, wait for the writer and work together.
RECLAIM_WAIT_S = 60.0
#: How often an idle writer looks at the reclaim lane (a job does not wake the write queue).
RECLAIM_POLL_S = 0.05
#: A write refused because every reclaim plan was busy, or a RAM copy
#: that lost its NVMe copy, is queued again (``Store._late``) at most this many times, each
#: not sooner than ``LATE_RETRY_S`` after the last, then it stays RAM only (``write_skipped``).
LATE_RETRIES = 3
#: A reclaim plan that would drop more than this many times the
#: segment's own records (descendants of blocks whose RAM copy is gone) is passed over for
#: another segment, unless there is none.
CASCADE_K = 4
LATE_RETRY_S = 1.0
#: A save offered for a stored block refreshes its NVMe record's
#: last use at most this often (one manifest row per refresh).
DUP_TOUCH_MIN_S = 60.0
#: Pause after each segment a reclaim deleted, the lock free: waiting lookups get it.
RECLAIM_NAP_S = 0.002
HITS_MAX = 10_000
MANIFEST_NAME = "manifest.db"
#: Blocks a ``begin_saves`` or ``commit_saves`` handles per lock hold. One hold for a whole
#: engine step (thousands of blocks with per-chunk window snapshots) held the lock 130 ms
#: at p99 on VM 109, and loads queued behind it: their lock wait reached 6 s at p99.
SAVE_HOLD_BLOCKS = 64
#: Most RAM hits ``begin_load`` pins in one lock hold (``_pin_ram_run``).
RAM_RUN_MAX = 256
#: Longest a load waits for another load's promotion of the same block; then a miss.
PROMOTE_WAIT_S = 10.0
#: Worker threads that read, check and decrypt the NVMe records of a ``begin_load``'s
#: promotions in parallel, straight into their slots. Reads, ``zlib.crc32``
#: and ``AESGCM.decrypt_into`` release the GIL; 8 cover the test host's disk (4.3 GB/s
#: at 4 threads of direct reads).
PROMOTE_THREADS = 8
#: A batching block codec (a GPU one) encodes up to this many waiting blocks, and at most this
#: many raw bytes, in the call that encodes the block at the head of the write queue.
AHEAD_ITEMS = 128
AHEAD_BYTES = 64 << 20
#: Longest wait between two tries at a RAM pool that did not fit (``Store._ram_retry_loop``).
RAM_RETRY_MAX_WAIT_S = 15.0
#: Watermark eviction (``Policy.ram_high_pct`` and friends): how often the background
#: evictor looks when nothing woke it, and how long the writer leaves NVMe alone after a
#: pass that could free nothing (every segment busy).
WATERMARK_POLL_S = 0.5
#: Pins are looked at for expiry this often (at most), by the background thread.
PIN_SWEEP_S = 1.0
#: Sessions the store remembers a prefix end for, and the longest chain one pin walks.
SESSIONS_MAX = 8192
PIN_CHAIN_MAX = 16384
WATERMARK_NVME_RETRY_S = 1.0
#: ``Store.prefetch``: a speculative promotion (NVMe to RAM before a load asks) never evicts
#: anything: it takes a free slot only while at least this share of the pool's slots stays
#: free afterwards, and never past the tenant's own RAM cap. Room is the loads' and the
#: saves' first, a prefetch only uses what is idle.
PREFETCH_KEEP_FREE_SHARE = 0.10
#: A speculative block a lookup matched is not dropped for this long: the scheduler matches
#: a request on it, then the worker loads it a step later. Dropping it in between fails the
#: load, and a hybrid model then recomputes the whole request (vLLM takes no partial load).
SPEC_MATCH_HOLD_S = 30.0
#: The most speculative blocks one victim search looks at. Each one passed over goes to the
#: back, so successive searches walk the whole list in turn; with thousands of snapshots
#: under stored blocks (parents, never droppable) a full scan per eviction held the lock
#: for over a second in one ``begin_load`` on VM 109.
SPEC_SCAN_MAX = 256
#: The clock of those holds (monotonic; not ``StoreConfig.clock``, which the lru golden counts).
_mono = time.monotonic
#: Most keys waiting for a prefetch worker at once; a call that would pass it queues the
#: leading keys that fit (a prefix is only useful from its start).
PREFETCH_QUEUE_MAX = 4096
#: Prefetch worker threads: few, so that promotions a load is waiting for keep the rest.
PREFETCH_THREADS = 2
#: A namespace on NVMe that has not registered since the store opened is class dead only
#: after this long (models load again after a restart).
UNREGISTERED_GRACE_S = 1800.0
#: Fair NVMe choice, per reclaim: segments rescored from a rotating cursor, the cached
#: best ones rescored exactly, and the most ``_plan_reclaim`` attempts before refusing.
RANK_SLICE = 512
RANK_TOP = 8
RANK_DRAIN = 2048  # stale-heap entries moved to the new heap per reclaim
RECLAIM_TRIES = 8
#: Segments of a capped tenant looked at per reclaim (its oldest first).
CAPPED_SCAN = 1024
#: (model, tenant) pairs whose eviction counts ``stats`` keeps, the most recently counted
#: first: the reply stays bounded for the life of the store (``by_tenant`` keeps all).
PAIR_STATS_MAX = 4096
#: Staging saves (being saved or waiting for their write) hold at most this share of the
#: pool's slots (S7); loads may use any free slot.
STAGING_SAVE_SHARE = 0.5
#: Back-pressure (``Store._staging_wait``): a staging save with no room waits for writes
#: to land, at most ``STAGING_SAVE_WAIT_MAX_S`` in all, and gives up after
#: ``STAGING_SAVE_WAIT_S`` with no write landing (the disk is stuck). The engine's prefill
#: step waits with it. The client's save deadline (``client.SAVE_TIMEOUT_S``) is longer.
STAGING_SAVE_WAIT_S = 0.5
STAGING_SAVE_WAIT_MAX_S = 1.5
_NVME_ERRORS = (OSError, sqlite3.Error, RuntimeError)

#: ``stats.losses``: ``evicted_not_durable`` blocks evicted while only in RAM with NVMe on
#: (split into ``from_late``: still waiting for a queue slot, ``write_skipped``: the writer
#: found no NVMe room, ``other``: a block whose NVMe copy was revoked, for instance by a
#: reclaim); saves refused for want of a slot (``save_refused_noslot``) or by the fair policy
#: (``save_refused_fair``); descendants an NVMe reclaim dropped beyond the segment's own
#: records (``reclaim_cascade_dropped``); live records dropped with a segment that was
#: reclaimed for its garbage (``reclaim_garbage_live_dropped``: a segment with a live record
#: is no longer reclaimed for its garbage, so it stays 0 and is kept to show that); saves
#: of an already stored block that refreshed its NVMe record's last use
#: (``dup_save_touched``).
_LOSS_KEYS = (
    "evicted_not_durable", "evicted_not_durable_from_late", "evicted_not_durable_write_skipped",
    "evicted_not_durable_other", "save_refused_noslot", "save_refused_fair",
    "reclaim_cascade_dropped", "write_requeued", "reclaim_plans_refused_cascade",
    "reclaim_garbage_live_dropped", "dup_save_touched",
)  # fmt: skip
#: ``stats.journal``: ops applied by kind, drains, and the time they took (sum and max, s).
_JOURNAL_KEYS = (
    "ops_put", "ops_touch", "ops_del", "ops_unlink", "ops_close", "drains",
    "drain_s_sum", "drain_s_max",
)  # fmt: skip

_SAVING = "saving"
_VALID = "valid"
_PROMOTING = "promoting"

_Ik = tuple[bytes, bytes]  # (namespace id, block key)
_Pos = tuple[bytes, bytes]  # (model, position key)
_Acct = tuple[bytes, bytes, bytes, bytes]  # (namespace id, model, tenant, scope tag)
Tier = Literal["ram", "nvme"]
_TIERS: tuple[Tier, ...] = ("ram", "nvme")
_Pair = tuple[bytes, bytes]  # (model, tenant)
_Victim = list[tuple[_Ik, "_Block"]]  # the RAM members of one evictable position
MODEL_LEN = 16


def _page_round(n: int) -> int:
    return -(-n // mmap.PAGESIZE) * mmap.PAGESIZE


@dataclass
class StoreConfig:
    ram_path: Path
    ram_bytes: int
    nvme_dir: Path | None
    nvme_cap_bytes: int
    min_save_tokens: int = 2048
    #: Wall clock for ages and idle checks (the manifest's ``last_used`` is wall time too).
    clock: Callable[[], float] = time.time
    #: Engine workers whose host memory the pool leaves free (``ram.fit_memory``).
    engine_workers: int = 0
    #: Why the daemon left the NVMe tier off at start (its start guards), or None.
    nvme_error: str | None = None
    #: Why ``nvme_cap_bytes`` is smaller than the operator's cap (the disk's room), or None.
    nvme_cap_note: str | None = None
    #: The operator's cap when the daemon clamped ``nvme_cap_bytes`` (the cap in force) to
    #: the disk's room; None: ``nvme_cap_bytes`` is the operator's cap.
    nvme_cap_asked: int | None = None
    #: Compression of blocks written to NVMe: ``off`` (the default) or the name of a codec of
    #: the block codec plug-in (``codec.py``). Without a plug-in that has it, off with one
    #: warning. Blocks already on disk keep what they were written with.
    compress: str = "off"
    #: A RAM pool that did not fit at start (``/dev/shm`` held by a deleted pool that an
    #: engine still maps, for one) is tried again: first after ``ram_retry_first_s``, the wait
    #: doubling up to ``RAM_RETRY_MAX_WAIT_S``, for at most ``ram_retry_max_s`` in all.
    ram_retry_first_s: float = 1.0
    ram_retry_max_s: float = 600.0
    #: A retry that finds memory for only part of the pool waits this long (in all, from the
    #: first retry) for the rest before it creates the smaller pool. A pool cannot grow once
    #: engines map it, and the memory an old pool released often comes back in the minute
    #: after the engines let go, so a full-size pool a little later beats a small one now.
    ram_grow_wait_s: float = 120.0


CALIB_ENV = "LMW_KV_CALIB_PATH"
CALIB_NAME = "calib.json"


def calib_path(cfg: StoreConfig) -> Path | None:
    """Where the load-or-recompute calibration persists: ``LMW_KV_CALIB_PATH``, else
    ``calib.json`` in the NVMe directory, else None (memory only: RAM-only stores keep their
    files on tmpfs, which would not survive a restart anyway)."""
    env = os.environ.get(CALIB_ENV, "").strip()
    if env:
        return Path(env)
    if cfg.nvme_dir is not None:
        return Path(cfg.nvme_dir) / CALIB_NAME
    return None


@dataclass
class _ReclaimJob:
    """A request, taken by the writer ahead of the queued NVMe writes, to free ``need`` bytes."""

    need: int
    dead_only: bool = False
    freed: int = 0
    done: threading.Event = field(default_factory=threading.Event)
    #: set (under the store lock) by a caller that stopped waiting: the writer deletes
    #: nothing more for it, so ``freed`` is exactly what the caller was told
    cancelled: bool = False


@dataclass
class _Block:
    slot: int
    parent: bytes
    scope: bytes = field(repr=False)
    state: str
    pins: int = 0
    queued: bool = False  # waiting for its NVMe write
    durable: bool = False  # an NVMe copy exists
    model: bytes = b""
    pos: bytes = b""  # the position key, never empty once stored
    tenant: bytes = field(default=b"", repr=False)
    scope_tag: bytes = field(default=b"", repr=False)
    last_used: float = 0.0
    charged: int = 0  # bytes counted in RAM usage (0 until committed)
    depth: int = -1  # index in its prefix chain as saved (minor 2), -1 if unknown
    staging: bool = False  # in RAM only while in flight (its namespace was staging)
    late: bool = False  # committed with the write queue full: waits in ``Store._late``
    write_skipped: bool = False  # its NVMe write was refused (no room): RAM only for good
    retries: int = 0  # times queued again (``Store._requeue_late``)
    retry_after: float = 0.0  # monotonic time before which ``_queue_late`` leaves it be
    spec: bool = False  # speculative (minor 12): spare RAM only, never written, dropped first
    matched: float = 0.0  # a speculative block's last lookup hit (``_mono``): kept a while


@dataclass(slots=True)
class _NvRec:
    """One block on NVMe, kept in memory (rebuilt from the manifest at open).

    The index of these records is what every read uses: lookups, loads (the records'
    places on disk are here), leaf tests and reclaim plans. The SQLite manifest is its
    journal on disk, written behind it (``Store._journal``) and read only at open.
    """

    model: bytes
    pos: bytes
    parent: bytes
    tenant: bytes = field(repr=False)
    scope_tag: bytes = field(repr=False)
    nbytes: int  # record bytes on disk, every group
    #: where each record is: segment, offset, length, flat, in ``groups`` order
    locs: tuple[int, ...]
    last_used: float
    #: (group, payload bytes) of every record, sorted: the block is whole on NVMe when
    #: this equals its namespace's ``_Ns.group_sizes`` (one shared tuple per namespace).
    groups: tuple[tuple[str, int], ...] = ()
    scope: str = field(default="", repr=False)  # hex, as the manifest stores it

    @property
    def segments(self) -> dict[int, int]:
        """segment -> this block's record bytes in it."""
        locs = self.locs
        if len(locs) == 3:
            return {locs[0]: locs[2]}
        out: dict[int, int] = {}
        for i in range(0, len(locs), 3):
            out[locs[i]] = out.get(locs[i], 0) + locs[i + 2]
        return out


@dataclass
class _Opened:
    """A manifest read outside the lock, ready to install."""

    ns_id: bytes
    manifest: Manifest
    segs: list[tuple[int, float, int]]  # (segment, mtime, size)
    rows: list[PosRow]


@dataclass
class _ScoreCtx:
    """Shared by every segment's score in one fair NVMe choice."""

    ratios: dict[tuple[bytes, bytes], float]  # over-share pair -> usage / share
    cutoff: float  # last used before this is idle
    dead_ns: dict[bytes, bool]
    dead_tag: dict[bytes, bool] = field(repr=False)


@dataclass
class _TenantStats:
    ram_evictions: int = 0
    nvme_evictions: int = 0
    evicted_by: dict[bytes, int] = field(default_factory=dict)
    ram_tokens: int = 0
    nvme_tokens: int = 0


@dataclass
class LoadHandle:
    """One ``begin_load``: its id for ``end_load`` and the slots it pinned.

    ``nvme_blocks`` counts the returned blocks this call promoted from NVMe.
    """

    id: int
    slots: list[dict[str, int]]
    nvme_blocks: int = 0


@dataclass
class _Pending:
    """A promotion ``_load_one`` started and a worker runs; ``begin_load``
    ends it in order with ``_finish``."""

    info: _Ns
    key: bytes
    tenant: bytes
    b: _Block
    slot: int
    future: Future[bool]


@dataclass
class _Ns:
    ns_id: bytes
    groups: dict[str, int]
    offsets: dict[str, int]  # group -> offset inside the slot
    slot_bytes: int
    ram_ok: bool
    nvme: bool = True  # write through to NVMe and load from it
    owners: dict[str, bool] = field(default_factory=dict)  # owner -> wants NVMe
    model: bytes = b""  # fixed at the first registration
    role: str = "attention"
    rank: int = 0
    live: bool = True  # False once its last owner is released
    staging_by: dict[str, bool] = field(default_factory=dict)  # owner -> staging flag
    staging: bool = False  # S1: NVMe wanted and every owner registered staging
    block_size: int = 0  # tokens per block (one position), from the namespace it registered with
    kv_dtype: str = ""  # the namespace's ``kv_dtype``: picks the compression transform
    #: group payloads start with a ``slotframe`` header (the engine compressed them): the
    #: store trims the unused tail on disk and never runs its own codec on them
    slot_frames: bool = False
    #: what the engine's raw groups would take (``register_ns`` ``raw_bytes``, informational):
    #: only for ``stats.ram_pack``, never for a decision
    raw_slot_bytes: int = 0
    #: ``groups`` as sorted (group, payload bytes) pairs: what a whole NVMe block holds
    group_sizes: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        self.group_sizes = tuple(sorted(self.groups.items()))


class Store:
    def __init__(self, cfg: StoreConfig) -> None:
        self.cfg = cfg
        self.calib = calib.CostModels(calib_path(cfg))
        self._ns_owner: dict[bytes, str] = {}  # ``calib_owner``'s maps, read without the lock
        self._single_owner = ""
        self.timing = Recorder(self._gauges)
        self._cond = TimedCondition(self.timing)
        # The latest store clock reading: the counters' "now", so they never call the
        # clock themselves (the lru golden counts every reading).
        self._clock_seen = 0.0
        self._closed = False
        # Promotions run in these threads (made on the first NVMe load).
        self._promoters: ThreadPoolExecutor | None = None
        self._promoters_lock = threading.Lock()
        # Speculative promotions (``prefetch``): their own few threads and a dedup set.
        self._prefetchers: ThreadPoolExecutor | None = None
        self._prefetching: set[_Ik] = set()
        self._prefetch_counts: dict[str, int] = dict.fromkeys(
            ("queued", "promoted", "already_ram", "refused_no_room", "failed"), 0
        )
        # Speculative blocks (minor 12, per-chunk window snapshots): oldest first. They take
        # only spare RAM (``_alloc_speculative``), are never written to NVMe and are the first
        # to go when room is needed, so they never cost a stored conversation its blocks.
        self._spec: collections.OrderedDict[_Ik, None] = collections.OrderedDict()
        self._spec_counts: dict[str, int] = dict.fromkeys(
            ("saved", "refused", "dropped", "promoted", "loaded", "kept_matched"), 0
        )
        # The scheduler's shadow measurement of per-chunk window storage (``record_shadow``).
        self._shadow_lock = threading.Lock()
        self._shadow: dict[str, int | bool] = {
            "lookups": 0,
            "lookups_missed": 0,
            "matched_tokens": 0,
            "hypothetical_tokens": 0,
            "chunk_tokens": 0,
            "feature_on": False,
        }
        # .defer: this begin_load hands promotions to the workers; .buf: a worker's buffer
        self._tls = threading.local()
        self._ns: dict[bytes, _Ns] = {}
        self._ram: OrderedDict[_Ik, _Block] = OrderedDict()  # least recently used first
        self._children: dict[_Ik, int] = {}  # RAM entries per parent
        # The keys of those entries, per parent: what ``_plan_reclaim`` walks instead of
        # scanning ``_ram``. Kept with every insert into and removal from ``_ram``.
        self._ram_kids: dict[_Ik, set[bytes]] = {}
        self._pool: RamPool | None = None
        self._evictions = 0
        self._nvme_evictions = 0
        self._reclaim_stats: dict[str, float] = collections.defaultdict(float)
        # Loss counters for ``stats.losses`` (lock held) and the manifest journal's
        # for ``stats.journal`` (the journal thread; keys fixed here so a reader never sees
        # the dict change size). Cheap increments only.
        self._losses: dict[str, float] = dict.fromkeys(_LOSS_KEYS, 0.0)
        self._cascade_cap = False  # ``_plan_reclaim`` passes over big cascades (while choosing)
        self._cascade_hit = False  # ...and did, in the last plan
        self._busy_plans = 0  # ``_plan_reclaim`` refusals for a busy block (a cheap read)
        self._journal_stats: dict[str, float] = dict.fromkeys(_JOURNAL_KEYS, 0.0)
        self._hits: OrderedDict[str, dict[str, float]] = OrderedDict()
        self._load_ids = itertools.count(1)
        self._loads: dict[int, list[tuple[_Ik, _Block]]] = {}  # handle id -> what it pinned
        # Why there is no RAM pool, or None: ``stats`` and ``hello`` show it.
        self._pool_error: str | None = None
        self._ram_budget, self._pool_error = self._fit_budget(cfg)
        self._ram_budget, error = self._create_pool(cfg, self._ram_budget)
        self._pool_error = self._pool_error or error
        self._stop = threading.Event()  # set by close(): ends the RAM pool retry
        self._ram_retry: threading.Thread | None = None
        self._nvme_error = cfg.nvme_error  # why NVMe is off (the daemon's guards), or None
        # The operator's cap (``stats.nvme_cap_bytes``, minor 1); ``cfg.nvme_cap_bytes`` is
        # the cap in force (``stats.nvme_cap_effective_bytes``).
        self._nvme_cap_asked = (
            cfg.nvme_cap_asked if cfg.nvme_cap_asked is not None else cfg.nvme_cap_bytes
        )
        self._retired = RetiredScopes()  # memory first; attached to a file with NVMe
        self._positions: dict[Tier, dict[_Pos, set[_Ik]]] = {"ram": {}, "nvme": {}}
        self._parent_refused = 0  # begin_save refusals by the parent check
        self._nv: dict[_Ik, _NvRec] = {}  # every block in an open manifest
        self._seg_bytes: dict[tuple[bytes, int], dict[bytes, int]] = {}  # key -> bytes
        # Per segment, for fair scoring: bytes per (model, tenant, scope tag), and the
        # [oldest, newest] last use of its records (bounds only: never lowered or raised
        # by a drop, so a stale bound only costs an exact scan).
        self._seg_acct: dict[tuple[bytes, int], dict[tuple[bytes, bytes, bytes], int]] = {}
        self._seg_use: dict[tuple[bytes, int], list[float]] = {}
        # Fair NVMe ranking: a heap of (score key, version, segment), stale entries
        # skipped by version; segments to rescore; a ring every segment is in, walked
        # RANK_SLICE at a time so every score is refreshed now and then.
        self._rank_heap: list[tuple[tuple[Any, ...], int, tuple[bytes, int]]] = []
        # A heap too full of stale entries is drained into a new one a slice at a time
        # (popping a heap's last element keeps it a heap), never rebuilt in one go.
        self._rank_old: list[tuple[tuple[Any, ...], int, tuple[bytes, int]]] = []
        self._rank_ver: dict[tuple[bytes, int], int] = {}
        self._rank_vers = itertools.count()
        self._rank_dirty: set[tuple[bytes, int]] = set()
        self._ring: list[tuple[bytes, int]] = []
        self._ring_pos = 0
        self._rank_sig: tuple[Any, ...] = ()
        # Per tenant: its NVMe record bytes (dead ones too) and the segments holding them.
        self._tenant_nv: dict[bytes, int] = {}
        self._tenant_segs: dict[bytes, dict[tuple[bytes, int], int]] = {}
        self._capped_pos: dict[bytes, int] = {}  # where a capped tenant's next scan starts
        self._opened_at = self._clock()
        self._grace_done = False
        self._acct: dict[Tier, dict[_Acct, int]] = {"ram": {}, "nvme": {}}
        self._tenants: dict[bytes, _TenantStats] = {}
        # The same eviction counts per (model, tenant): ``by_model[m].tenants[t]``.
        self._pair_stats: OrderedDict[_Pair, _TenantStats] = OrderedDict()
        # The owner that registered each model last: names a model with no owner left.
        self._last_owner: dict[bytes, str] = {}
        self._evict_for: bytes | None = None  # the tenant an eviction makes room for
        self._enable_lock = threading.Lock()
        # Tenant changes of NVMe rows not yet in the manifest, (ns, key) -> tenant. Written
        # in batches outside ``_cond`` (``_persist_tenants``); one writer at a time keeps
        # the latest change last.
        self._tenant_dirty: dict[_Ik, bytes] = {}
        self._persist_lock = threading.Lock()
        self._reuse_db: ReuseDb | None = None  # reuse.db, while the NVMe tier is on
        self._reuse_lock = threading.Lock()  # one reuse.db writer at a time
        self._policy = Policy()
        # Keep-warm pins (``pin``): the book, the segments they hold, and when to look next.
        self._pinbook = PinBook()
        self._pin_segs: dict[tuple[bytes, int], int] = {}
        self._pin_next = 0.0
        self._pin_why = ""  # the last refusal's counter name, for the reply
        # Lookups seen (``stats.lookups``): lock-free increments on the daemon's event loop.
        self._lk: dict[str, int] = dict.fromkeys(
            (
                "queries",
                "queries_hit",
                "blocks_asked",
                "blocks_ram",
                "blocks_nvme",
                "blocks_untiered",
            ),
            0,
        )
        # session tag -> (tenant, namespace, tips) as last noted by a connector (bounded, LRU)
        self._sessions: OrderedDict[bytes, tuple[bytes, bytes, tuple[bytes, ...]]] = OrderedDict()
        self._nv_kids: dict[_Ik, int] = {}  # NVMe records per (ns, parent): the leaf test
        # The same, by name: (ns, parent) -> its child's key, or a set of them when it
        # has several (prompts that share a prefix). Reclaim plans walk it.
        self._nv_child: dict[_Ik, bytes | set[bytes]] = {}
        # Manifest changes and file deletes not yet on disk, in order (appended under
        # ``_cond``, applied by ``_journal_drain`` outside it, one drainer at a time).
        self._journal: list[tuple[Any, ...]] = []
        self._journal_lock = threading.Lock()  # taken before ``_cond``, never under it
        self._journal_wake = threading.Event()  # the journal thread: apply it now
        # Committed blocks that found the write queue full, oldest first: queued when it
        # has room again, if they are still in RAM.
        self._late: deque[_Ik] = deque()
        # RAM positions for ``fair``. Candidates are positions whose every RAM member is
        # durable or has no RAM child: a superset of the evictable ones that leaves out
        # interior positions of RAM-only chains, so no victim walk scans them. Kept sorted
        # by touch order (least recently used first): one list over all, and one per
        # (model, tenant) a member is charged to.
        self._cand_all: list[tuple[int, _Pos]] = []
        self._cand_pair: dict[_Pair, list[tuple[int, _Pos]]] = {}
        self._cand_seq: dict[_Pos, int] = {}  # the touch number a candidate is listed under
        self._cand_pairs: dict[_Pos, list[_Pair]] = {}  # the pair lists it is in
        self._pos_tenants: dict[_Pos, dict[bytes, int]] = {}  # RAM members per tenant
        self._pos_used: dict[_Pos, float] = {}  # last use, wall clock (class idle)
        self._pos_seq: dict[_Pos, int] = {}  # touch order, to compare across pairs
        self._touches = itertools.count()
        self._saving: dict[bytes, int] = {}  # SAVING blocks per tenant (the RAM cap)
        # Staging (spec 4.2): every staging block in RAM, and the counts since start.
        self._staged: dict[_Ik, _Block] = {}
        self._staging_counts = {
            "save_refused": 0, "save_waited": 0, "write_dropped": 0, "released": 0,
        }  # fmt: skip
        self._staging_stalled = False  # a save's wait for room ran out (_staging_wait)
        self._staging_stall_warned = False
        self._staging_left_at = 0.0  # time.monotonic() a staging block last left RAM
        self._staging_off_warned = False  # S2's warning, once per time the tier is off
        # Reuse counters (spec 6): inert, read only by ``stats`` and ``top_reused`` (N1).
        self._reuse = ReuseBook(clock=self._clock)
        self._reuse_out: dict[tuple[Tier, _Pos], int] = {}  # bytes evicted so far, per tier
        # handle -> (request tag, tenant, tier of each loaded block), tagged loads only
        self._load_tags: dict[int, tuple[str, bytes, list[Tier]]] = {}
        self._label_rand = secrets.token_bytes(32)  # the label key while NVMe is off

        self._nvme_enabled = False
        self._nvme_off_logged = False
        self._nvme_used = 0  # bytes of segment files on disk (what the cap limits)
        # (ns id, segment) -> [age, bytes on disk]; oldest (smallest age) reclaimed first
        self._segs: dict[tuple[bytes, int], list[float]] = {}
        self._manifests: dict[bytes, Manifest] = {}
        self._data_key = b""
        self._writers: dict[bytes, SegmentWriter] = {}  # writer thread only
        self._cur_seg: dict[bytes, int] = {}  # writer thread only
        self._seg_floor: dict[bytes, int] = {}  # next segment number never below this
        if cfg.nvme_dir is not None and cfg.nvme_cap_bytes > 0:
            try:
                cfg.nvme_dir.mkdir(parents=True, exist_ok=True)
                self._data_key = load_or_create_data_key(cfg.nvme_dir)
                for d in sorted(cfg.nvme_dir.iterdir()):
                    ns_id = _ns_from_dirname(d.name)
                    if ns_id is not None and (d / MANIFEST_NAME).exists():
                        self._open_manifest(ns_id)
                self._nvme_enabled = True
            except _NVME_ERRORS as exc:
                self._nvme_off(exc)
            if self._nvme_enabled:
                self._attach_retired(cfg.nvme_dir)
                db, rows = self._read_reuse(cfg.nvme_dir)
                with self._cond:
                    self._adopt_reuse(db, rows)
                self.persist_reuse()

        # background jobs run in spans (the daemon's ops are spans of its own)
        for span_name, attr in (
            ("promote", "_promote"),
            ("nvme_write", "_write_through"),
            ("persist_journal", "_journal_drain"),
            ("persist_tenants", "_persist_tenants"),
            ("persist_reuse", "persist_reuse"),
        ):
            setattr(self, attr, self.timing.wrap(span_name, getattr(self, attr)))
        self._queue: queue.Queue[_Ik | None] = queue.Queue()  # bounded by _queue_room
        #: frames made ahead of their turn by a batching block codec (writer thread only):
        #: ``ik -> {group: (payload it was made from, frame)}`` (``_encode_ahead``)
        self._ahead: dict[_Ik, dict[str, tuple[bytes, bytes]]] = {}
        #: reclaim jobs, drained by the writer before it takes the next write (under ``_cond``)
        self._reclaims: deque[_ReclaimJob] = deque()
        # Watermark eviction (RAM): a thread that wakes when an allocation crosses the high
        # mark. NVMe's runs on the writer thread, which owns the segments.
        self._codec = self._pick_codec(cfg.compress)
        #: groups the engine put in a slot-frame namespace, as the writer saw them
        self._slot_stats: dict[str, int] = dict.fromkeys(
            ("blocks", "compressed_blocks", "invalid", "raw_bytes", "stored_bytes"), 0
        )
        self._slot_reasons: dict[str, int] = {}  # raw frames by the reason the engine gave
        self._slot_by_group: dict[str, dict[str, int]] = {}
        self._compress_stats: dict[str, int] = dict.fromkeys(
            ("blocks", "raw_record_bytes", "stored_record_bytes"), 0
        )
        #: records written by the transform their frame declared (``none``: whole block, or
        #: stored raw), and the bytes they would have taken uncompressed and took
        self._compress_by_transform: dict[str, dict[str, int]] = {}
        self._wm_wake = threading.Event()
        self._wm_stats: dict[str, float] = dict.fromkeys(
            ("ram_passes", "ram_evicted", "nvme_passes", "nvme_freed_bytes"), 0.0
        )
        self._wm_nvme_retry_at = 0.0
        self._thread = threading.Thread(target=self._writer_loop, name="lmw-kv-writer", daemon=True)
        self._thread.start()
        self._wm_thread = threading.Thread(
            target=self._watermark_loop, name="lmw-kv-watermark", daemon=True
        )
        self._wm_thread.start()
        if self._ram_budget == 0 and cfg.ram_bytes > 0:
            # The pool did not fit now. Engines that still map an earlier pool let go once
            # they notice its daemon is gone; the room they free is taken here, no restart.
            self._ram_retry = threading.Thread(
                target=self._ram_retry_loop, name="lmw-kv-ram-retry", daemon=True
            )
            self._ram_retry.start()
        # Applies the journal, so SQLite and file removals never slow the writer down.
        self._journal_thread = threading.Thread(
            target=self._journal_loop, name="lmw-kv-journal", daemon=True
        )
        self._journal_thread.start()

    def _clock(self) -> float:
        """The store clock (``cfg.clock``); every reading is kept for the counters."""
        now = self.cfg.clock()
        if now > self._clock_seen:
            self._clock_seen = now
        return now

    @property
    def _label_key(self) -> bytes:
        """The key of ``top_reused`` labels: the data key while NVMe is on."""
        return self._data_key if self._nvme_enabled and self._data_key else self._label_rand

    # ---- public API -------------------------------------------------------------

    def register_namespace(
        self,
        ns: Namespace,
        groups: dict[str, int],
        *,
        nvme: bool = True,
        owner: str = "",
        model: bytes = b"",
        role: str = "attention",
        rank: int = 0,
        staging: bool = False,
        slot_frames: bool = False,
        raw_bytes: dict[str, int] | None = None,
    ) -> bytes:
        """Register a namespace with its per-block bytes for each group; returns the ns id.

        ``slot_frames``: every group payload begins with a ``slotframe`` header (its size
        already includes the header's bytes) and may be shorter than the group; fixed by the
        first registration.

        ``nvme`` False keeps the namespace's blocks in RAM only: no write-through and no
        loads from NVMe. The namespace keeps every ``owner`` that registered it; NVMe is
        on only if every owner wants it (I3). The legacy owner ``""`` registering again
        sets its own flag again (the last one wins). ``model``, ``role`` and ``rank`` are
        fixed by the first registration; an empty ``model`` means the first 16 bytes of
        the namespace id. A later owner with another model joins as an owner only.

        ``staging`` asks for RAM only while a block is in flight (spec 4.2): the
        namespace is staging while it wants NVMe and every owner asked for it (S1).
        """
        if not groups:
            raise ValueError("a namespace needs at least one group")
        offsets: dict[str, int] = {}
        slot_bytes = 0
        for g, n in groups.items():
            if n <= 0 or len(g.encode("utf-8")) > 255:
                raise ValueError(f"bad group {g!r}: {n} bytes")
            offsets[g] = slot_bytes
            slot_bytes += _page_round(n)
        ns_id = namespace_id(ns)
        self.flush()  # a re-slab needs the write queue drained
        with self._cond:
            known = self._ns.get(ns_id)
            if known is not None:
                if known.groups != dict(groups):
                    raise ValueError("namespace registered again with different group sizes")
                if known.slot_frames != slot_frames:
                    raise ValueError("namespace registered again with a different payload format")
                info = known
            else:
                info = _Ns(
                    ns_id, dict(groups), offsets, slot_bytes, ram_ok=False, nvme=nvme,
                    model=model or ns_id[:MODEL_LEN], role=role, rank=rank,
                    block_size=int(ns.block_size), kv_dtype=str(ns.kv_dtype),
                    slot_frames=slot_frames,
                    raw_slot_bytes=sum(_page_round(n) for n in (raw_bytes or {}).values()),
                )  # fmt: skip
                self._ns[ns_id] = info
            info.owners[owner] = nvme
            info.staging_by[owner] = staging
            if owner:
                self._last_owner[info.model] = owner
            info.live = True
            self._calib_owners_refresh()
            late = self._set_nvme(info)
            if not info.ram_ok:
                info.ram_ok = self._fit_ram(info.slot_bytes)
        if late:
            self._open_late(ns_id)
        return ns_id

    def release_owner(self, owner: str) -> int:
        """Drop ``owner`` from every namespace; returns how many were left with no owner.

        Such a namespace is unregistered until it registers again: ``lookup`` is 0,
        ``begin_load`` is empty, ``begin_save`` refuses, and its blocks are class dead.
        """
        gone = 0
        late: list[bytes] = []
        with self._cond:
            for ns_id, info in self._ns.items():
                if owner not in info.owners:
                    continue
                del info.owners[owner]
                info.staging_by.pop(owner, None)
                if not info.owners:
                    info.live = False  # its NVMe flag stays: lru treats its blocks as before
                    gone += 1
                elif self._set_nvme(info):
                    late.append(ns_id)
            self._calib_owners_refresh()
        for ns_id in late:
            self._open_late(ns_id)
        return gone

    def lookup(self, ns_id: bytes, keys: Sequence[bytes]) -> int:
        """Number of leading keys stored in RAM or on NVMe.

        Takes no lock, so it never waits behind a save, an eviction, a reclaim or the
        writer: it reads the two in-memory indexes (``_ram``, and ``_nv`` for NVMe), each
        read one atomic dict lookup, and never SQLite. The answer is a snapshot per key:
        a block that leaves or lands while the keys are walked is counted as it was when
        its key was read, which is all a lookup ever promised (``begin_load`` decides,
        under the lock, and may return fewer blocks).
        """
        info = self._usable(ns_id)
        if info is None:
            return 0
        ram, nv, hidden = self._ram, self._nv, self._retired.peek
        nvme = self._nvme_enabled and info.nvme and ns_id in self._manifests
        whole = info.group_sizes
        n = 0
        for key in keys:
            ik = (ns_id, key)
            b = ram.get(ik)
            if b is not None:
                if b.state == _SAVING or (b.scope_tag and hidden(b.scope_tag)):
                    break
                if b.spec:  # a load may come for it: ``_spec_victim`` leaves it a while
                    b.matched = _mono()
            else:
                rec = nv.get(ik) if nvme else None
                if rec is None or rec.groups != whole:
                    break
                if rec.scope_tag and hidden(rec.scope_tag):
                    break
            n += 1
        lk = self._lk
        lk["queries"] += 1
        lk["queries_hit"] += 1 if n else 0
        lk["blocks_asked"] += len(keys)
        lk["blocks_untiered"] += n  # the plain lookup does not tell the tiers apart
        return n

    def lookup_tiers(self, ns_id: bytes, keys: Sequence[bytes]) -> list[int]:
        """``lookup`` with the tiers of the stored prefix (minor 6, no lock either):
        ``[n, ram_lead, ram_blocks, nvme_blocks, ram_bytes, nvme_bytes]``. ``ram_lead`` is
        the leading run of blocks in RAM; ``nvme_blocks`` are those only on NVMe. A block
        in RAM counts as RAM, even when it is on NVMe too. Bytes are the namespace's
        payload per block times the blocks."""
        info = self._usable(ns_id)
        if info is None:
            return [0, 0, 0, 0, 0, 0]
        ram, nv, hidden = self._ram, self._nv, self._retired.peek
        nvme = self._nvme_enabled and info.nvme and ns_id in self._manifests
        whole = info.group_sizes
        n = lead = in_ram = 0
        run = True
        for key in keys:
            ik = (ns_id, key)
            b = ram.get(ik)
            if b is not None:
                if b.state == _SAVING or (b.scope_tag and hidden(b.scope_tag)):
                    break
                if b.spec:  # a load may come for it: ``_spec_victim`` leaves it a while
                    b.matched = _mono()
                in_ram += 1
                if run:
                    lead += 1
            else:
                rec = nv.get(ik) if nvme else None
                if rec is None or rec.groups != whole:
                    break
                if rec.scope_tag and hidden(rec.scope_tag):
                    break
                run = False
            n += 1
        lk = self._lk
        lk["queries"] += 1
        lk["queries_hit"] += 1 if n else 0
        lk["blocks_asked"] += len(keys)
        lk["blocks_ram"] += in_ram
        lk["blocks_nvme"] += n - in_ram
        blk = sum(size for _, size in whole)
        return [n, lead, in_ram, n - in_ram, in_ram * blk, (n - in_ram) * blk]

    def lookup_many_tiers(
        self, queries: Iterable[tuple[bytes, Sequence[bytes]]]
    ) -> list[list[int]]:
        return [self.lookup_tiers(ns_id, keys) for ns_id, keys in queries]

    def lookup_many(self, queries: Iterable[tuple[bytes, Sequence[bytes]]]) -> list[int]:
        """``lookup`` for each (namespace id, keys) query, in order (no lock either)."""
        return [self.lookup(ns_id, keys) for ns_id, keys in queries]

    def begin_save(
        self,
        ns_id: bytes,
        key: bytes,
        parent: bytes,
        scope: bytes,
        *,
        tenant: bytes = b"",
        scope_tag: bytes = b"",
        pos: bytes = b"",
        depth: int | None = None,
        spec: bool = False,
        _deadline: list[float] | None = None,
    ) -> dict[str, int] | None:
        """Reserve a RAM slot for a new block: group -> byte offset, or None.

        ``tenant`` pays for the block, ``scope_tag`` names its isolation scope (empty
        for a sharing key) and ``pos`` is its position key (empty means ``key``). A save
        under a retired scope, or an isolated save while the retired set is unreadable,
        is refused; so is a save of a key already stored (retired or not).

        ``depth`` is the block's index in its prefix chain. Above 0 the save is refused
        unless the parent is stored in this namespace (RAM in any state, or the NVMe
        index) and not hidden; the check reads in-memory indexes only. ``None`` and 0
        skip it.

        ``spec`` (minor 12) marks a speculative block: it is given a slot only from spare
        RAM (nothing is evicted for it, the tenant's cap holds), it is never written to NVMe
        and it is the first block dropped when room is needed. Ignored in a staging
        namespace.
        """
        # of this save's wait for staging room, once it waits (one for a whole batch)
        deadline: list[float] = [] if _deadline is None else _deadline
        with self._cond:
            while True:  # every check again after a wait: the lock was let go
                info = self._usable(ns_id)
                ik = (ns_id, key)
                if info is None or self._hidden(scope_tag):
                    return None
                if ik in self._ram or self._nvme_whole(info, key):
                    held = self._ram.get(ik)
                    if held is not None and held.spec and not spec:
                        self._promote_spec(ik, held)
                    self._touch_stored(ik)
                    return None
                if info.staging and not self._staging_save_ok(info):
                    if self._staging_wait(info, deadline):
                        continue
                    self._staging_counts["save_refused"] += 1
                    return None
                pk = (ns_id, parent)
                if depth and not self._parent_stored(pk):
                    self._parent_refused += 1
                    return None
                self._add_child(pk)  # the parent is no longer a leaf while this block exists
                fair_before = self._losses["save_refused_fair"]
                spec = spec and not info.staging
                if info.staging:
                    slot = self._alloc(tenant, info.model, staging=True)
                elif spec:
                    slot = self._alloc_speculative(tenant)
                    if slot is None:
                        self._drop_child(pk)
                        self._spec_counts["refused"] += 1
                        return None
                else:
                    slot = self._alloc(tenant, info.model)
                if slot is None:
                    self._drop_child(pk)
                    if not info.staging and self._losses["save_refused_fair"] == fair_before:
                        self._losses["save_refused_noslot"] += 1
                    if info.staging:
                        if self._staging_wait(info, deadline):
                            continue
                        self._staging_counts["save_refused"] += 1
                    return None
                break
            b = _Block(
                slot, parent, scope, _SAVING, model=info.model, pos=pos or key,
                tenant=tenant, scope_tag=scope_tag, last_used=self._clock(),
                depth=-1 if depth is None else depth, staging=info.staging, spec=spec,
            )  # fmt: skip
            self._ram[ik] = b
            if spec:
                self._spec[ik] = None
            self._kids_add(ik, b)
            if b.staging:
                self._staged[ik] = b
            self._pos_add("ram", (b.model, b.pos), ik)
            self._lru_add((b.model, b.pos), tenant, b.last_used)
            if not b.staging:  # a transfer, not storage: no tenant cap or share (S8)
                self._saving[tenant] = self._saving.get(tenant, 0) + 1
            return self._offsets(info, slot)

    def begin_saves(self, blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, int] | None]:
        """``begin_save`` for every block of one engine step, in order, ``SAVE_HOLD_BLOCKS``
        per lock hold.

        Each block is a mapping of ``begin_save``'s arguments (``ns`` for the namespace
        id); the reply has one entry per block. Order matters: a block's parent must come
        before it (the parent check sees the blocks begun earlier in the same call: they
        are in the store, SAVING, between holds). Staging waits share one deadline, so a
        batch waits no longer than one block.
        """
        deadline: list[float] = []
        out: list[dict[str, int] | None] = []
        for i in range(0, len(blocks), SAVE_HOLD_BLOCKS):
            if i:
                time.sleep(0)  # let a waiting load have the lock
            with self._cond:
                for b in blocks[i : i + SAVE_HOLD_BLOCKS]:
                    kw = {k: v for k, v in b.items() if k not in ("ns", "key", "parent", "scope")}
                    out.append(
                        self.begin_save(
                            b["ns"],
                            b["key"],
                            b["parent"],
                            b.get("scope", b""),
                            _deadline=deadline,
                            **kw,
                        )
                    )
        return out

    def commit_saves(self, pairs: Iterable[tuple[bytes, bytes]]) -> None:
        """``commit_save`` for every (namespace id, key), ``SAVE_HOLD_BLOCKS`` per lock hold."""
        todo = list(pairs)
        for i in range(0, len(todo), SAVE_HOLD_BLOCKS):
            if i:
                time.sleep(0)
            with self._cond:
                for ns_id, key in todo[i : i + SAVE_HOLD_BLOCKS]:
                    self.commit_save(ns_id, key)

    def abort_saves(self, pairs: Iterable[tuple[bytes, bytes]]) -> None:
        """``abort_save`` for every (namespace id, key), in one lock hold."""
        with self._cond:
            for ns_id, key in pairs:
                self.abort_save(ns_id, key)

    def _touch_stored(self, ik: _Ik) -> None:
        """A save was offered for a block that is already stored (lock held). The engine computed it again, or served it from its own cache and is
        now building on it: either way it is in use, and the blocks saved next are its
        descendants. Without this its NVMe record keeps the age of its first save (a load
        is the only other use), its segment becomes the oldest while the chain under it
        grows, and the reclaim of that segment takes the whole chain (prefix closure) and,
        through the position's peers, the fresh blocks of every other namespace."""
        rec = self._nv.get(ik)
        if rec is None:
            return
        now = self._clock()
        if now - rec.last_used < DUP_TOUCH_MIN_S:
            return  # used a moment ago: nothing to tell the ranking or the manifest
        self._nv_touch(ik, now)
        self._touch_nvme(*ik)  # the manifest too: a restart must not make it old again
        self._losses["dup_save_touched"] += 1

    def _parent_stored(self, pk: _Ik) -> bool:
        """Is the parent block stored (RAM in any state, or NVMe) and not hidden?

        In-memory indexes only; the caller holds the lock.
        """
        b = self._ram.get(pk)
        if b is not None:
            return not self._hidden(b.scope_tag)
        rec = self._nv.get(pk) if self._nvme_on(pk[0]) else None
        return rec is not None and not self._hidden(rec.scope_tag)

    def commit_save(self, ns_id: bytes, key: bytes) -> None:
        """The slot holds the block: make it visible and queue its NVMe write."""
        with self._cond:
            ik = (ns_id, key)
            b = self._ram.get(ik)
            if b is None or b.state != _SAVING:
                return
            if not b.staging:
                self._unsaving(b.tenant)
            b.state = _VALID
            self._ram.move_to_end(ik)
            b.last_used = self._clock()
            self._lru_touch((b.model, b.pos), b.last_used)
            self._charge_ram(ik, b)
            self._reuse.saved((b.model, b.pos), b.tenant, b.depth, b.last_used)
            if b.spec:
                self._spec_counts["saved"] += 1
                return  # RAM only: never queued for NVMe
            self._queue_write(ik, b)

    def _queue_write(self, ik: _Ik, b: _Block) -> None:
        """Queue a committed block's NVMe write (lock held); with the queue full it waits
        in ``_late``. A staging block whose write cannot land is dropped."""
        ns_id = ik[0]
        if not self._nvme_on(ns_id):
            if b.staging:  # its write cannot land (S5)
                self._drop_staging(ik, b, "write_dropped")
            return
        try:
            if not self._queue_room():
                raise queue.Full
            self._queue.put_nowait(ik)
        except queue.Full:
            if b.staging:  # S3: aborted, never kept RAM-only
                log.debug("write-through queue full; a staging block is dropped")
                self._drop_staging(ik, b, "write_dropped")
                return
            # RAM only for now: written once the queue has room, if it is still here
            self._late.append(ik)
            b.late = True
            if len(self._late) > 4 * WRITE_QUEUE_MAX + 2 * len(self._ram):
                self._late = deque(k for k in self._late if k in self._ram)
            return
        b.queued = True

    def _queue_room(self) -> bool:
        """May one more block wait for its NVMe write? (lock held)"""
        pool = self._pool
        share = int(WRITE_QUEUE_SHARE * pool.slots_total) if pool is not None else 0
        return self._queue.qsize() < max(WRITE_QUEUE_MAX, share)

    def _queue_late(self) -> None:
        """Queue the blocks that found the queue full, oldest first, while it has room
        (lock held). One that left RAM meanwhile, or is on NVMe by now, is forgotten."""
        late = self._late
        now = time.monotonic()
        while late and self._queue_room():
            ik = late.popleft()
            b = self._ram.get(ik)
            if b is None or b.state != _VALID or b.queued or b.durable or b.staging:
                continue
            if b.retry_after > now:  # a retry not due yet
                late.appendleft(ik)
                break
            if not self._nvme_on(ik[0]):
                continue
            self._queue.put_nowait(ik)
            b.queued = True
            b.late = False
            self._cand_refresh((b.model, b.pos))

    def abort_save(self, ns_id: bytes, key: bytes) -> None:
        """Give back a slot from ``begin_save`` that will never be committed."""
        with self._cond:
            ik = (ns_id, key)
            b = self._ram.get(ik)
            if b is not None and b.state == _SAVING:
                self._remove(ik, b)
                if b.staging:
                    self._staging_room()

    def begin_load(
        self, ns_id: bytes, keys: Sequence[bytes], *, tenant: bytes = b"", tag: str = ""
    ) -> LoadHandle:
        """Pin the leading stored keys in RAM (promoting NVMe-only ones first).

        ``slots`` holds group -> offset per pinned key, stopping at the first key
        that cannot be loaded, so it may be shorter than ``keys``. Release exactly
        these pins with ``end_load(handle.id)``. A non-empty ``tenant`` takes over the
        charge of every loaded position, in RAM and on NVMe ("last user pays").
        ``tag`` names the request: each returned position counts one load per tag (one
        per call without a tag), and only a tagged load can count a reload.
        """
        with self._cond:
            info = self._usable(ns_id)
            handle_id = next(self._load_ids)
        handle = LoadHandle(handle_id, [])
        if info is None:
            return handle
        pinned: list[tuple[_Ik, _Block]] = []
        tiers: list[Tier] = []
        with self._cond:
            self._loads[handle_id] = pinned  # recorded as pins are taken
            if tag:
                self._load_tags[handle_id] = (tag, tenant, tiers)
        started: list[tuple[bytes, tuple[dict[str, int], _Block, bool] | _Pending]] = []

        def settle() -> bool:
            """Finish the started loads in order. False once one is a miss: the loads
            after it are undone, as the serial loop would never have started them."""
            todo = list(started)
            started.clear()
            ok = True
            try:
                while todo:
                    key, it = todo.pop(0)
                    got = self._finish(it, keep=ok) if isinstance(it, _Pending) else it
                    if got is None:
                        ok = False
                    elif not ok:  # loaded after a miss: not part of this load
                        self._unpin((info.ns_id, key), got[1])
                    else:
                        offsets, b, promoted = got
                        handle.slots.append(offsets)
                        handle.nvme_blocks += promoted
                        with self._cond:
                            pinned.append(((info.ns_id, key), b))
                            tiers.append("nvme" if promoted else "ram")
                            self._reuse.loaded((b.model, b.pos), tag)
                            if b.spec:  # a per-chunk snapshot earned its RAM
                                self._spec_counts["loaded"] += 1
            finally:
                started.extend(todo)  # on a raise: the caller undoes what is left
            return ok

        try:
            self._tls.defer = self._parallel(info, keys)
            try:
                i = 0
                while i < len(keys):
                    key = keys[i]
                    if (
                        started
                        and self._settle_first(info, key, tenant, len(started))
                        and not settle()
                    ):
                        break
                    if not started:  # nothing in flight: a run of RAM hits in one lock hold
                        n = self._pin_ram_run(info, keys, i, tenant, tag, handle, pinned, tiers)
                        if n:
                            i += n
                            continue
                    # Two arguments when there is no tenant: step 1's call, exactly.
                    got = self._load_one(info, key, tenant) if tenant else self._load_one(info, key)
                    if got is None:
                        break
                    started.append((key, got))
                    i += 1
            finally:
                self._tls.defer = False
            settle()
        except BaseException:
            for key, it in started:  # never finished: undo (no promotion stays PROMOTING)
                if isinstance(it, _Pending):
                    self._finish(it, keep=False)
                else:
                    self._unpin((info.ns_id, key), it[1])
            self.end_load(handle_id)  # the caller never sees this handle: free its pins
            raise
        finally:
            if tenant:
                # Not on the load path: a journal drain here waits for the manifest
                # (1-6 s when saturated). The journal thread persists them, rows first.
                if self._tenant_dirty:
                    self._journal_wake.set()
        if not pinned:
            with self._cond:
                self._loads.pop(handle_id, None)
                self._load_tags.pop(handle_id, None)
        return handle

    def _pin_ram_run(
        self,
        info: _Ns,
        keys: Sequence[bytes],
        start: int,
        tenant: bytes,
        tag: str,
        handle: LoadHandle,
        pinned: list[tuple[_Ik, _Block]],
        tiers: list[Tier],
    ) -> int:
        """``begin_load``'s RAM hits from ``keys[start]`` on, pinned and recorded in one lock
        hold (at most ``RAM_RUN_MAX``): how many. Exactly what ``_load_one`` and ``settle``
        do for each, without the three lock round trips per block (a long prompt's load
        held and waited for the lock thousands of times). Stops at the first key that is
        not a VALID, visible RAM block: the caller's path takes that one."""
        n = 0
        with self._cond:
            if self._usable(info.ns_id) is None:
                return 0
            now = self._clock()
            for key in keys[start : start + RAM_RUN_MAX]:
                ik = (info.ns_id, key)
                b = self._ram.get(ik)
                if b is None or b.state != _VALID or self._hidden(b.scope_tag):
                    break
                b.pins += 1
                self._ram.move_to_end(ik)
                b.last_used = now
                self._lru_touch((b.model, b.pos), now)
                self._nv_touch(ik, now)
                if tenant:
                    self._take_charge(b, tenant)
                handle.slots.append(self._offsets(info, b.slot))
                pinned.append((ik, b))
                tiers.append("ram")
                self._reuse.loaded((b.model, b.pos), tag)
                if b.spec:
                    self._spec_counts["loaded"] += 1
                n += 1
        return n

    def end_load(self, handle_id: int, *, used: bool | None = None) -> None:
        """Release one ``begin_load``'s pins; an unknown or ended handle is a no-op.

        A staging block whose last pin this was leaves RAM unless it still waits for
        its write (S4 to S6). ``used`` True (the adapter copied every slot and checked
        the file) counts a reload of each loaded position, once per request tag, after
        the pins are released; None or False counts nothing more.
        """
        with self._cond:
            pinned = self._loads.pop(handle_id, None)
            tagged = self._load_tags.pop(handle_id, None)
            if pinned is None:
                log.debug("end_load: unknown or already ended handle %d", handle_id)
                return
            for ik, b in pinned:
                b.pins -= 1
                if b.staging:
                    self._staging_settle(ik, b)
            if used is True and tagged is not None:
                tag, tenant, tiers = tagged
                now = self._clock_seen
                for (_, b), tier in zip(pinned, tiers, strict=True):
                    self._reuse.reloaded((b.model, b.pos), tag, tenant, tier, now)

    def _calib_owners_refresh(self) -> None:
        """Lock held: the maps ``calib_owner`` reads without it (each swapped whole)."""
        self._ns_owner = {
            ns_id: next(iter(i.owners)) for ns_id, i in self._ns.items() if len(i.owners) == 1
        }
        live = {o for i in self._ns.values() if i.live for o in i.owners}
        self._single_owner = next(iter(live)) if len(live) == 1 else ""

    def calib_owner(self, owner: str = "", ns_id: bytes | None = None) -> str:
        """Whose cost model a sample or a question belongs to: ``owner`` when given, else
        the owner of ``ns_id`` when it has one, else the one model this store serves, else
        ``""`` (the shared model). An older client names no owner; with one model loaded,
        as on a single-model node, its samples still reach that model's line.

        Takes no lock (``lookup_many`` answers while a save holds it): it reads two maps
        that registration and ``release_owner`` replace whole."""
        if owner:
            return owner
        if ns_id is not None:
            got = self._ns_owner.get(ns_id)
            if got is not None:
                return got
        return self._single_owner

    def record_hits(
        self,
        tag: str,
        ram_tokens: int,
        nvme_tokens: int,
        load_s: float,
        *,
        tenant: bytes = b"",
        owner: str = "",
    ) -> None:
        with self._cond:
            owner = self.calib_owner(owner)
            h = self._hits.pop(tag, None) or {"ram_tokens": 0, "nvme_tokens": 0, "load_s": 0.0}
            h["ram_tokens"] += ram_tokens
            h["nvme_tokens"] += nvme_tokens
            h["load_s"] += load_s
            self._hits[tag] = h
            while len(self._hits) > HITS_MAX:
                self._hits.popitem(last=False)
            t = self._tenant(tenant)
            t.ram_tokens += ram_tokens
            t.nvme_tokens += nvme_tokens
        self.calib.record_load(ram_tokens, nvme_tokens, load_s, owner)  # its own lock

    def pop_hits(self, tag: str) -> dict[str, Any] | None:
        with self._cond:
            return self._hits.pop(tag, None)

    def retire_scopes(self, tags: Iterable[bytes]) -> int:
        """Retire isolation scope tags for good; returns how many were new.

        Their blocks are never found, loaded or saved again, and are class dead. The
        set is in memory at once and on disk while NVMe is on (idempotent).
        """
        return self._retired.add(list(tags))  # its own lock; never under ``_cond``

    def top_reused(
        self, model: bytes | None, tenant: bytes | None, view: str, n: int
    ) -> list[dict[str, Any]]:
        """The most reloaded stored positions as label rows (``reuse.ReuseBook.top``).

        ``view`` is ``admin`` (every reload; ``tenant`` filters by who is charged) or
        ``holder`` (``tenant``'s own reloads only). Rows carry a label, never a key.
        """
        if view not in ("admin", "holder"):
            raise ValueError(f"unknown view {view!r}")
        with self._cond:
            return self._reuse.top(
                model, tenant, "admin" if view == "admin" else "holder", n, self._label_key,
                _LiveView(self), self._reuse_dead, self._reuse_charged,
            )  # fmt: skip

    def usage(self, tier: Tier) -> dict[tuple[bytes, bytes], int]:
        """Bytes per ``(model, tenant)`` in ``tier``, by position; dead blocks excluded."""
        with self._cond:
            return self._usage(tier)

    def set_policy(self, policy: Policy) -> None:
        """Switch the eviction policy; the next victim is chosen by it."""
        with self._cond:
            self._policy = policy
            self._rank_dirty.update(self._segs)  # shares and idle limits may have changed

    def enable_nvme(
        self, nvme_dir: Path, cap_bytes: int | None = None, cap_note: str | None = None
    ) -> bool:
        """Turn the NVMe tier on after start; True when it is on.

        For a daemon that started RAM-only because another daemon held the directory's
        lock (or its guards refused the directory), once it may use it. Blocks committed
        before stay RAM-only. A store whose NVMe tier was switched off by an error stays
        off. The manifests are read outside the lock; scopes retired while RAM-only are
        written to the new retired file. ``cap_bytes`` (with ``cap_note``) is the cap in
        force from now on: the daemon clamps it to the disk's room.
        """
        with self._enable_lock:
            with self._cond:
                if self._nvme_enabled or self._nvme_off_logged or self.cfg.nvme_cap_bytes <= 0:
                    return self._nvme_enabled
                if cap_bytes is not None:
                    self._nvme_cap_asked = self.cfg.nvme_cap_bytes  # unclamped while off
                    self.cfg.nvme_cap_bytes = cap_bytes
                    self.cfg.nvme_cap_note = cap_note
                wanted = [ns_id for ns_id, info in self._ns.items() if self._wants_nvme(info)]
            opened: list[_Opened] = []
            try:
                nvme_dir.mkdir(parents=True, exist_ok=True)
                self.cfg.nvme_dir = nvme_dir  # read only once the tier is on
                data_key = load_or_create_data_key(nvme_dir)
                for d in sorted(nvme_dir.iterdir()):
                    ns_id = _ns_from_dirname(d.name)
                    if ns_id is not None and (d / MANIFEST_NAME).exists():
                        opened.append(self._read_manifest(ns_id))
                have = {o.ns_id for o in opened}
                for ns_id in wanted:
                    if ns_id not in have:
                        opened.append(self._read_manifest(ns_id))
            except _NVME_ERRORS as exc:
                for o in opened:
                    o.manifest.close()
                with self._cond:
                    self._nvme_off(exc)
                return False
            # Before the tier shows as on: the daemon sees "on" as done (its lock retry).
            self._attach_retired(nvme_dir)
            reuse_db, reuse_rows = self._read_reuse(nvme_dir)
            with self._cond:
                self._data_key = data_key
                for o in opened:
                    self._install(o)
                self._nvme_enabled = True
                self._nvme_error = None
                self._adopt_reuse(reuse_db, reuse_rows)
                self._staging_off_warned = False  # a later switch off warns again (S2)
                # Registered meanwhile: NVMe waits for its manifest (never a write without).
                late = [ns_id for ns_id, info in self._ns.items() if self._set_nvme(info)]
            for ns_id in late:
                self._open_late(ns_id)
            self.persist_reuse()  # the file now matches the positions on NVMe
            return self._nvme_enabled

    def set_nvme_error(self, reason: str | None) -> None:
        """Why the NVMe tier is off (a daemon guard refused the directory), for ``stats``."""
        with self._cond:
            if not self._nvme_enabled:
                self._nvme_error = reason

    def pool_error(self) -> str | None:
        """Why there is no RAM pool, or None. Lock-free, like ``ram_bytes``."""
        return self._pool_error

    def ram_bytes(self) -> int:
        """Size of the RAM file (the budget before the first namespace).

        Lock-free and cheap: ``hello`` answers on the daemon's event loop with it, so the
        api's liveness check sees a live daemon even while every worker thread is busy
        (two plain attribute reads; the pool's size never changes once it exists).
        """
        pool = self._pool
        return pool.size_bytes if pool is not None else self._ram_budget

    def _ram_pack_stats(self) -> dict[str, Any]:
        """What the RAM tier holds in blocks now and what it would hold if the engines' blocks
        took their raw size (a namespace says it in ``raw_bytes``): the gain of RAM packing."""
        pool = self._pool
        if pool is None:
            return {}
        raw = max((i.raw_slot_bytes for i in self._ns.values() if i.live), default=0)
        cap = pool.size_bytes // raw if raw > pool.slot_bytes else pool.slots_total
        return {
            "slot_bytes": pool.slot_bytes,
            "raw_slot_bytes": raw or pool.slot_bytes,
            "blocks_capacity": pool.slots_total,
            "blocks_capacity_unpacked": max(cap, 0) if raw else pool.slots_total,
            "blocks_used": pool.slots_total - pool.slots_free(),
        }

    def _gauges(self, full: bool = False) -> dict[str, Any]:
        """Queue depths and RAM slots right now, without the store lock (best effort).

        ``full`` also counts the evictable slots, which walks the RAM index: it takes the
        lock only if it can get it at once, so a stall is never made worse by reporting it."""
        pool = getattr(self, "_pool", None)
        out: dict[str, Any] = {
            "slots_free": pool.slots_free() if pool is not None else 0,
            "slots_total": pool.slots_total if pool is not None else 0,
            "write_queue": self._queue.qsize() if hasattr(self, "_queue") else 0,
            "journal_pending": len(getattr(self, "_journal", ())),
            "saves_in_flight": sum(getattr(self, "_saving", {}).values()),
        }
        workers = getattr(self, "_promoters", None)
        wq = getattr(workers, "_work_queue", None)
        out["promote_queue"] = wq.qsize() if wq is not None else 0
        if full:
            evictable: int | None = None
            if self._cond.acquire(timeout=0.05):
                try:
                    evictable = sum(
                        1
                        for b in self._ram.values()
                        if b.state == _VALID and not b.pins and not b.queued
                    )
                finally:
                    self._cond.release()
            out["slots_evictable"] = evictable
        return out

    # ---- keep-warm pins (minor 9) --------------------------------------------------------

    def pin(
        self,
        ns_id: bytes,
        keys: Sequence[bytes],
        *,
        tenant: bytes = b"",
        ttl_s: float,
        preload: bool = False,
    ) -> dict[str, Any]:
        """Keep the stored blocks among ``keys`` where they are for ``ttl_s`` seconds.

        A RAM block cannot be evicted while pinned (it is charged to ``tenant``, as a load
        would charge it); a block only on NVMe keeps its segment out of the reclaim order
        until every unpinned segment is gone. ``ttl_s`` is clamped to the policy's
        ``pin_max_ttl_s`` and a pin that is asked again is extended, never shortened;
        ``ttl_s`` 0 releases the pins of these keys. ``preload`` also starts promoting
        NVMe-only blocks into RAM (``prefetch``: never evicts, so it may do nothing).

        Limits, in bytes per tier: all pins together at most ``policy.pin_max_pct`` of the
        tier, and each tenant at most its weighted part of that (``fair.pin_limit``), bounded
        by its own hard cap. The walk stops at the first block a limit refuses (a later block
        of a prefix is no use without it). Returns the counts: ``pinned`` (blocks now
        pinned among the keys, new or extended), ``ram``, ``nvme``, ``missing`` (not stored
        in an enabled tier, which also stops the walk), ``refused`` (by a limit or because
        pins are off), ``preload_queued``, and the tenant's and total pinned bytes."""
        out: dict[str, Any] = {
            "pinned": 0, "ram": 0, "nvme": 0, "missing": 0, "refused": 0, "released": 0,
            "preload_queued": 0,
        }  # fmt: skip
        book = self._pinbook
        with self._cond:
            self._pin_sweep_locked()
            book.counts["requests"] += 1
            info = self._ns.get(ns_id)
            if info is None or not info.live:
                out["missing"] = len(keys)
                return self._pin_fill(out, tenant)
            if ttl_s <= 0:
                for key in keys:
                    out["released"] += self._pin_drop((ns_id, key))
                book.counts["released"] += out["released"]
                return self._pin_fill(out, tenant)
            pol = self._policy
            if pol.pin_max_pct <= 0:
                book.counts["refused_off"] += 1
                out["refused"] = len(keys)
                return self._pin_fill(out, tenant)
            expiry = self.cfg.clock() + min(float(ttl_s), pol.pin_max_ttl_s)
            for i, key in enumerate(keys):
                ik = (ns_id, key)
                got = self._pin_one(info, ik, tenant, expiry)
                if got == "ok":
                    out["pinned"] += 1
                    out["ram" if book.get("ram", ik) is not None else "nvme"] += 1
                    continue
                out["missing" if got == "missing" else "refused"] = len(keys) - i
                if got == "refused":
                    out["refused_reason"] = self._pin_why.removeprefix("refused_")
                    out["needed_bytes"] = sum(self._pin_size(ns_id, k) for k in keys[i:])
                break
        if preload and out["pinned"]:
            out["preload_queued"] = self.prefetch(ns_id, keys, tenant=tenant)
        with self._cond:
            return self._pin_fill(out, tenant)

    def note_session(
        self, session: bytes, tenant: bytes, ns_id: bytes, tips: Sequence[bytes]
    ) -> None:
        """Remember where a session's stored prefix ends (``tips``: keys of one namespace's
        chain, the deepest last) so ``pin_session`` can find it. At most ``SESSIONS_MAX`` are
        kept, the least recently noted going first; nothing is stored about the session but
        its tag and those keys."""
        with self._cond:
            self._sessions[session] = (tenant, ns_id, tuple(tips)[-16:])
            self._sessions.move_to_end(session)
            while len(self._sessions) > SESSIONS_MAX:
                self._sessions.popitem(last=False)

    def pin_session(
        self, session: bytes, ns_hint: bytes, *, tenant: bytes, ttl_s: float, preload: bool = False
    ) -> dict[str, Any]:
        """``pin`` for the prefix last noted for ``session`` (the tag of ``scopes.session_tag``):
        from the deepest noted key that is still stored, up its parents to the first block,
        pinned from the first block on. ``session_known`` False when nothing was noted under the
        tag for this ``tenant``. ``ns_hint`` is ignored (the noted namespace is used)."""
        del ns_hint
        with self._cond:
            noted = self._sessions.get(session)
            if noted is None or noted[0] != tenant:  # another tenant's tag is no tag
                out = self._pin_fill(
                    {"pinned": 0, "ram": 0, "nvme": 0, "missing": 0, "refused": 0, "released": 0,
                     "preload_queued": 0}, tenant)  # fmt: skip
                out["session_known"] = False
                return out
            self._sessions.move_to_end(session)
            _, ns_id, tips = noted
            chain: list[bytes] = []
            for tip in reversed(tips):  # the deepest key that is still stored
                chain = self._chain_to_root(ns_id, tip)
                if chain:
                    break
        out = self.pin(ns_id, chain, tenant=tenant, ttl_s=ttl_s, preload=preload)
        out["session_known"] = True
        out["chain_blocks"] = len(chain)
        if not chain:
            out["missing"] = 1
        return out

    def _chain_to_root(self, ns_id: bytes, tip: bytes) -> list[bytes]:
        """The keys from the first stored block down to ``tip`` (lock held); empty when ``tip``
        is not stored. A walk stops at a missing parent, so a prefix cut short by an eviction
        gives the part that is left, ending at ``tip``."""
        out: list[bytes] = []
        key = tip
        for _ in range(PIN_CHAIN_MAX):
            ik = (ns_id, key)
            b = self._ram.get(ik)
            rec = self._nv.get(ik) if self._nvme_enabled else None
            parent = b.parent if b is not None and b.state == _VALID else (
                rec.parent if rec is not None else None)  # fmt: skip
            if parent is None:
                break
            out.append(key)
            key = parent
        out.reverse()
        return out

    def _pin_size(self, ns_id: bytes, key: bytes) -> int:
        """Bytes this block would add to the pins (lock held; the block itself, not its peers
        in other groups): 0 for one that is gone or already pinned."""
        ik = (ns_id, key)
        if self._pinbook.get("ram", ik) is not None or self._pinbook.get("nvme", ik) is not None:
            return 0
        b = self._ram.get(ik)
        if b is not None and b.state == _VALID:
            pool = self._pool
            return int(b.charged or (pool.slot_bytes if pool is not None else 0))
        rec = self._nv.get(ik) if self._nvme_enabled else None
        return int(rec.nbytes) if rec is not None else 0

    def _pin_fill(self, out: dict[str, Any], tenant: bytes) -> dict[str, Any]:
        out["tenant_ram_bytes"] = self._pinbook.of("ram", tenant)
        out["tenant_nvme_bytes"] = self._pinbook.of("nvme", tenant)
        out["ram_bytes"] = self._pinbook.total("ram")
        out["nvme_bytes"] = self._pinbook.total("nvme")
        # What the limits are right now (they follow the pool: a smaller pool after a restart
        # gives smaller limits), so a refusal can be read against them.
        pol = self._policy
        for tier in ("ram", "nvme"):
            cap = self._capacity(tier)
            out[f"{tier}_limit_bytes"] = pin_budget(pol, cap)
            out[f"tenant_{tier}_limit_bytes"] = pin_limit(
                pol, tier, cap, tenant, self._pinbook.holders(tier)
            )
        return out

    def _pin_one(self, info: _Ns, ik: _Ik, tenant: bytes, expiry: float) -> str:
        """Pin one block and the other members of its position (the same prompt block in the
        other groups and ranks, which a match needs as well), lock held: ``ok``, ``missing`` or
        ``refused`` for the block itself; a refused or absent member makes it ``refused``."""
        got = self._pin_member(info, ik, tenant, expiry)
        if got != "ok":
            return got
        b, rec = self._ram.get(ik), self._nv.get(ik)
        pos = (b.model, b.pos) if b is not None else (rec.model, rec.pos) if rec else None
        if pos is None:
            return "ok"
        members = self._positions["ram"].get(pos, set()) | self._positions["nvme"].get(pos, set())
        for other in sorted(members - {ik}):
            oinfo = self._ns.get(other[0])
            if oinfo is None or not oinfo.live:
                continue
            if self._pin_member(oinfo, other, tenant, expiry) == "refused":
                return "refused"
        return "ok"

    def _pin_member(self, info: _Ns, ik: _Ik, tenant: bytes, expiry: float) -> str:
        """Pin one block in the tier it is in (lock held): ``ok``, ``missing`` or ``refused``."""
        book = self._pinbook
        b = self._ram.get(ik)
        if b is not None and b.state == _VALID and not b.staging and not self._hidden(b.scope_tag):
            pin = book.get("ram", ik)
            if pin is not None and pin.block is b:
                pin.expiry = max(pin.expiry, expiry)
                book.counts["extended"] += 1
                return "ok"
            pool = self._pool
            assert pool is not None
            nbytes = b.charged or pool.slot_bytes
            why = self._pin_refusal("ram", tenant, nbytes)
            if why:
                book.counts[why] += 1
                self._pin_why = why
                return "refused"
            b.pins += 1
            book.add("ram", ik, Pin(expiry, tenant, nbytes, block=b))
            book.counts["pinned_blocks"] += 1
            if tenant:
                self._take_charge(b, tenant)
            self._ram.move_to_end(ik)
            b.last_used = self._clock()
            self._lru_touch((b.model, b.pos), b.last_used)
            return "ok"
        rec = self._nv.get(ik) if self._nvme_enabled else None
        if rec is None or not self._nvme_whole(info, ik[1]) or self._hidden(rec.scope_tag):
            return "missing"
        pin = book.get("nvme", ik)
        if pin is not None:
            pin.expiry = max(pin.expiry, expiry)
            book.counts["extended"] += 1
            return "ok"
        why = self._pin_refusal("nvme", tenant, rec.nbytes)
        if why:
            book.counts[why] += 1
            self._pin_why = why
            return "refused"
        segs = tuple(rec.segments)
        book.add("nvme", ik, Pin(expiry, tenant, rec.nbytes, segments=segs))
        book.counts["pinned_blocks"] += 1
        for seg in segs:
            k = (ik[0], seg)
            self._pin_segs[k] = self._pin_segs.get(k, 0) + 1
            self._rank_dirty.add(k)
        if tenant:
            ghost = SimpleNamespace(model=rec.model, pos=rec.pos, last_used=rec.last_used)
            self._take_charge(ghost, tenant)  # type: ignore[arg-type]
        self._nv_touch(ik, self._clock())
        return "ok"

    def _pin_refusal(self, tier: str, tenant: bytes, nbytes: int) -> str:
        """Why one more pinned block of ``nbytes`` is refused, or ``""`` (lock held)."""
        book, pol = self._pinbook, self._policy
        capacity = self._capacity("ram" if tier == "ram" else "nvme")
        if capacity <= 0 or pol.pin_max_pct <= 0:
            return "refused_off"
        floor = pin_floor(pol, capacity)
        # One floor of the budget stays free for a tenant that holds less than its floor, so
        # the tenants that pinned first cannot leave a newcomer nothing.
        reserve = floor if book.of(tier, tenant) + nbytes > floor else 0
        if book.total(tier) + nbytes > pin_budget(pol, capacity) - reserve:
            return "refused_global"
        limit = pin_limit(pol, tier, capacity, tenant, book.holders(tier))
        if book.of(tier, tenant) + nbytes > limit:
            return "refused_tenant"
        return ""

    def _pin_drop(self, ik: _Ik) -> int:
        """Release this block's pins in both tiers (lock held); how many it had."""
        n = 0
        for tier in PinBook.TIERS:
            pin = self._pinbook.remove(tier, ik)
            if pin is None:
                continue
            n += 1
            if pin.block is not None:
                pin.block.pins = max(0, pin.block.pins - 1)
            for seg in pin.segments:
                k = (ik[0], seg)
                left = self._pin_segs.get(k, 0) - 1
                if left > 0:
                    self._pin_segs[k] = left
                else:
                    self._pin_segs.pop(k, None)
                self._rank_dirty.add(k)
        return n

    def _pin_sweep(self) -> None:
        now = self.cfg.clock()
        if now < self._pin_next or not len(self._pinbook):
            return
        with self._cond:
            self._pin_sweep_locked(now)
            self._pin_next = now + PIN_SWEEP_S

    def _pin_sweep_locked(self, now: float | None = None) -> None:
        """Release the pins that are due, and forget those whose block is gone (lock held)."""
        book = self._pinbook
        now = self.cfg.clock() if now is None else now
        for _tier, ik, _pin in book.due(now):
            if self._pin_drop(ik):
                book.counts["expired"] += 1
        for ik, pin in book.items("ram"):
            if self._ram.get(ik) is not pin.block:  # evicted by a path that ignores pins
                self._pin_drop(ik)
                book.counts["stale"] += 1
        for ik, _pin in book.items("nvme"):
            if ik not in self._nv:
                self._pin_drop(ik)
                book.counts["stale"] += 1

    def _pin_stats(self) -> dict[str, Any]:
        """``stats.pins`` (lock held)."""
        self._pin_sweep_locked()
        book, pol = self._pinbook, self._policy
        return {
            "max_pct": pol.pin_max_pct,
            "max_ttl_s": pol.pin_max_ttl_s,
            "ram_bytes": book.total("ram"),
            "nvme_bytes": book.total("nvme"),
            "ram_blocks": book.blocks("ram"),
            "nvme_blocks": book.blocks("nvme"),
            "ram_limit_bytes": pin_budget(pol, self._capacity("ram")),
            "nvme_limit_bytes": pin_budget(pol, self._capacity("nvme")),
            "floor_ram_bytes": pin_floor(pol, self._capacity("ram")),
            "tenants": len(book.holders("ram").keys() | book.holders("nvme").keys()),
            **book.counts,
        }

    def record_shadow(
        self,
        lookups: int,
        lookups_missed: int,
        matched_tokens: int,
        hypothetical_tokens: int,
        chunk_tokens: int,
        feature_on: bool,
    ) -> None:
        """Add the scheduler's counts: what its lookups matched, and what they would have
        matched had window groups been stored at every ``chunk_tokens`` boundary (an
        estimate; see ``SchedulerLogic._note_shadow``). Negative figures are ignored."""
        with self._shadow_lock:
            sh = self._shadow
            sh["lookups"] += max(lookups, 0)
            sh["lookups_missed"] += max(lookups_missed, 0)
            sh["matched_tokens"] += max(matched_tokens, 0)
            sh["hypothetical_tokens"] += max(hypothetical_tokens, 0)
            sh["chunk_tokens"] = max(chunk_tokens, 0)
            sh["feature_on"] = bool(feature_on)

    def _shadow_stats(self) -> dict[str, Any]:
        with self._shadow_lock:
            sh = dict(self._shadow)
        sh["resumable_tokens_missed"] = max(
            int(sh["hypothetical_tokens"]) - int(sh["matched_tokens"]), 0
        )
        return sh

    def stats(self) -> dict[str, Any]:
        with self._cond:
            pool = self._pool
            ram_only = sum(
                1
                for ik, b in self._ram.items()
                if b.state == _VALID and not (b.durable and self._nvme_on(ik[0]))
            )
            nvme_blocks = len(self._nv) if self._nvme_enabled else 0  # no table scan
            out: dict[str, Any] = {
                "ram_bytes": pool.size_bytes if pool is not None else self._ram_budget,
                "ram_used": (
                    (pool.slots_total - pool.slots_free()) * pool.slot_bytes if pool else 0
                ),
                "nvme_used": self._nvme_used if self._nvme_enabled else 0,
                "nvme_enabled": self._nvme_enabled,
                "blocks": ram_only + nvme_blocks,
                "evictions": self._evictions,
                "nvme_evictions": self._nvme_evictions,
                "calibration": self.calib.snapshot(self.calib_owner()),
                "timings": self.timing.snapshot(),
                "reclaim": {k: round(v, 3) for k, v in self._reclaim_stats.items()},
                "losses": {
                    **{k: round(v, 3) for k, v in self._losses.items()},
                    "parent_refused": self._parent_refused,
                },
                "journal": {k: round(v, 3) for k, v in self._journal_stats.items()},
                "policy": self._policy.mode,
                "prefetch": dict(self._prefetch_counts),
                "speculative": {
                    **self._spec_counts,
                    "ram_blocks": len(self._spec),
                },
                "shadow": self._shadow_stats(),
                "lookups": dict(self._lk),
                "pins": self._pin_stats(),
                "compress": {
                    "codec": self._codec,
                    "ram_pack": self._ram_pack_stats(),
                    "engine_side": {
                        **self._slot_stats,
                        "raw_reasons": dict(self._slot_reasons),
                        "by_group": {g: dict(v) for g, v in self._slot_by_group.items()},
                    },
                    **self._compress_stats,
                    **({"codec_stats": cs} if (cs := self._codec_stats(self._codec)) else {}),
                    "by_transform": {k: dict(v) for k, v in self._compress_by_transform.items()},
                },
                "watermark": {
                    "ram_high_pct": self._policy.ram_high_pct,
                    "ram_low_pct": self._policy.ram_low_pct,
                    "nvme_high_pct": self._policy.nvme_high_pct,
                    "nvme_low_pct": self._policy.nvme_low_pct,
                    **{k: round(v, 3) for k, v in self._wm_stats.items()},
                },
                # Wall time the store started: every count below is since then.
                "started_at": self._opened_at,
                "nvme_cap_bytes": self._nvme_cap_asked if self._nvme_enabled else 0,
                # The start guards: why a tier is off, and the cap in force.
                "pool_error": self._pool_error,
                "nvme_error": None if self._nvme_enabled else self._nvme_error,
                "nvme_cap_effective_bytes": self.cfg.nvme_cap_bytes if self._nvme_enabled else 0,
                "nvme_cap_note": self.cfg.nvme_cap_note if self._nvme_enabled else None,
                # The retired set (lock order: _cond, then its own lock, as _hidden).
                "retired_scopes": len(self._retired),
                "isolation_refused": self._retired.isolation_refused,
                "parent_refused": self._parent_refused,
                "retired_persist_degraded": self._retired.persist_degraded,
                "staging": {
                    "namespaces": sum(1 for i in self._ns.values() if i.live and i.staging),
                    "in_flight": len(self._staged),
                    **self._staging_counts,
                },
            }
            reuse = self._reuse.report(_LiveView(self), self._reuse_dead, self._reuse_charged)
            out["reuse"] = reuse["store"]
            out.update(self._attribution_stats(reuse))
            return out

    def reclaim_nvme(
        self, nbytes: int, *, dead_only: bool = False, timeout_s: float = RECLAIM_WAIT_S
    ) -> tuple[int, int]:
        """Free about ``nbytes`` of NVMe by deleting whole segments: ``(freed, nvme_used)``.

        The work runs on the WRITER thread, taken ahead of the pending NVMe writes (so the
        deadline is for the work, not for a write backlog; it waits only for the write in
        flight). That thread is the only one that creates and deletes segments, and the one
        that owns the open segment writer, so it can never delete a segment under a write in
        flight. Each segment is planned with ``_plan_reclaim`` under the lock, which refuses
        one a load is reading (``_PROMOTING``) or whose descendants are busy; the lock is let
        go between segments.

        Order: segments of dead namespaces first (no owner: its model is no longer loaded,
        or it never registered since the store opened and the grace is over), oldest first
        (a retired scope inside a live namespace does not make a segment dead: a segment
        holds blocks of many scopes); then, unless ``dead_only``, the policy's own order
        (``lru``: the oldest segment; ``fair``: the best-scored one). It frees less than
        asked when nothing more can go (busy blocks) and ``(0, used)`` when NVMe is off, the
        store is closed or the writer is slow past ``timeout_s`` (one deadline for the whole
        call; keep it under the client's). A caller that gives up cancels its job: the writer
        deletes nothing more for it, and the figure returned is what it had deleted by then.
        A store that closes releases its waiters.
        """
        job = _ReclaimJob(nbytes, dead_only)
        deadline = time.monotonic() + timeout_s
        with self._cond:
            if nbytes <= 0 or not self._nvme_enabled or self._closed:
                return 0, self._nvme_used
            self._reclaims.append(job)  # the writer takes it before its next queued write
        while not job.done.is_set():
            left = deadline - time.monotonic()
            if left <= 0 or self._closed:
                break
            job.done.wait(min(left, 0.1))
        with self._cond:
            job.cancelled = True  # a no-op once it finished; else the writer stops here
            return job.freed, self._nvme_used

    def _take_reclaim(self) -> _ReclaimJob | None:
        with self._cond:
            return self._reclaims.popleft() if self._reclaims else None

    def _run_reclaim(self, job: _ReclaimJob) -> None:
        """Writer thread: free ``job.need`` bytes, one segment per lock hold."""
        try:
            while job.freed < job.need:
                with self._cond:
                    if job.cancelled or not self._nvme_enabled:
                        break
                    before = self._nvme_used
                    self._evict_for = None
                    try:
                        went = self._reclaim_dead_segment()
                        if not went and not job.dead_only:
                            fair = self._policy.mode == "fair"
                            went = (
                                self._reclaim_segment() if fair else self._reclaim_oldest_segment()
                            )
                    except _NVME_ERRORS as exc:
                        self._nvme_off(exc)
                        break
                    if not went:
                        break
                    job.freed += max(0, before - self._nvme_used)
                self._journal_drain()  # the segment's rows and file go, the lock free
                time.sleep(RECLAIM_NAP_S)  # the lock is free between two segments: saves run
        except Exception:
            log.exception("nvme reclaim failed")
        finally:
            self._journal_drain()
            job.done.set()

    def _reclaim_dead_segment(self) -> bool:
        """Delete the oldest segment of a dead namespace that can go; False when none can.

        Writer thread, lock held. The same removal as ``_reclaim_segment`` (peers of a
        dropped position included under ``fair``).
        """
        for (ns_id, seg), _ in sorted(self._segs.items(), key=lambda kv: (kv[1][0], kv[0])):
            if not self._dead(ns_id, b""):
                continue
            plan = self._plan_reclaim(ns_id, seg)
            if plan is None:
                continue  # a block in it, or a descendant, is busy
            recs = [self._nv[(ns_id, k)] for k in sorted(plan[0]) if (ns_id, k) in self._nv]
            self._apply_reclaim(ns_id, seg, plan)
            if self._policy.mode == "fair":
                self._drop_position_peers(ns_id, recs)
            return True
        return False

    def flush(self) -> None:
        """Wait until every queued NVMe write has landed (or been dropped) and the
        manifests on disk have every change."""
        self._queue.join()
        self._journal_drain()
        self._persist_tenants()  # a load's tenant changes wait for the journal thread

    def close(self) -> None:
        if self._closed:
            return
        with self._cond:
            self._closed = True
        self._wm_wake.set()
        self._stop.set()
        if self._ram_retry is not None:
            self._ram_retry.join()
        self._wm_thread.join()
        self._queue.put(None)
        self._thread.join()
        with self._promoters_lock:
            workers, self._promoters = self._promoters, None
            pre, self._prefetchers = self._prefetchers, None
        if pre is not None:
            pre.shutdown(wait=True, cancel_futures=True)
        if workers is not None:
            workers.shutdown(wait=True)
        self._journal_wake.set()
        self._journal_thread.join()
        self._journal_drain()
        self._persist_tenants()
        self.persist_reuse()  # last: every NVMe write has landed and been counted
        self.calib.maybe_save(force=True)
        for w in self._writers.values():
            try:
                w.close()
            except OSError as exc:
                log.debug("closing a segment writer failed: %s", exc)
        for m in self._manifests.values():
            m.close()
        self._retired.close()
        with self._reuse_lock:
            db, self._reuse_db = self._reuse_db, None
            if db is not None:
                db.close()
        with self._cond:
            self._ram.clear()
            self._children.clear()
            self._ram_kids.clear()
            self._acct["ram"].clear()
            self._positions["ram"].clear()
            self._lru_clear()
            self._saving.clear()
            self._staged.clear()
            if self._pool is not None:
                self._pool.close()
                self._pool = None
            if self._ram_budget > 0:  # the file this store created at start
                self.cfg.ram_path.unlink(missing_ok=True)

    # ---- RAM tier (callers hold the lock unless noted) ---------------------------

    def _ram_retry_loop(self) -> None:
        """Try the RAM pool again until it fits, the wait is over or the store closes.

        Until then ``ram_bytes()`` is 0, every namespace has no RAM slots and a save is refused
        (``begin_save`` returns null: nothing is stored, not even on NVMe, because a block is
        written to NVMe from its RAM slot); lookups and loads miss. The reason stays in
        ``stats.pool_error``. On success it is logged once and the namespaces already known
        get their slots, so the next save and load work."""
        cfg = self.cfg
        t0 = time.monotonic()
        delay = max(0.01, cfg.ram_retry_first_s)
        while not self._stop.wait(delay):
            if time.monotonic() - t0 > cfg.ram_retry_max_s:
                log.warning(
                    "RAM pool still does not fit after %.0f s; giving up", cfg.ram_retry_max_s
                )
                return
            delay = min(delay * 2, RAM_RETRY_MAX_WAIT_S)
            budget, why = self._fit_budget(cfg, quiet=True)
            want = cfg.ram_bytes // mmap.PAGESIZE * mmap.PAGESIZE
            if 0 < budget < want and time.monotonic() - t0 < cfg.ram_grow_wait_s:
                # Room for only part of it just now: wait for the rest (bounded), see above.
                with self._cond:
                    self._pool_error = (
                        f"RAM pool {ram.fmt_gib(want)} GiB waits for memory: "
                        f"{ram.fmt_gib(budget)} GiB fits now"
                    )
                continue
            if budget > 0:
                budget, why = self._create_pool(cfg, budget, quiet=True)
                if 0 < budget < want:
                    log.warning(
                        "RAM tier shrunk: requested %.2f GiB, granted %.2f GiB (memory did not "
                        "come back within %.0f s)",
                        want / GIB,
                        budget / GIB,
                        cfg.ram_grow_wait_s,
                    )
            if budget == 0:
                with self._cond:
                    self._pool_error = why or self._pool_error
                continue
            with self._cond:
                if self._closed:
                    cfg.ram_path.unlink(missing_ok=True)
                    return
                self._ram_budget, self._pool_error = budget, None
                for info in self._ns.values():
                    if not info.ram_ok and info.live:
                        info.ram_ok = self._fit_ram(info.slot_bytes)
            log.info(
                "RAM pool %s: %.2f GiB now available after %.0f s; the RAM tier is on",
                cfg.ram_path,
                budget / GIB,
                time.monotonic() - t0,
            )
            return

    _last_sizing: dict[str, int] = {}

    @staticmethod
    def _fit_budget(cfg: StoreConfig, quiet: bool = False) -> tuple[int, str | None]:
        """The pool size and, when it is 0, why (``ram.pool_error``).

        A pool that does not fit the free space of its filesystem (an earlier pool file of
        ours counts as free: it is replaced) is refused with one ERROR, never shrunk. One
        WARNING when it is shrunk (for the engine reserve or free memory) or turned off.
        """
        wanted = cfg.ram_bytes
        directory = cfg.ram_path.parent
        try:
            free = ram.free_bytes(directory) + ram.file_bytes(cfg.ram_path)
            discard_stale(cfg.ram_path)  # one size, one inode per store (C1)
            shm = fit_shm(cfg.ram_path, wanted)
        except OSError as exc:
            (log.debug if quiet else log.warning)(
                "no RAM tier: cannot size %s: %s", cfg.ram_path, exc
            )
            return 0, f"RAM pool {ram.fmt_gib(wanted)} GiB cannot be sized in {directory}: {exc}"
        if wanted > free:  # refused, not shrunk
            reason = ram.pool_error(cfg.ram_path, wanted, free=free, shm_fit=shm, mem_fit=wanted)
            (log.debug if quiet else log.error)("%s", reason)
            return 0, reason
        sizing: dict[str, int] = {}
        mem = fit_memory(wanted, engine_workers=cfg.engine_workers, report=sizing)
        if not quiet or sizing != Store._last_sizing:
            Store._last_sizing = dict(sizing)  # said once per change, not once per retry
            log.info("RAM pool sizing: %s", ram.fmt_sizing(sizing))
        got = ram.grant(wanted, shm, mem)
        if got >= wanted // mmap.PAGESIZE * mmap.PAGESIZE:
            return got, None
        if quiet and got > 0:
            return got, None  # the retry says what it did once it has made the pool
        if mem <= shm:
            limit = "free memory less the safety margin and the engine reserve"
        else:
            limit = f"free space on {cfg.ram_path.parent}"
        if got == 0:
            (log.debug if quiet else log.warning)(
                "RAM tier off: requested %.2f GiB, only %.2f GiB fits (%s), under the "
                "%.2f GiB minimum",
                wanted / GIB,
                min(shm, mem) / GIB,
                limit,
                ram.MIN_POOL_BYTES / GIB,
            )
            return 0, ram.pool_error(cfg.ram_path, wanted, free=free, shm_fit=shm, mem_fit=mem)
        log.warning(
            "RAM tier shrunk: requested %.2f GiB, granted %.2f GiB (%s)",
            wanted / GIB,
            got / GIB,
            limit,
        )
        return got, None

    @staticmethod
    def _create_pool(cfg: StoreConfig, size: int, quiet: bool = False) -> tuple[int, str | None]:
        """Create and commit the pool file now; the budget (0 when that failed) and why."""
        if size == 0:
            return 0, None
        t0 = time.monotonic()
        try:
            create_pool_file(cfg.ram_path, size)
        except OSError as exc:
            (log.debug if quiet else log.warning)(
                "no RAM tier: cannot create %s: %s", cfg.ram_path, exc
            )
            directory = cfg.ram_path.parent
            reason = f"RAM pool {ram.fmt_gib(size)} GiB cannot be committed in {directory}: "
            return 0, reason + (exc.strerror or str(exc)) + ram.held_note(directory)
        log.info(
            "RAM pool %s: %.2f GiB committed in %.1f s",
            cfg.ram_path,
            size / GIB,
            time.monotonic() - t0,
        )
        return size, None

    def _fit_ram(self, slot_bytes: int) -> bool:
        if self._ram_budget == 0:
            return False
        if self._pool is not None:
            if slot_bytes <= self._pool.slot_bytes:
                return True
            if any(b.pins or b.queued or b.state != _VALID for b in self._ram.values()):
                log.warning("RAM pool busy: a namespace needing %d-byte slots waits", slot_bytes)
                return False
            self._ram.clear()
            self._children.clear()
            self._ram_kids.clear()
            self._acct["ram"].clear()  # every RAM copy went with the old slots
            self._positions["ram"].clear()
            self._lru_clear()
            self._saving.clear()
            self._staged.clear()
            self._reuse_out.clear()
            for pos in [p for p in self._reuse.rows if p not in self._positions["nvme"]]:
                self._reuse.forget(pos)  # its RAM copies went with the old slots
            self._pool.close()
            self._pool = None
        try:
            self._pool = RamPool(
                self.cfg.ram_path, self._ram_budget, slot_bytes, fixed_size=True, precommitted=True
            )
        except (OSError, ValueError) as exc:
            log.warning("no RAM tier: %s", exc)
            self.cfg.ram_path.unlink(missing_ok=True)  # give its memory back
            self._ram_budget = 0
            self._pool_error = f"RAM pool off: {exc}"
            for info in self._ns.values():
                info.ram_ok = False
            return False
        for info in self._ns.values():
            info.ram_ok = info.slot_bytes <= slot_bytes
        return True

    def _usable(self, ns_id: bytes) -> _Ns | None:
        info = self._ns.get(ns_id)
        if info is None or not info.live or not info.ram_ok or self._pool is None:
            return None
        return info

    def _offsets(self, info: _Ns, slot: int) -> dict[str, int]:
        assert self._pool is not None
        base = self._pool.offset(slot)
        return {g: base + off for g, off in info.offsets.items()}

    def _kids_add(self, ik: _Ik, b: _Block) -> None:
        self._ram_kids.setdefault((ik[0], b.parent), set()).add(ik[1])

    def _kids_del(self, ik: _Ik, b: _Block) -> None:
        pk = (ik[0], b.parent)
        kids = self._ram_kids.get(pk)
        if kids is not None:
            kids.discard(ik[1])
            if not kids:
                del self._ram_kids[pk]

    def _add_child(self, pk: _Ik) -> None:
        n = self._children.get(pk, 0) + 1
        self._children[pk] = n
        if n == 1:
            self._cand_refresh_block(pk)  # no longer a leaf

    def _drop_child(self, pk: _Ik) -> None:
        n = self._children.get(pk, 0) - 1
        if n > 0:
            self._children[pk] = n
        else:
            self._children.pop(pk, None)
            self._cand_refresh_block(pk)  # a leaf again

    def _unsaving(self, tenant: bytes) -> None:
        n = self._saving.get(tenant, 0) - 1
        if n > 0:
            self._saving[tenant] = n
        else:
            self._saving.pop(tenant, None)

    def _remove(self, ik: _Ik, b: _Block) -> None:
        slot_bytes = b.charged or (self._pool.slot_bytes if self._pool is not None else 0)
        if b.state == _SAVING and not b.staging:
            self._unsaving(b.tenant)
        del self._ram[ik]
        if b.spec:
            self._spec.pop(ik, None)
        self._kids_del(ik, b)
        if b.staging:
            self._staged.pop(ik, None)
        assert self._pool is not None
        self._pool.free(b.slot)
        self._drop_child((ik[0], b.parent))
        if b.charged:
            self._charge("ram", (ik[0], b.model, b.tenant, b.scope_tag), -b.charged)
            b.charged = 0
        self._pos_del("ram", (b.model, b.pos), ik)
        self._lru_del((b.model, b.pos), b.tenant)
        if self._evict_for is not None:
            self._count_eviction("ram", b.tenant, b.model)
        # A staging block never leaves by eviction (S9): its drops are releases.
        evicted = self._evict_for is not None and not b.staging
        self._reuse_left("ram", ik, b.model, b.pos, b.tenant, b.scope_tag, slot_bytes, evicted)

    def _reuse_left(
        self,
        tier: Tier,
        ik: _Ik,
        model: bytes,
        pos_key: bytes,
        tenant: bytes,
        scope_tag: bytes,
        nbytes: int,
        evicted: bool,
    ) -> None:
        """A member of position ``(model, pos_key)`` left ``tier`` (lock held; O(1)).

        Once the position has no member left there, the counters hear of it: ``left``
        when it went by eviction or reclaim (RAM), or for any NVMe drop. A RAM removal
        that is not an eviction (a release, an abort, a failed promotion) tallies
        nothing, and only forgets the counters when the position is gone from both
        tiers. A dead position (retired scope, unregistered namespace) tallies nothing.
        """
        pos = (model, pos_key)
        out = (tier, pos)
        if evicted:
            self._reuse_out[out] = self._reuse_out.get(out, 0) + nbytes
        if pos in self._positions[tier]:
            return  # other members of the position are still in this tier
        got = self._reuse_out.pop(out, 0)
        gone = pos not in self._positions["ram"] and pos not in self._positions["nvme"]
        if (tier == "ram" and not evicted) or self._dead_known(ik[0], scope_tag):
            if gone:
                self._reuse.forget(pos)
            return
        self._reuse.left(
            pos, tier, tenant, evicted=evicted, gone=gone, now=self._clock_seen, nbytes=got
        )

    def _reuse_live(self, pos: _Pos) -> tuple[bool, bool] | None:
        """(in RAM, on NVMe) for the reports; a staging block is a transfer, not RAM."""
        ram = any(not self._ram[ik].staging for ik in self._positions["ram"].get(pos, ()))
        nvme = self._nvme_enabled and pos in self._positions["nvme"]
        return (ram, nvme) if ram or nvme else None

    def _reuse_dead(self, pos: _Pos) -> bool:
        """Every member of the position is class dead (retired scope, no owner)."""
        seen = False
        for ik in self._positions["ram"].get(pos, ()):
            if not self._dead(ik[0], self._ram[ik].scope_tag):
                return False
            seen = True
        for ik in self._positions["nvme"].get(pos, ()):
            rec = self._nv.get(ik)
            if rec is not None:
                if not self._dead(ik[0], rec.scope_tag):
                    return False
                seen = True
        return seen

    def _reuse_charged(self, pos: _Pos) -> bytes:
        """The tenant paying for the position (every member, after a load takes it)."""
        ram = self._positions["ram"].get(pos)
        if ram:
            return self._ram[min(ram)].tenant
        nvme = self._positions["nvme"].get(pos)
        if nvme:
            for ik in sorted(nvme):
                rec = self._nv.get(ik)
                if rec is not None:
                    return rec.tenant
        return b""

    def _staging_save_ok(self, info: _Ns) -> bool:
        """S2 and S7 for a save in a staging namespace (lock held)."""
        if not self._nvme_on(info.ns_id):
            if not self._nvme_enabled and not self._staging_off_warned:
                self._staging_off_warned = True
                log.warning("NVMe tier off: disk-only models store nothing")
            return False
        assert self._pool is not None
        cap = int(self._pool.slots_total * STAGING_SAVE_SHARE)
        saves = sum(1 for b in self._staged.values() if b.state == _SAVING or b.queued)
        return saves < cap

    def _staging_wait(self, info: _Ns, deadline: list[float]) -> bool:
        """Back-pressure for a staging save with no room (lock held): wait for a staging
        block to leave RAM and say whether to check again.

        One prefill step can complete more blocks than half the pool while the disk
        still writes the last step's; a refusal there loses the block and, through the
        parent check, every later block of the prompt. So the save waits, and the
        engine's step waits with it: while writes keep landing, up to
        ``STAGING_SAVE_WAIT_MAX_S`` in all (``deadline`` holds when it started), so a
        disk slower than the prefill slows the prefill to its speed. When no staging
        block has left RAM for ``STAGING_SAVE_WAIT_S`` the disk is stuck: the store is
        marked stalled and saves are refused at once until a block leaves RAM again, so
        a stuck disk costs one short wait, not one per block. No wait without NVMe: no
        write can land.
        """
        if not self._nvme_on(info.ns_id) or self._staging_stalled:
            return False
        now = time.monotonic()
        if not deadline:
            deadline.append(now)
            self._staging_counts["save_waited"] += 1
        stuck_at = max(deadline[0], self._staging_left_at) + STAGING_SAVE_WAIT_S
        give_up_at = deadline[0] + STAGING_SAVE_WAIT_MAX_S
        if now >= stuck_at:
            if not self._staging_stall_warned:
                self._staging_stall_warned = True
                log.warning(
                    "no staging write landed for %.1f s: refusing saves until one does "
                    "(the disk tier is stuck or very slow)",
                    STAGING_SAVE_WAIT_S,
                )
            self._staging_stalled = True
            return False
        if now >= give_up_at:
            return False  # the disk is slower than the prefill: this block is not stored
        self._cond.wait(min(stuck_at, give_up_at) - now)
        return True

    def _staging_settle(self, ik: _Ik, b: _Block) -> None:
        """A staging block no longer pinned and not waiting for its write leaves RAM:
        released when it is on NVMe (S4, S6), a dropped write when not (S5)."""
        if self._ram.get(ik) is not b or b.pins or b.queued or b.state != _VALID:
            return
        self._drop_staging(ik, b, "released" if b.durable else "write_dropped")

    def _drop_staging(self, ik: _Ik, b: _Block, counter: str) -> None:
        """The one way a staging block leaves RAM under S3 to S6 (lock held).

        ``counter`` is ``released`` or ``write_dropped``. Never an eviction (S9).
        """
        taker = self._evict_for
        self._evict_for = None  # no eviction count, whoever is evicting meanwhile
        try:
            self._remove(ik, b)
        finally:
            self._evict_for = taker
        self._staging_counts[counter] += 1
        self._staging_room()

    def _staging_room(self) -> None:
        """A staging block left RAM (lock held): wake the saves waiting for room, and let
        saves wait again after a stall (``_staging_wait``)."""
        self._staging_stalled = False
        self._staging_left_at = time.monotonic()
        self._cond.notify_all()

    def _alloc(
        self, taker: bytes = b"", model: bytes = b"", *, load: bool = False, staging: bool = False
    ) -> int | None:
        """``_alloc_now``, then a nudge to the watermark evictor if the pool is past its
        high mark (lock held)."""
        slot = self._alloc_now(taker, model, load=load, staging=staging)
        if slot is not None:
            self._watermark_poke()
        return slot

    @staticmethod
    def _codec_stats(codec: str) -> dict[str, Any]:
        """What the block codec plug-in keeps (a GPU codec's batches, failures, unreadable
        reads); ``{}`` for a plug-in without ``stats``."""
        fn = getattr(codecs.plugin(), "stats", None)
        if codec == "none":
            return {}
        try:
            return dict(fn()) if callable(fn) else {}
        except Exception:  # noqa: BLE001 -- stats never break the stats call
            return {}

    @staticmethod
    def _transform_name(frame: tuple[int, int] | None) -> str:
        """The name of the transform a written frame declared (``(codec id, transform id)``)."""
        tid = 0 if frame is None else frame[1]
        plug = codecs.plugin()
        names = getattr(plug, "transform_names", None)
        got = names().get(tid) if callable(names) else None
        return got if isinstance(got, str) else ("none" if tid == 0 else f"id{tid}")

    def _transform_for(self, kv_dtype: str) -> str:
        plug = codecs.plugin()
        return "none" if plug is None or self._codec == "none" else plug.transform_for(kv_dtype)

    @staticmethod
    def _pick_codec(asked: str) -> str:
        """The codec name for ``StoreConfig.compress``: ``none`` unless it is on and installed."""
        name = (asked or "off").strip().lower()
        if name in ("off", "none", ""):
            return "none"
        if not codecs.available(name):
            note = getattr(codecs.plugin(), "fallback_note", None)
            why = note(name) if callable(note) else ""
            log.warning(
                "compression %r is not available in this build (codecs: %s)%s; not compressing",
                name,
                ", ".join(codecs.available_names()) or "none",
                f": {why}" if why else "",
            )
            return "none"
        return name

    def _watermark_poke(self) -> None:
        pool, pol = self._pool, self._policy
        if pool is None or pol.ram_high_pct >= 100:
            return
        used = pool.slots_total - pool.slots_free()
        if used * 100 > pol.ram_high_pct * pool.slots_total:
            self._wm_wake.set()

    def _watermark_loop(self) -> None:
        """Evict RAM in the background once use passes the high mark, down to the low mark."""
        while True:
            self._wm_wake.wait(WATERMARK_POLL_S)
            self._wm_wake.clear()
            if self._closed:
                return
            try:
                self._watermark_ram()
            except Exception:
                log.exception("watermark eviction failed")
            try:
                self._pin_sweep()
            except Exception:
                log.exception("pin expiry failed")

    def _watermark_ram(self) -> None:
        """One pass: positions go in the policy's victim order, one per lock hold (saves and
        loads run between them), until use is at or below the low mark or nothing may go."""
        with self._cond:
            pool, pol = self._pool, self._policy
            if pool is None or pol.ram_high_pct >= 100:
                return
            total = pool.slots_total
            if (total - pool.slots_free()) * 100 <= pol.ram_high_pct * total:
                return  # not above the high mark
            target = total * pol.ram_low_pct // 100
            self._wm_stats["ram_passes"] += 1
        while not self._closed:
            with self._cond:
                pool = self._pool
                if pool is None or total - pool.slots_free() <= target:
                    return
                self._evict_for = None
                before = self._evictions
                if self._policy.mode == "fair":
                    victim = (
                        self._dead_victim()
                        or self._spec_victim()
                        or self._idle_victim()
                        or self._over_victim()[0]
                        or self._oldest_victim()
                    )
                    if victim is not None:
                        self._drop_victim(victim)
                    went = victim is not None
                else:
                    went = self._evict_one()
                self._wm_stats["ram_evicted"] += self._evictions - before
                if not went:
                    return  # everything left is pinned, saving or waiting for its write
            time.sleep(0)  # let a waiting save or load have the lock

    def _watermark_nvme(self) -> None:
        """Writer thread: past the NVMe high mark, reclaim whole segments (dead ones first,
        then the policy's order, as ``reclaim_nvme``) down to the low mark."""
        with self._cond:
            pol = self._policy
            if (
                pol.nvme_high_pct >= 100
                or not self._nvme_enabled
                or self._closed
                or time.monotonic() < self._wm_nvme_retry_at
            ):
                return
            cap = self.cfg.nvme_cap_bytes
            if cap <= 0 or self._nvme_used * 100 <= pol.nvme_high_pct * cap:
                return
            need = self._nvme_used - cap * pol.nvme_low_pct // 100
            self._wm_stats["nvme_passes"] += 1
        job = _ReclaimJob(need)
        self._run_reclaim(job)
        with self._cond:
            self._wm_stats["nvme_freed_bytes"] += job.freed
            if job.freed <= 0:
                self._wm_nvme_retry_at = time.monotonic() + WATERMARK_NVME_RETRY_S

    def _alloc_now(
        self, taker: bytes = b"", model: bytes = b"", *, load: bool = False, staging: bool = False
    ) -> int | None:
        """A free slot, evicting for it if need be.

        ``taker`` is who needs the room, ``model`` the model of the block it is for,
        ``load`` whether the block is promoted by a load rather than saved and
        ``staging`` whether it is a staging block (the last three are read only under
        ``fair``; under ``lru`` a staging allocation is step 1's, S8).
        """
        assert self._pool is not None
        if self._policy.mode == "fair":
            if staging:
                return self._alloc_staging_fair(taker)
            return self._alloc_fair(taker, model, load)
        slot = self._pool.alloc()
        while slot is None:
            self._evict_for = taker
            try:
                evicted = self._evict_one()
            finally:
                self._evict_for = None
            if not evicted:
                return None
            slot = self._pool.alloc()
        return slot

    def _evict_one(self) -> bool:
        spec = self._spec_victim()
        if spec is not None:
            self._drop_victim(spec)
            return True
        for ik, b in self._ram.items():
            if b.state != _VALID or b.pins or b.queued:
                continue
            if not (b.durable and self._nvme_on(ik[0])) and not self._is_leaf(ik):
                continue
            self._note_evicted(ik, b)
            self._remove(ik, b)
            self._evictions += 1
            return True
        return False

    def _note_evicted(self, ik: _Ik, b: _Block) -> None:
        """Count an eviction of a block whose only copy is in RAM although its namespace
        has NVMe (a copy the write never made): the loss a saturated writer causes."""
        if b.durable or b.staging or b.spec or not self._nvme_on(ik[0]):
            return
        st = self._losses
        st["evicted_not_durable"] += 1
        st[
            "evicted_not_durable_from_late"
            if b.late
            else "evicted_not_durable_write_skipped"
            if b.write_skipped
            else "evicted_not_durable_other"
        ] += 1

    # ---- fair RAM victims (lock held) ---------------------------------------------

    def _alloc_speculative(self, taker: bytes) -> int | None:
        """A free slot for a prefetch, or None: it evicts nothing (lock held).

        Refused when taking the slot would leave fewer than ``PREFETCH_KEEP_FREE_SHARE`` of
        the pool free, and, under ``fair``, when it would put ``taker`` past its hard RAM
        cap (a speculative block is never worth another tenant's or its own block)."""
        pool = self._pool
        assert pool is not None
        keep = int(pool.slots_total * PREFETCH_KEEP_FREE_SHARE)
        if pool.slots_free() - 1 < keep:
            return None
        if self._policy.mode == "fair" and taker:
            cap = self._ram_cap(taker)
            if cap is not None and self._tenant_ram(taker) + pool.slot_bytes > cap:
                return None
        return pool.alloc()

    def prefetch(self, ns_id: bytes, keys: Sequence[bytes], *, tenant: bytes = b"") -> int:
        """Start promoting the NVMe-only blocks among the leading ``keys`` into RAM; returns
        how many were queued. The call itself reads nothing from disk.

        A later ``begin_load`` of these keys finds them promoted, or waits for the promotion
        in flight; a request that is not loaded (recompute was cheaper) leaves them in RAM
        for the next one. A promotion needs a free slot (``_alloc_speculative``): with none
        it is skipped, so a prefetch never evicts a block that earned its place. The block
        is charged as a load would charge it (``tenant``). A staging namespace is never
        prefetched (its RAM holds a block only in flight). Walks the keys in order and stops
        at the first that cannot be served, as a load does.
        """
        queued: list[bytes] = []
        with self._cond:
            info = self._usable(ns_id)
            if info is None or info.staging or self._closed or not self._nvme_on(ns_id):
                return 0
            room = PREFETCH_QUEUE_MAX - len(self._prefetching)
            for key in keys:
                ik = (ns_id, key)
                if ik in self._ram:  # already there (or promoting): the walk goes on
                    self._prefetch_counts["already_ram"] += 1
                    continue
                if ik in self._prefetching:
                    continue
                if self._nvme_entries(info, key) is None or len(queued) >= room:
                    break
                queued.append(key)
                self._prefetching.add(ik)
            self._prefetch_counts["queued"] += len(queued)
        if not queued:
            return 0
        with self._promoters_lock:
            if self._closed:
                workers = None
            else:
                if self._prefetchers is None:
                    self._prefetchers = ThreadPoolExecutor(
                        PREFETCH_THREADS,
                        thread_name_prefix="lmw-kv-prefetch",
                        initializer=self._worker_init,
                    )
                workers = self._prefetchers
        if workers is None:
            self._prefetch_done(ns_id, queued)
            return 0
        try:
            workers.submit(self._prefetch_run, ns_id, queued, tenant)
        except RuntimeError:  # shut down meanwhile
            self._prefetch_done(ns_id, queued)
            return 0
        return len(queued)

    def _prefetch_done(self, ns_id: bytes, keys: Iterable[bytes]) -> None:
        with self._cond:
            for key in keys:
                self._prefetching.discard((ns_id, key))

    def _prefetch_run(self, ns_id: bytes, keys: list[bytes], tenant: bytes) -> None:
        """Worker body: promote ``keys`` in order, each pinned only while it is read."""
        counts = self._prefetch_counts
        try:
            for key in keys:
                with self._cond:
                    info = self._usable(ns_id)
                    if info is None or self._closed:
                        return
                try:
                    got = self._load_one(info, key, tenant, speculative=True)
                except Exception as exc:
                    log.warning("prefetch of one block failed: %r", exc)
                    counts["failed"] += 1
                    return
                if got is None or isinstance(got, _Pending):  # no room, a miss, or damaged
                    counts["refused_no_room"] += 1
                    return  # a later key is no use without this one
                _, b, promoted = got
                self._unpin((ns_id, key), b)
                counts["promoted" if promoted else "already_ram"] += 1
                self._prefetch_done(ns_id, [key])
        finally:
            self._prefetch_done(ns_id, keys)

    def _alloc_fair(self, taker: bytes, model: bytes, load: bool = False) -> int | None:
        """``_alloc`` under ``fair``: the taker's cap first, then the victim order.

        A taker over its share in this model, when no over-share pair has an evictable
        position, is refused for a save (R4). A load in that state borrows instead: the
        least recently used position whose every RAM block is also on NVMe, so its
        owner only moves to the slower tier (ruling R14 revised, spec 5.3). The loader
        is charged for the block, so it is the most over and gives the room back first.
        """
        pool = self._pool
        assert pool is not None
        self._evict_for = taker
        try:
            cap = self._ram_cap(taker)
            if cap is not None and (self._saving.get(taker, 0) + 1) * pool.slot_bytes > cap:
                if not load:
                    self._losses["save_refused_fair"] += 1
                return None  # saves in flight fill the cap: evicting would not make room
            while cap is not None and self._tenant_ram(taker) >= cap:
                own = self._own_victim(taker)
                if own is None:
                    if not load:
                        self._losses["save_refused_fair"] += 1
                    return None  # at its cap with nothing of its own to give back
                self._drop_victim(own)
            slot = pool.alloc()
            while slot is None:
                victim = self._dead_victim() or self._spec_victim() or self._idle_victim()
                if victim is None:
                    victim, order = self._over_victim()
                    if victim is None:
                        if (model, taker) in order:
                            # A saver over its share in this model never takes an
                            # under-share key's block (spec 5.3): refused, a later miss.
                            # A load may demote one that is also on NVMe.
                            if not load:
                                self._losses["save_refused_fair"] += 1
                                return None
                            victim = self._oldest_durable_victim()
                        else:
                            victim = self._oldest_victim()
                if victim is None:
                    return None
                self._drop_victim(victim)
                slot = pool.alloc()
            return slot
        finally:
            self._evict_for = None

    def _alloc_staging_fair(self, taker: bytes) -> int | None:
        """S8 under ``fair``: a staging block is a transfer, not storage, so
        no tenant cap and no R4 refusal; with no free slot it takes a dead position,
        else the least recently used one whose every RAM block is also on NVMe. It never
        takes a block that is only in RAM: with neither, the allocation fails."""
        pool = self._pool
        assert pool is not None
        self._evict_for = taker
        try:
            slot = pool.alloc()
            while slot is None:
                victim = self._dead_victim() or self._spec_victim() or self._oldest_durable_victim()
                if victim is None:
                    return None
                self._drop_victim(victim)
                slot = pool.alloc()
            return slot
        finally:
            self._evict_for = None

    def _drop_victim(self, victim: _Victim) -> None:
        for ik, b in victim:
            self._note_evicted(ik, b)
            self._remove(ik, b)
            self._evictions += 1

    def _evictable(self, pos: _Pos) -> _Victim | None:
        """The RAM members of ``pos`` if the whole position can go now, else None."""
        members = self._positions["ram"].get(pos)
        if not members:
            return None
        out: _Victim = []
        for ik in sorted(members):
            b = self._ram[ik]
            if b.state != _VALID or b.pins or b.queued:
                return None
            if not (b.durable and self._nvme_on(ik[0])) and not self._leaf_in_memory(ik):
                return None
            out.append((ik, b))
        return out

    def _leaf_in_memory(self, ik: _Ik) -> bool:
        """``_is_leaf`` from the in-memory indexes (no SQLite under the lock)."""
        if self._children.get(ik, 0):
            return False
        return not (self._nvme_on(ik[0]) and self._nv_kids.get(ik, 0))

    def _pos_dead(self, pos: _Pos) -> bool:
        """Class dead: every RAM member of the position is."""
        members = self._positions["ram"].get(pos, set())
        return bool(members) and all(self._dead(ik[0], self._ram[ik].scope_tag) for ik in members)

    def _first_evictable(self, lru: Iterable[_Pos], *, dead: bool = False) -> _Victim | None:
        for pos in lru:
            if dead and not self._pos_dead(pos):
                continue
            got = self._evictable(pos)
            if got is not None:
                return got
        return None

    def _oldest_of(self, pairs: Iterable[_Pair], *, dead: bool = False) -> _Victim | None:
        """The least recently used evictable position over several pairs' lists."""
        best: _Victim | None = None
        best_seq = 0
        for pair in pairs:
            got = self._first_evictable(_listed(self._cand_pair.get(pair, ())), dead=dead)
            if got is None:
                continue
            b = got[0][1]
            seq = self._pos_seq[(b.model, b.pos)]
            if best is None or seq < best_seq:
                best, best_seq = got, seq
        return best

    def _promote_spec(self, ik: _Ik, b: _Block) -> None:
        """A block held as speculative is now wanted for good (a prompt ends at it): it
        becomes an ordinary block and, once committed, is written to NVMe (lock held)."""
        b.spec = False
        self._spec.pop(ik, None)
        self._spec_counts["promoted"] += 1
        self._cand_refresh((b.model, b.pos))  # an ordinary block: an LRU candidate again
        if b.state == _VALID:
            self._queue_write(ik, b)

    def _spec_victim(self) -> _Victim | None:
        """The oldest speculative block that may go now, alone (its position's other
        blocks stay): it is RAM only and nothing is saved under it. One that cannot go now
        (in flight, pinned, a parent, or matched by a lookup less than ``SPEC_MATCH_HOLD_S``
        ago: its load is probably on the way) is moved to the back, so the next scan does
        not walk past it again."""
        now, held, got = 0.0, [], None
        for ik in itertools.islice(self._spec, SPEC_SCAN_MAX):
            b = self._ram[ik]
            if b.state != _VALID or b.pins or b.queued or not self._leaf_in_memory(ik):
                held.append(ik)  # cannot go now: behind the rest, so no scan walks it again
                continue
            if b.matched:
                now = now or _mono()
                if now - b.matched < SPEC_MATCH_HOLD_S:
                    held.append(ik)
                    self._spec_counts["kept_matched"] += 1
                    continue
            got = (ik, b)
            break
        for ik in held:
            self._spec.move_to_end(ik)
        if got is None:
            return None
        self._spec_counts["dropped"] += 1
        return [got]

    def _dead_victim(self) -> _Victim | None:
        """Class dead, oldest first; only the pairs holding dead bytes are scanned."""
        pairs = {(m, t) for (ns_id, m, t, tag) in self._acct["ram"] if self._dead(ns_id, tag)}
        return self._oldest_of(sorted(pairs), dead=True) if pairs else None

    def _idle_victim(self) -> _Victim | None:
        """Class idle: unused for longer than ``idle_ram_s``, oldest first."""
        cutoff = self._clock() - self._policy.idle_ram_s
        for _, pos in self._cand_all:
            if self._pos_used[pos] >= cutoff:
                return None  # touch order: everything after was used later
            got = self._evictable(pos)
            if got is not None:
                return got
        return None

    def _over_victim(self) -> tuple[_Victim | None, list[_Pair]]:
        """The over-share pairs in ``over_order``, each its least recently used position.

        Returns the victim (None when no over pair has one) and the order itself.
        """
        usage = self._usage("ram")
        if not usage:
            return None, []
        part = parts(self._capacity("ram"), self._model_weights())
        share = shares(usage, part, self._weight)
        order = over_order(usage, part, share)
        for pair in order:
            got = self._first_evictable(_listed(self._cand_pair.get(pair, ())))
            if got is not None:
                return got, order
        return None, order

    def _oldest_victim(self) -> _Victim | None:
        """Global LRU over positions, for a taker under its share (or nobody over)."""
        return self._first_evictable(_listed(self._cand_all))

    def _oldest_durable_victim(self) -> _Victim | None:
        """Global LRU over positions whose every RAM member is also on NVMe (a load's
        borrow: the owner keeps every block)."""
        for _, pos in self._cand_all:
            got = self._evictable(pos)
            if got is not None and all(b.durable and self._nvme_on(ik[0]) for ik, b in got):
                return got
        return None

    def _own_victim(self, tenant: bytes) -> _Victim | None:
        return self._oldest_of(sorted(p for p in self._cand_pair if p[1] == tenant))

    def _ram_cap(self, tenant: bytes) -> float | None:
        pct = self._policy.tenant(tenant).max_ram_pct
        if pct is None:
            return None
        return self._capacity("ram") * pct / 100

    def _tenant_ram(self, tenant: bytes) -> int:
        """Live RAM bytes of ``tenant``, its slots still being saved included."""
        pool = self._pool
        saving = self._saving.get(tenant, 0) * (pool.slot_bytes if pool is not None else 0)
        return saving + sum(
            n
            for (ns_id, _, t, tag), n in self._acct["ram"].items()
            if t == tenant and not self._dead(ns_id, tag)
        )

    def _lru_add(self, pos: _Pos, tenant: bytes, used: float) -> None:
        """A RAM member of ``pos``, charged to ``tenant``, joins it; the position is used."""
        ts = self._pos_tenants.setdefault(pos, {})
        ts[tenant] = ts.get(tenant, 0) + 1
        self._lru_touch(pos, used)

    def _lru_touch(self, pos: _Pos, used: float) -> None:
        if pos not in self._pos_tenants:
            return
        self._pos_used[pos] = used
        self._pos_seq[pos] = next(self._touches)
        self._cand_refresh(pos)

    def _lru_del(self, pos: _Pos, tenant: bytes) -> None:
        """A RAM member of ``pos`` charged to ``tenant`` leaves it."""
        ts = self._pos_tenants.get(pos)
        if ts is None or tenant not in ts:
            return
        if ts[tenant] > 1:
            ts[tenant] -= 1
        else:
            del ts[tenant]
        if ts:
            self._cand_refresh(pos)
            return
        del self._pos_tenants[pos]
        self._cand_unlist(pos)
        self._pos_used.pop(pos, None)
        self._pos_seq.pop(pos, None)

    def _lru_clear(self) -> None:
        self._cand_all.clear()
        self._cand_pair.clear()
        self._cand_seq.clear()
        self._cand_pairs.clear()
        self._pos_tenants.clear()
        self._pos_used.clear()
        self._pos_seq.clear()

    def _is_cand(self, pos: _Pos) -> bool:
        """Every RAM member is durable or has no RAM child (cheap; see ``_evictable``), and
        none is speculative: those go only through ``_spec_victim``. Listed, a snapshot
        under a stored block is never evictable and every LRU scan walked past it."""
        for ik in self._positions["ram"].get(pos, ()):
            b = self._ram.get(ik)
            if b is None or b.spec or (not b.durable and self._children.get(ik, 0)):
                return False
        return True

    def _cand_refresh(self, pos: _Pos) -> None:
        """List or unlist ``pos`` as a candidate, under its current touch number."""
        self._cand_unlist(pos)
        ts = self._pos_tenants.get(pos)
        if not ts or not self._is_cand(pos):
            return
        seq = self._pos_seq[pos]
        e = (seq, pos)
        bisect.insort(self._cand_all, e)
        pairs = [(pos[0], t) for t in ts]
        for pair in pairs:
            bisect.insort(self._cand_pair.setdefault(pair, []), e)
        self._cand_seq[pos] = seq
        self._cand_pairs[pos] = pairs

    def _cand_refresh_block(self, ik: _Ik) -> None:
        b = self._ram.get(ik)
        if b is not None:
            self._cand_refresh((b.model, b.pos))

    def _cand_unlist(self, pos: _Pos) -> None:
        seq = self._cand_seq.pop(pos, None)
        if seq is None:
            return
        e = (seq, pos)
        _sorted_del(self._cand_all, e)
        for pair in self._cand_pairs.pop(pos, ()):
            lst = self._cand_pair.get(pair)
            if lst is not None:
                _sorted_del(lst, e)
                if not lst:
                    del self._cand_pair[pair]

    def _is_leaf(self, ik: _Ik) -> bool:
        if self._children.get(ik, 0):
            return False
        return not (self._nvme_on(ik[0]) and self._nv_kids.get(ik, 0))

    def _load_one(
        self, info: _Ns, key: bytes, tenant: bytes = b"", *, speculative: bool = False
    ) -> tuple[dict[str, int], _Block, bool] | _Pending | None:
        """Pin one block: (offsets, block, promoted from NVMe by this call), or None.

        Inside a parallel ``begin_load`` (``_tls.defer``) a promotion is handed to a
        worker thread and a ``_Pending`` comes back instead; ``begin_load`` ends it.

        A non-empty ``tenant`` takes over the charge of the block's whole position.
        ``speculative`` (``prefetch``): a promotion that needs a free slot, never evicts
        (``_alloc_speculative``), and is not a load: it is refused, not waited for.
        """
        ik = (info.ns_id, key)
        deadline = time.monotonic() + PROMOTE_WAIT_S
        with self._cond:
            while (b := self._ram.get(ik)) is not None and b.state == _PROMOTING:
                left = deadline - time.monotonic()
                if left <= 0:
                    log.warning("a promotion of one block took over %.0f s; a miss", PROMOTE_WAIT_S)
                    return None
                self._cond.wait(left)
            if self._usable(info.ns_id) is None:
                return None
            if b is not None:
                if b.state != _VALID or self._hidden(b.scope_tag):
                    return None
                b.pins += 1
                self._ram.move_to_end(ik)
                b.last_used = self._clock()
                self._lru_touch((b.model, b.pos), b.last_used)
                self._nv_touch(ik, b.last_used)
                if tenant:
                    self._take_charge(b, tenant)
                return self._offsets(info, b.slot), b, False
            entries = self._nvme_entries(info, key)
            if entries is None or self._hidden(entries[0].scope_tag):
                return None
            e0 = entries[0]
            parent = e0.parent
            self._add_child((info.ns_id, parent))
            if speculative:
                slot = self._alloc_speculative(tenant)
            elif info.staging:
                slot = self._alloc(tenant, e0.model or info.ns_id[:MODEL_LEN], staging=True)
            else:
                slot = self._alloc(tenant, e0.model or info.ns_id[:MODEL_LEN], load=True)
            if slot is None:
                self._drop_child((info.ns_id, parent))
                return None
            scope = bytes.fromhex(e0.scope)
            b = _Block(
                slot, parent, scope, _PROMOTING, pins=1, durable=True,
                model=e0.model or info.ns_id[:MODEL_LEN], pos=e0.pos or key,
                tenant=e0.tenant, scope_tag=e0.scope_tag, last_used=self._clock(),
                staging=info.staging,
            )  # fmt: skip
            self._ram[ik] = b
            self._kids_add(ik, b)
            if b.staging:
                self._staged[ik] = b
            self._pos_add("ram", (b.model, b.pos), ik)
            self._lru_add((b.model, b.pos), b.tenant, b.last_used)
            pool = self._pool
        assert pool is not None
        if getattr(self._tls, "defer", False):
            workers = self._workers()
            if workers is not None:  # begin_load finishes it, in order (settle)
                try:
                    fut = workers.submit(self._promote, pool, slot, info, key, entries)
                except RuntimeError:  # shut down meanwhile (close): a miss, never PROMOTING
                    return self._promoted(info, key, tenant, b, slot, None)
                return _Pending(info, key, tenant, b, slot, fut)
        ok: bool | None = None  # None: the promotion raised
        result: tuple[dict[str, int], _Block, bool] | None = None
        try:
            ok = self._promote(pool, slot, info, key, entries)  # outside the lock
        except Exception as exc:
            log.warning("promotion from NVMe failed, a miss: %r", exc)
        finally:
            result = self._promoted(info, key, tenant, b, slot, ok)
        return result

    def _promoted(
        self, info: _Ns, key: bytes, tenant: bytes, b: _Block, slot: int, ok: bool | None
    ) -> tuple[dict[str, int], _Block, bool] | None:
        """The end of a promotion: VALID when ``ok``, else out of RAM (a damaged record,
        ``ok`` False, also leaves the NVMe index). The block leaves PROMOTING and every
        waiter wakes up, whatever happens."""
        ik = (info.ns_id, key)
        result: tuple[dict[str, int], _Block, bool] | None = None
        with self._cond:
            try:
                # A scope retired while the bytes were copied is never served.
                if ok and not self._hidden(b.scope_tag):
                    b.state = _VALID
                    self._touch_nvme(info.ns_id, key)
                    self._nv_touch(ik, self._clock())
                    self._charge_ram(ik, b)
                    if tenant:
                        self._take_charge(b, tenant)
                    rec = self._nv.get(ik)
                    if rec is not None:
                        self._reuse.nvme_read((b.model, b.pos), rec.nbytes, rec.tenant)
                    result = self._offsets(info, slot), b, True
                elif self._ram.get(ik) is b:
                    self._remove(ik, b)
                    if ok is False:  # a damaged record is a miss, never a load
                        self._drop_nvme(info.ns_id, key)
            finally:
                self._cond.notify_all()
        return result

    def _finish(self, p: _Pending, *, keep: bool) -> tuple[dict[str, int], _Block, bool] | None:
        """Wait for a worker's promotion and end it (``_promoted``). ``keep`` False undoes
        it whatever the outcome: out of RAM, and the NVMe record is not judged. The wait
        comes first in every case: the worker may still be writing into the slot."""
        ok: bool | None = None
        if not keep:
            p.future.cancel()
        try:
            got = p.future.result()
            ok = got if keep else None
        except CancelledError:
            pass
        except Exception as exc:
            log.warning("promotion from NVMe failed, a miss: %r", exc)
        finally:
            result = self._promoted(p.info, p.key, p.tenant, p.b, p.slot, ok)
        return result

    def _unpin(self, ik: _Ik, b: _Block) -> None:
        """Release one pin a load took but does not return (``end_load`` for one block)."""
        with self._cond:
            b.pins -= 1
            if b.staging:
                self._staging_settle(ik, b)

    def _settle_first(self, info: _Ns, key: bytes, tenant: bytes = b"", pending: int = 0) -> bool:
        """Must the started loads finish before this key's load starts? Yes when the key
        is in RAM (a hit, or a wait on another load's promotion: never wait while holding
        unfinished ones), and whenever its slot could take a policy decision: no free
        slot, or a ``fair`` non-staging allocation that could meet the tenant's RAM cap
        (the ``pending`` started loads are not charged yet, so they are counted here).
        Then every decision sees the earlier loads finished, as in the serial loop.

        A free slot under ``fair`` with no cap in reach is no decision (``_alloc_fair``
        just takes it), so the promotions overlap: serialising them made every NVMe
        load one read deep (measured: 13 s p99 for a long prompt, 8 workers idle)."""
        with self._cond:
            pool = self._pool
            if (info.ns_id, key) in self._ram or pool is None:
                return True
            if pool.slots_free() == 0:
                return True
            if self._policy.mode != "fair" or info.staging:
                return False
            cap = self._ram_cap(tenant)
            if cap is None:
                return False
            return self._tenant_ram(tenant) + (pending + 1) * pool.slot_bytes > cap

    def _parallel(self, info: _Ns, keys: Sequence[bytes]) -> bool:
        """Does this ``begin_load`` hand its promotions to the workers? Only with NVMe
        on for the namespace and more than one key (one key has nothing to overlap)."""
        if len(keys) < 2:
            return False
        with self._cond:
            return not self._closed and bool(self._data_key) and self._nvme_on(info.ns_id)

    def _workers(self) -> ThreadPoolExecutor | None:
        with self._promoters_lock:
            if self._closed:
                return None
            if self._promoters is None:
                self._promoters = ThreadPoolExecutor(
                    PROMOTE_THREADS,
                    thread_name_prefix="lmw-kv-promote",
                    initializer=self._worker_init,
                )
            return self._promoters

    def _worker_init(self) -> None:
        self._tls.buf = ReadBuffer()  # kept for the thread's life: one record's bytes

    # ---- NVMe tier --------------------------------------------------------------

    def _nvme_on(self, ns_id: bytes) -> bool:
        """Is the NVMe tier on, and on for this namespace?"""
        info = self._ns.get(ns_id)
        return self._nvme_enabled and info is not None and info.nvme

    def _nvme_off(self, exc: BaseException) -> None:
        self._nvme_enabled = False
        self._nvme_error = f"NVMe tier switched off after an error: {exc}"
        if not self._nvme_off_logged:
            self._nvme_off_logged = True
            log.warning("NVMe tier switched off, RAM tier continues: %s", exc)

    def _ns_dir(self, ns_id: bytes) -> Path:
        assert self.cfg.nvme_dir is not None
        return self.cfg.nvme_dir / ns_id.hex()

    def _open_manifest(self, ns_id: bytes) -> None:
        """Open and install a manifest (only where no other thread runs: ``__init__``)."""
        self._install(self._read_manifest(ns_id))

    def _read_manifest(self, ns_id: bytes) -> _Opened:
        """Open a namespace's manifest and read every block and segment (no lock held)."""
        d = self._ns_dir(ns_id)
        d.mkdir(exist_ok=True)
        m = Manifest(d / MANIFEST_NAME)
        try:
            segs = []
            for seg in _existing_segments(d):
                st = _seg_path(d, seg).stat()
                segs.append((seg, st.st_mtime, st.st_size))
            rows = list(m.iter_blocks(ns_id))
        except BaseException:
            m.close()
            raise
        return _Opened(ns_id, m, segs, rows)

    def _install(self, o: _Opened) -> None:
        """Make a read manifest live: segments, the NVMe index and its accounting."""
        ns_id = o.ns_id
        self._manifests[ns_id] = o.manifest
        for seg, mtime, size in o.segs:
            self._segs[(ns_id, seg)] = [mtime, size]
            self._nvme_used += size
            self._rank_new((ns_id, seg))
        shared: dict[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]] = {}
        scopes: dict[str, str] = {}  # one string object per scope
        known = self._ns.get(ns_id)
        if known is not None:  # the records of a whole block share the namespace's tuple
            shared[known.group_sizes] = known.group_sizes
        for r in o.rows:
            # A step 1 row has no model or position: the namespace's one model, pos = key.
            rec = _NvRec(
                model=r.model or ns_id[:MODEL_LEN], pos=r.pos or r.key, parent=r.parent,
                tenant=r.tenant,
                scope_tag=r.scope_tag, nbytes=sum(n for _, n in r.segments),
                locs=r.locs, last_used=r.last_used,
                groups=shared.setdefault(r.groups, r.groups),
                scope=scopes.setdefault(r.scope, r.scope),
            )  # fmt: skip
            self._nv_add((ns_id, r.key), rec)

    def _open_late(self, ns_id: bytes) -> None:
        """Open a namespace's manifest after registration, then let NVMe on (no lock held)."""
        try:
            opened: _Opened | None = self._read_manifest(ns_id)
        except _NVME_ERRORS as exc:
            opened = None
            with self._cond:
                self._nvme_off(exc)
        with self._cond:
            if opened is not None:
                if ns_id in self._manifests or not self._nvme_enabled:
                    opened.manifest.close()
                else:
                    self._install(opened)
            info = self._ns.get(ns_id)
            if info is not None:
                info.nvme = self._wants_nvme(info)

    def _wants_nvme(self, info: _Ns) -> bool:
        """I3: every owner wants NVMe (no owner left: the flag stays as it was)."""
        return all(info.owners.values()) if info.owners else info.nvme

    def _set_nvme(self, info: _Ns) -> bool:
        """Set the namespace's NVMe flag; True when its manifest must be opened first.

        NVMe stays off for the namespace until then: a write never runs without its
        manifest.
        """
        want = self._wants_nvme(info)
        late = want and self._nvme_enabled and info.ns_id not in self._manifests
        info.nvme = want and not late
        # S1, from ``want``: while the manifest opens, saves are refused (S2), never kept.
        info.staging = want and bool(info.staging_by) and all(info.staging_by.values())
        return late

    def _attach_retired(self, nvme_dir: Path) -> None:
        """Persist the retired set next to the manifests (no lock held).

        An unreadable file leaves the set refusing isolated blocks (``_hidden``).
        """
        try:
            self._retired.attach(nvme_dir / RETIRED_NAME)
        except RetiredStoreError:
            pass  # logged by RetiredScopes; isolation refused until a later attach works

    def _read_reuse(self, nvme_dir: Path) -> tuple[ReuseDb | None, list[tuple[_Pos, PosCounters]]]:
        """Open ``reuse.db`` and read its rows (no lock held).

        A file that cannot be opened or read leaves the counters in memory only and sets
        ``reuse_persist_degraded``: no isolation property depends on it (fail open).
        """
        db: ReuseDb | None = None
        try:
            db = ReuseDb(nvme_dir / REUSE_NAME)
            return db, db.rows()
        except ReuseDbError as exc:
            if db is not None:
                db.close()
            self._reuse.persist_degraded = True
            log.warning("reuse counters are kept in memory only: %s", exc)
            return None, []

    def _adopt_reuse(self, db: ReuseDb | None, rows: list[tuple[_Pos, PosCounters]]) -> None:
        """Install the rows read, once the manifests are (``_cond`` held).

        A row whose position has no NVMe member goes (RAM-only counters are never kept,
        and the next write deletes the row). A position on NVMe with no row starts as new:
        no reloads, ``d = 1``, ``first_saved`` the oldest ``last_used`` of its members.
        """
        if db is None:
            return
        self._reuse_db = db
        self._reuse.load(rows)
        on_nvme = self._positions["nvme"]
        for pos, c in rows:
            if pos in on_nvme:
                continue
            if self._reuse.rows.get(pos) is c:
                self._reuse.forget(pos)  # only the file knew it
            else:
                self._reuse.mark(pos)  # a live RAM-only position: the row leaves the file
        for pos, iks in on_nvme.items():
            if pos in self._reuse.rows:
                continue
            members = sorted(
                (self._nv[ik] for ik in iks if ik in self._nv), key=lambda r: r.last_used
            )
            if not members:
                continue
            oldest = members[0]
            self._reuse.seed(
                pos,
                PosCounters(
                    first_saved=oldest.last_used, saver=oldest.tenant, depth=-1, d=1.0,
                    t=oldest.last_used,
                ),
            )  # fmt: skip

    def persist_reuse(self) -> None:
        """Write the changed counters of NVMe positions to ``reuse.db`` (no lock held).

        The dirty set is taken under ``_cond``; the write runs outside it, one writer at
        a time. A failed write keeps the rows dirty, sets ``reuse_persist_degraded`` and
        logs one warning; counting goes on. RAM-only positions are never written (Q10): a
        changed position without an NVMe member is deleted from the file instead.
        """
        with self._reuse_lock:
            with self._cond:
                db = self._reuse_db
                if db is None:
                    self._reuse.untrack()
                    return
                ups, dels = self._reuse.dirty()
                on_nvme = self._positions["nvme"] if self._nvme_enabled else {}
                keep = [(p, c) for p, c in ups if p in on_nvme]
                dels.extend(p for p, _ in ups if p not in on_nvme)
            if not keep and not dels:
                return
            try:
                db.write(keep, dels)
            except ReuseDbError as exc:
                with self._cond:
                    self._reuse.redirty(keep, dels)
                    first = not self._reuse.persist_degraded
                    self._reuse.persist_degraded = True
                if first:
                    log.warning("reuse counters not written, kept in memory: %s", exc)
                return
            with self._cond:
                self._reuse.persist_degraded = False

    def _nvme_present(self, info: _Ns, key: bytes) -> bool:
        entries = self._nvme_entries(info, key)
        return entries is not None and not self._hidden(entries[0].scope_tag)

    def _nvme_whole(self, info: _Ns, key: bytes) -> bool:
        """Is the block on NVMe with every group at the right size? (the index, no SQLite)"""
        if not (self._nvme_enabled and info.nvme and info.ns_id in self._manifests):
            return False
        rec = self._nv.get((info.ns_id, key))
        return rec is not None and rec.groups == info.group_sizes

    def _nvme_entries(self, info: _Ns, key: bytes) -> list[Entry] | None:
        """The block's NVMe records if every group is present with the right size, from
        the in-memory index (the manifest on disk may still lag it)."""
        if not self._nvme_whole(info, key):
            return None
        rec = self._nv[(info.ns_id, key)]
        locs = rec.locs
        return [
            Entry(
                rec.parent, g, Location(locs[3 * i], locs[3 * i + 1], locs[3 * i + 2]), n,
                rec.scope, rec.last_used, model=rec.model, pos=rec.pos, tenant=rec.tenant,
                scope_tag=rec.scope_tag,
            )
            for i, (g, n) in enumerate(rec.groups)
        ]  # fmt: skip

    def _touch_nvme(self, ns_id: bytes, key: bytes) -> None:
        if ns_id in self._manifests and self._nvme_enabled:
            self._journal.append(("touch", ns_id, key, time.time()))

    def _drop_nvme(self, ns_id: bytes, key: bytes) -> set[int]:
        """Forget the block's NVMe copy; returns the segments that held its records.

        The index forgets it now; its manifest rows go with the journal. The record
        bytes stay on disk until their whole segment is deleted."""
        if ns_id not in self._manifests:
            return set()
        rec = self._nv.get((ns_id, key))
        if rec is None:
            return set()
        self._journal.append(("del", ns_id, key))
        if self._evict_for is not None:
            self._count_eviction("nvme", rec.tenant, rec.model)
        self._nv_del((ns_id, key))
        evicted = self._evict_for is not None
        self._reuse_left(
            "nvme", (ns_id, key), rec.model, rec.pos, rec.tenant, rec.scope_tag, rec.nbytes,
            evicted,
        )  # fmt: skip
        b = self._ram.get((ns_id, key))
        if b is not None:
            b.durable = False
            self._cand_refresh((b.model, b.pos))
            if b.state == _VALID and self._nvme_on(ns_id):
                self._requeue_late((ns_id, key), b)  # its NVMe copy went: write it again
        return set(rec.locs[0::3])

    def _promote(
        self, pool: RamPool, slot: int, info: _Ns, key: bytes, entries: list[Entry]
    ) -> bool:
        """Read, check and decrypt the block's records straight into its slot. True when
        every group checks out with the registered size; False is a damaged record."""
        d = self._ns_dir(info.ns_id)
        buf: ReadBuffer = getattr(self._tls, "buf", None) or ReadBuffer()
        with pool.view(slot) as view:
            items = [
                (
                    e.loc,
                    key,
                    e.group,
                    view[info.offsets[e.group] : info.offsets[e.group] + info.groups[e.group]],
                )
                for e in entries
            ]
            try:
                got = read_records_into(d, items, self._data_key, buf)  # one read per adjacent run
            finally:
                for it in items:
                    it[3].release()  # the slot's view must not stay exported past ``with``
                items.clear()
            for e, n in zip(entries, got, strict=True):
                off, size = info.offsets[e.group], info.groups[e.group]
                if info.slot_frames:  # a trimmed frame: its header must account for its bytes
                    fr = None if n is None else slotframe.parse(view[off : off + n], size)
                    if fr is None or fr.total != n:
                        return False
                elif n != size:
                    return False
        return True

    def _writer_loop(self) -> None:
        while True:
            job = self._take_reclaim()
            if job is not None:
                self._run_reclaim(job)
                continue
            try:
                item = self._queue.get(timeout=RECLAIM_POLL_S)
            except queue.Empty:
                self._watermark_nvme()
                continue
            try:
                if item is None:
                    with self._cond:  # nobody is left to take a job: release its waiter
                        for j in self._reclaims:
                            j.done.set()
                        self._reclaims.clear()
                    return
                self._write_through(item)
            except Exception:
                log.exception("write-through failed")
            finally:
                self._queue.task_done()
            self._watermark_nvme()

    def _write_through(self, ik: _Ik) -> None:
        with self._cond:
            b = self._ram.get(ik)  # a queued block is never evicted: this is the one queued
        try:
            self._write_through_once(ik)
        finally:
            with self._cond:
                if b is not None:
                    b.queued = False  # whatever raised, the block is evictable again
                    if b.staging:
                        self._staging_settle(ik, b)  # S4, or S5 on every other path
                    else:
                        self._cand_refresh((b.model, b.pos))
                self._queue_late()  # one left the queue: a block that found it full may wait
                if len(self._journal) >= JOURNAL_MAX:
                    self._journal_wake.set()

    def _requeue_late(self, ik: _Ik, b: _Block) -> bool:
        """Wait in ``_late`` for another try at the NVMe write, at most ``LATE_RETRIES``
        times (lock held). False: not allowed, or out of retries."""
        if b.staging or b.queued or b.retries >= LATE_RETRIES:
            return False
        b.retries += 1
        b.retry_after = time.monotonic() + LATE_RETRY_S
        b.late = True
        self._late.append(ik)
        self._losses["write_requeued"] += 1
        return True

    def _unqueue(self, b: _Block) -> None:
        """The write is over. A staging block stays queued (never a victim) until
        ``_write_through`` settles it, in the same lock hold that clears the flag."""
        if not b.staging:
            b.queued = False

    def _write_through_once(self, ik: _Ik) -> None:
        """Write one queued block to NVMe (writer thread).

        Three steps. Under the lock: make room (a reclaim changes only the in-memory
        index; its manifest deletes and file removals are journalled, for the journal
        thread). Outside it: the records are encrypted and appended. Under the lock again: the block joins the NVMe index, where every
        read finds it, and its manifest rows are journalled. No disk call runs under the
        store lock.
        """
        ns_id, key = ik
        with self._cond:
            b = self._ram.get(ik)
            info = self._ns.get(ns_id)
            if b is None:
                return
            if info is None or not self._nvme_on(ns_id) or self._pool is None:
                self._unqueue(b)
                return
            if b.staging and self._hidden(b.scope_tag):
                self._unqueue(b)  # retired in flight: never written, dropped (S5)
                return
            # Bytes this block adds on disk, plus a header in case a new segment starts.
            need = (
                sum(
                    record_size(g, n, framed=self._codec != "none" and not info.slot_frames)
                    for g, n in info.groups.items()
                )
                + HEADER_LEN
            )
            self._evict_for = b.tenant
            busy = self._busy_plans
            try:
                room = self._make_nvme_room(need, b.tenant, ns_id)
            finally:
                self._evict_for = None
            if self._journal and self._journal[-1][0] == "unlink":
                # A reclaim: its rows and files go now, on the journal thread. The write
                # does not wait for them: the cap counts them gone already, and the
                # filesystem keeps a margin far larger than a few segments.
                self._journal_wake.set()
            if not room:
                self._unqueue(b)
                if not (busy != self._busy_plans and self._requeue_late(ik, b)):
                    b.write_skipped = True  # stays RAM only, evictable as a leaf
                return
            pool = self._pool
        try:  # a queued block is never evicted, so its slot is stable here
            with pool.view(b.slot) as view:
                payloads = {
                    g: bytes(view[info.offsets[g] : info.offsets[g] + n])
                    for g, n in info.groups.items()
                }
            writer = self._writers.get(ns_id)
            if writer is None:
                writer = SegmentWriter(
                    self._ns_dir(ns_id),
                    ns_id,
                    self._data_key,
                    SEGMENT_BYTES,
                    first_segment=self._seg_floor.get(ns_id, 1),
                    codec="none" if info.slot_frames else self._codec,
                    transform=self._transform_for(info.kv_dtype),
                )
                self._writers[ns_id] = writer
            locs = {}
            if info.slot_frames:  # the engine compressed it: keep header and stored bytes only
                payloads = {g: self._trim_slot_frame(info, g, p) for g, p in payloads.items()}
                pre = {}
            else:
                # a GPU codec takes the blocks waiting behind this one as one batch
                pre = self._ahead_frames(ik, payloads)
                if pre is None:
                    pre = self._encode_ahead(ik, ns_id, info, writer, payloads)
            for g, payload in payloads.items():
                locs[g] = (
                    writer.append(key, g, payload, encoded=pre[g])
                    if g in pre
                    else writer.append(key, g, payload)
                )
                self._cur_seg[ns_id] = locs[g].segment
                if self._codec != "none" and not info.slot_frames:  # as if uncompressed
                    self._compress_stats["blocks"] += 1
                    self._compress_stats["raw_record_bytes"] += record_size(g, len(payload))
                    self._compress_stats["stored_record_bytes"] += locs[g].length
                    tname = self._transform_name(writer.last_frame)
                    row = self._compress_by_transform.setdefault(
                        tname, {"blocks": 0, "raw_record_bytes": 0, "stored_record_bytes": 0}
                    )
                    row["blocks"] += 1
                    row["raw_record_bytes"] += record_size(g, len(payload))
                    row["stored_record_bytes"] += locs[g].length
            if b.staging:
                # Disk only: the RAM copy goes once the write has landed, so the rows are
                # in the manifest first (after the changes journalled before them).
                self._journal_drain()
                m = self._manifests[ns_id]
                for g, loc in locs.items():
                    m.put(
                        ns_id, key, b.parent, g, loc, info.groups[g], b.scope.hex(),
                        model=b.model, pos=b.pos, tenant=b.tenant, scope_tag=b.scope_tag,
                    )  # fmt: skip
        except (*_NVME_ERRORS, KeyError) as exc:
            with self._cond:
                self._unqueue(b)
                self._nvme_off(exc)
            return
        with self._cond:
            self._unqueue(b)
            for loc in locs.values():  # the records are on disk either way
                self._grow_seg(ns_id, loc.segment, loc.offset + loc.length)
            if not self._nvme_on(ns_id) or ns_id not in self._manifests:
                if b.staging:  # its rows were written: they go again
                    self._journal.append(("del", ns_id, key))
                return  # a RAM-only owner registered meanwhile: no row, stays RAM only
            now = self._clock()
            order = sorted(locs)
            if not b.staging:
                self._journal.append(
                    (
                        "put", ns_id, key, b.parent,
                        [(g, locs[g].segment, locs[g].offset, locs[g].length, info.groups[g])
                         for g in order],
                        b.scope.hex(), time.time(), b.model, b.pos, b.tenant, b.scope_tag,
                    )
                )  # fmt: skip
            b.durable = True
            self._cand_refresh((b.model, b.pos))
            rec = _NvRec(
                model=b.model, pos=b.pos, parent=b.parent, tenant=b.tenant,
                scope_tag=b.scope_tag, nbytes=sum(loc.length for loc in locs.values()),
                locs=tuple(x for g in order for x in (locs[g].segment, locs[g].offset, locs[g].length)),
                last_used=now, groups=info.group_sizes, scope=b.scope.hex(),
            )  # fmt: skip
            self._nv_add(ik, rec)
            self._reuse.nvme_written((b.model, b.pos), rec.nbytes, b.tenant)

    def _trim_slot_frame(self, info: _Ns, group: str, payload: bytes) -> bytes:
        """The part of a slot-frame payload worth writing to disk; counts what the engine did.
        A payload with no valid header is written whole (the engine reads it as a miss)."""
        st = self._slot_stats
        fr = slotframe.parse(payload, len(payload))
        if fr is None:
            st["invalid"] += 1
            return payload
        raw = fr.raw_len + slotframe.HEADER_LEN
        row = self._slot_by_group.setdefault(
            group, {"blocks": 0, "compressed_blocks": 0, "raw_bytes": 0, "stored_bytes": 0}
        )
        for d in (st, row):
            d["blocks"] += 1
            d["raw_bytes"] += raw
            d["stored_bytes"] += fr.total
        if fr.codec != slotframe.CODEC_RAW:
            st["compressed_blocks"] += 1
            row["compressed_blocks"] += 1
        else:
            why = slotframe.REASONS.get(fr.aux, "unknown")
            self._slot_reasons[why] = self._slot_reasons.get(why, 0) + 1
        return payload[: fr.total]

    def _ahead_frames(self, ik: _Ik, payloads: dict[str, bytes]) -> dict[str, bytes] | None:
        """The frames ``_encode_ahead`` made for this block, if every group's payload is still
        exactly what they were made from; ``None`` otherwise (the caller encodes afresh)."""
        made = self._ahead.pop(ik, None)
        if made is None:
            return None
        out: dict[str, bytes] = {}
        for g, p in payloads.items():
            got = made.get(g)
            if got is None or got[0] != p:
                return None
            out[g] = got[1]
        return out

    def _encode_ahead(
        self, ik: _Ik, ns_id: bytes, info: _Ns, writer: SegmentWriter, payloads: dict[str, bytes]
    ) -> dict[str, bytes]:
        """Frames for this block's groups; with a block codec that batches (``encode_many``)
        and more writes of the same namespace waiting in the queue, those are encoded in the
        same call (one device batch for many blocks) and their frames kept for their turn.
        Writer thread only. Never raises: ``{}`` means ``append`` encodes as it always did."""
        try:
            if self._codec == "none" or not callable(getattr(codecs.plugin(), "encode_many", None)):
                return writer.pre_encode(payloads)
            with self._queue.mutex:
                waiting = [
                    k
                    for k in list(self._queue.queue)[:AHEAD_ITEMS]
                    if k is not None and k[0] == ns_id and k != ik
                ]
            for k in [k for k in self._ahead if k not in set(waiting)]:
                del self._ahead[k]  # written meanwhile, dropped or hidden: not needed
            batch: list[tuple[_Ik, dict[str, bytes]]] = [(ik, payloads)]
            total = sum(len(p) for p in payloads.values())
            pool = self._pool
            for k in waiting:
                if k in self._ahead or pool is None:
                    continue
                with self._cond:
                    b = self._ram.get(k)
                    slot = b.slot if b is not None and b.queued else None
                if slot is None:
                    continue
                with pool.view(slot) as view:  # a queued block is never evicted
                    more = {
                        g: bytes(view[info.offsets[g] : info.offsets[g] + n])
                        for g, n in info.groups.items()
                    }
                size = sum(len(p) for p in more.values())
                if total + size > AHEAD_BYTES:
                    break
                batch.append((k, more))
                total += size
            if len(batch) == 1:
                return writer.pre_encode(payloads)
            flat = [(k, g, p) for k, pl in batch for g, p in pl.items()]
            frames = writer.encode_frames([p for _k, _g, p in flat])
            if frames is None:
                return {}
            mine: dict[str, bytes] = {}
            for (k, g, p), frame in zip(flat, frames, strict=True):
                if k == ik:
                    mine[g] = frame
                else:
                    self._ahead.setdefault(k, {})[g] = (p, frame)
            return mine
        except Exception as exc:  # noqa: BLE001 -- encode block by block instead
            log.warning("encoding ahead failed (%r); encoding block by block", exc)
            self._ahead.clear()
            return {}

    def _journal_loop(self) -> None:
        """The journal thread: apply the journal when asked, and every ``RECLAIM_POLL_S``
        (so the manifests are never far behind an idle store)."""
        while True:
            self._journal_wake.wait(RECLAIM_POLL_S)
            self._journal_wake.clear()
            if self._closed:
                return
            try:
                self._journal_drain()
                if self._tenant_dirty:
                    self._persist_tenants()  # a load's tenant changes: after their rows
                if self._late:
                    with self._cond:  # retries come due with no write to trigger them
                        self._queue_late()
            except Exception:
                log.exception("applying the manifest journal failed")

    def _journal_drain(self) -> None:
        """Apply the journal: manifest changes (one transaction per namespace), then the
        segment files to close and delete. Never called with the store lock held.

        One drainer at a time, each taking the whole journal, so changes reach the disk
        in the order they were made. A segment's file goes only after the rows of its
        blocks were deleted, so a manifest never names a record whose file is gone.
        """
        with self._journal_lock:
            with self._cond:
                ops, self._journal = self._journal, []
                manifests = dict(self._manifests)
            if not ops:
                return
            t0 = time.monotonic()
            js = self._journal_stats
            rows: dict[bytes, list[tuple[Any, ...]]] = {}
            files: list[tuple[Any, ...]] = []
            for op in ops:
                js["ops_" + op[0]] = js.get("ops_" + op[0], 0.0) + 1
                if op[0] in ("unlink", "close"):
                    files.append(op)
                else:
                    rows.setdefault(op[1], []).append((op[0], *op[2:]))
            try:
                for ns_id, changes in rows.items():
                    m = manifests.get(ns_id)
                    if m is not None:
                        m.apply(ns_id, changes)
                for op in files:
                    if op[0] == "close":
                        op[1].close()
                    else:
                        _seg_path(self._ns_dir(op[1]), op[2]).unlink(missing_ok=True)
            except _NVME_ERRORS as exc:
                with self._cond:
                    self._nvme_off(exc)
            took = time.monotonic() - t0
            js["drains"] += 1
            js["drain_s_sum"] += took
            js["drain_s_max"] = max(js["drain_s_max"], took)

    def _grow_seg(self, ns_id: bytes, seg: int, end: int) -> None:
        """A record now ends at ``end`` in ``seg``: its file is that long (lock held)."""
        rec = self._segs.get((ns_id, seg))
        if rec is None:
            rec = self._segs[(ns_id, seg)] = [self._clock(), 0]
            self._rank_new((ns_id, seg))
        if end > rec[1]:
            self._nvme_used += int(end - rec[1])
            rec[1] = end
            self._rank_dirty.add((ns_id, seg))

    def _make_nvme_room(
        self, need: int, for_tenant: bytes = b"", ns_id: bytes | None = None
    ) -> bool:
        """Reclaim whole segments until ``need`` more bytes fit (writer only).

        ``lru``: oldest first (step 1). ``fair``: ``_reclaim_segment``, which also keeps
        ``for_tenant`` under its ``max_nvme_pct`` cap, and lets the lock go between
        reclaims: then ``ns_id``, the namespace about to be written, must still have NVMe.
        """
        if need > self.cfg.nvme_cap_bytes:
            return False
        if self._policy.mode == "fair":
            return self._make_nvme_room_fair(need, for_tenant, ns_id)
        while self._nvme_used + need > self.cfg.nvme_cap_bytes:
            try:
                if not self._reclaim_oldest_segment():
                    return False
            except _NVME_ERRORS as exc:
                self._nvme_off(exc)
                return False
        return True

    def _make_nvme_room_fair(self, need: int, for_tenant: bytes, ns_id: bytes | None) -> bool:
        """``_make_nvme_room`` under ``fair``. The lock is let go between reclaims, so
        one write's room never holds it for more than one reclaim at a time.

        ``_evict_for`` (who the drops are charged to) is the caller's while a reclaim
        runs and None while the lock is let go: another thread's removals meanwhile are
        never charged to this writer, and its own setting never leaks into a reclaim.
        """
        cap = self._nvme_tenant_cap(for_tenant)
        if cap is not None and need > cap:
            return False
        taker = self._evict_for
        total = self.cfg.nvme_cap_bytes
        first = True
        try:
            while self._nvme_used + need > total or self._nvme_capped(for_tenant, need):
                if not first:
                    self._evict_for = None
                    self._cond.release()
                    os.sched_yield()
                    self._cond.acquire()
                    if not self._nvme_enabled or (ns_id is not None and not self._nvme_on(ns_id)):
                        return False  # NVMe went off, or a RAM-only owner registered
                first = False
                self._evict_for = taker
                try:
                    if not self._reclaim_segment(for_tenant, need):
                        return False
                except _NVME_ERRORS as exc:
                    self._nvme_off(exc)
                    return False
            return True
        finally:
            self._evict_for = taker

    def _reclaim_oldest_segment(self) -> bool:
        """Delete the oldest segment that can go, with its blocks; False when none can."""
        # Segments holding a keep-warm pin go after every other one (no pins: age order only).
        order = sorted(
            self._segs.items(), key=lambda kv: (bool(self._pin_segs.get(kv[0])), kv[1][0], kv[0])
        )
        passed: list[tuple[bytes, int]] = []
        for (ns_id, seg), _ in order:
            self._cascade_cap, self._cascade_hit = True, False
            try:
                plan = self._plan_reclaim(ns_id, seg)
            finally:
                self._cascade_cap = False
            if plan is None:
                if self._cascade_hit:
                    passed.append((ns_id, seg))
                continue  # a block in it, or a descendant, is busy in RAM
            self._apply_reclaim(ns_id, seg, plan)
            return True
        for ns_id, seg in passed:  # no other plan: take the cascade
            plan = self._plan_reclaim(ns_id, seg)
            if plan is not None:
                self._apply_reclaim(ns_id, seg, plan)
                return True
        return False

    def _apply_reclaim(
        self, ns_id: bytes, seg: int, plan: tuple[set[bytes], list[tuple[_Ik, _Block]]]
    ) -> None:
        """Drop a reclaim plan's blocks and delete the segment (and any it emptied)."""
        nvme_drop, ram_drop = plan
        touched = {seg}
        own = len(self._seg_bytes.get((ns_id, seg), ()))
        if len(nvme_drop) > own:
            self._losses["reclaim_cascade_dropped"] += len(nvme_drop) - own
        for key in nvme_drop:
            touched |= self._drop_nvme(ns_id, key)
            self._nvme_evictions += 1
        for ik, b in ram_drop:
            if self._ram.get(ik) is b:
                self._remove(ik, b)
                self._evictions += 1
        self._delete_segment(ns_id, seg)
        for other in touched - {seg}:
            if (
                ns_id in self._manifests
                and other != self._cur_seg.get(ns_id)
                and (ns_id, other) not in self._seg_bytes  # no record left in it
            ):
                self._delete_segment(ns_id, other)

    # ---- fair NVMe segments (writer thread, lock held) ------------------------------

    def _reclaim_segment(self, for_tenant: bytes = b"", need: int = 0) -> bool:
        """Under ``fair``: delete the best-scored segment that can go; False when none can.

        A ``for_tenant`` at its ``max_nvme_pct`` cap (with ``need`` more bytes) may only
        take a segment holding its own records. Every dropped block that is a member of
        a position takes the position's members in the other namespaces with it.
        """
        got = self._choose_segment(for_tenant, need)
        if got is None:
            return False
        ns_id, seg, plan = got
        recs = [self._nv[(ns_id, k)] for k in sorted(plan[0]) if (ns_id, k) in self._nv]
        self._note_reclaim(ns_id, seg, plan)
        self._apply_reclaim(ns_id, seg, plan)
        self._drop_position_peers(ns_id, recs)
        return True

    def _note_reclaim(
        self, ns_id: bytes, seg: int, plan: tuple[set[bytes], list[tuple[_Ik, _Block]]]
    ) -> None:
        """Count one fair reclaim for ``stats.reclaim``: why this segment, and how young it
        was next to the oldest one (a reclaim of a segment much younger than the oldest, for
        a reason other than "mostly garbage", is the eviction inversion seen on d5)."""
        dead, idle, over, neg_age = self._segment_score(ns_id, seg)
        reason = "dead" if dead else "idle" if idle else "over_share" if over else "oldest"
        made = self._segs.get((ns_id, seg), (0.0, 0.0))[0]
        oldest = min((v[0] for v in self._segs.values()), default=made)  # a cheap scan
        younger_s = max(0.0, made - oldest)
        st = self._reclaim_stats
        st["reclaims"] += 1
        st[f"by_{reason}"] += 1
        st["records_dropped"] += len(plan[0])
        st["younger_than_oldest_s_sum"] += younger_s
        st["younger_than_oldest_s_max"] = max(st["younger_than_oldest_s_max"], younger_s)
        if reason != "dead" and younger_s > 600.0:
            st["younger_by_over_10min"] += 1

    def _choose_segment(
        self, for_tenant: bytes, need: int
    ) -> tuple[bytes, int, tuple[set[bytes], list[tuple[_Ik, _Block]]]] | None:
        """The segment ``_reclaim_segment`` takes, with its plan; None when none can go.

        A capped tenant: ``_choose_capped``. Otherwise the cached ranking: the segments
        whose maps changed, ``RANK_SLICE`` more from the ring and the ``RANK_TOP`` best
        are rescored, then the best that ``_plan_reclaim`` allows wins, the writer's
        current segments last, after at most ``RECLAIM_TRIES`` plans. The cost per call
        is bounded by those constants plus the changes since the last call, not by the
        number of segments.
        """
        if self._nvme_capped(for_tenant, need):
            return self._choose_capped(for_tenant)
        self._cascade_cap = True
        try:
            return self._choose_segment_planned()
        finally:
            self._cascade_cap = False

    def _choose_segment_planned(
        self,
    ) -> tuple[bytes, int, tuple[set[bytes], list[tuple[_Ik, _Block]]]] | None:
        ctx = self._score_ctx()
        self._rank_refresh(ctx)
        current = set(self._cur_seg.items())
        passed: list[tuple[bytes, int]] = []
        held: list[tuple[tuple[Any, ...], int, tuple[bytes, int]]] = []
        later: list[tuple[bytes, int]] = []
        chosen: tuple[bytes, int, tuple[set[bytes], list[tuple[_Ik, _Block]]]] | None = None
        tries = plans = 0
        # A plan refused for a busy block does not use up a try (the next candidate is a
        # cheap alternative), within a bound of three times the tries.
        plan_cap = 3 * RECLAIM_TRIES
        while tries < RECLAIM_TRIES and plans < plan_cap:
            e = self._rank_pop()
            if e is None:
                break
            k = e[2]
            held.append(e)
            if k in current:
                later.append(k)
                continue
            tries += 1
            plans += 1
            busy = self._busy_plans
            self._cascade_hit = False
            plan = self._plan_reclaim(*k)
            if plan is not None:
                chosen = (k[0], k[1], plan)
                break
            if self._cascade_hit:
                passed.append(k)
            if busy != self._busy_plans or self._cascade_hit:
                tries -= 1
        for k in later:
            if chosen is not None or tries >= RECLAIM_TRIES or plans >= plan_cap:
                break
            tries += 1
            plans += 1
            busy = self._busy_plans
            self._cascade_hit = False
            plan = self._plan_reclaim(*k)
            if plan is not None:
                chosen = (k[0], k[1], plan)
                continue
            if self._cascade_hit:
                passed.append(k)
            if busy != self._busy_plans or self._cascade_hit:
                tries -= 1
        if chosen is None and passed:  # no other plan: the smallest evil is better than none
            self._cascade_cap = False
            plan = self._plan_reclaim(*passed[0])
            if plan is not None:
                chosen = (passed[0][0], passed[0][1], plan)
        for e in held:
            if chosen is None or e[2] != (chosen[0], chosen[1]):
                heapq.heappush(self._rank_heap, e)
        return chosen

    def _rank_pop(self) -> tuple[tuple[Any, ...], int, tuple[bytes, int]] | None:
        """The best valid entry of the two heaps, removed; None when both are empty."""
        heap, old = self._rank_heap, self._rank_old
        while heap or old:
            src = heap if not old or (heap and heap[0] < old[0]) else old
            e = heapq.heappop(src)
            if self._rank_ver.get(e[2]) == e[1] and e[2] in self._segs:
                return e
        return None

    def _choose_capped(
        self, tenant: bytes
    ) -> tuple[bytes, int, tuple[set[bytes], list[tuple[_Ik, _Block]]]] | None:
        """A tenant at its NVMe cap reclaims a segment of its own: the one where its share
        of the live bytes is largest (then the oldest). If even there the other tenants'
        live bytes outweigh its own, the write is refused instead (stays RAM only, as at
        the RAM cap): a capped tenant never destroys more of others' data than its own.
        """
        ctx = self._score_ctx(ratios=False)
        cands: list[tuple[float, float, tuple[bytes, int], int, int]] = []
        for k in self._capped_slice(tenant):
            seg = self._segs.get(k)
            if seg is None:
                continue
            own = others = 0
            for (_, t, tag), n in self._seg_acct.get(k, {}).items():
                if self._dead_cached(ctx, k[0], tag):
                    continue
                if t == tenant:
                    own += n
                else:
                    others += n
            if own:
                cands.append((-own / (own + others), seg[0], k, own, others))
        cands.sort()
        for _, _, k, own, others in cands[:RECLAIM_TRIES]:
            if own < others:
                return None
            plan = self._plan_reclaim(*k)
            if plan is not None:
                return k[0], k[1], plan
        return None

    def _capped_slice(self, tenant: bytes) -> list[tuple[bytes, int]]:
        """Up to ``CAPPED_SCAN`` of the tenant's segments; each call moves on to the next
        slice (wrapping), so a good segment past the first slice is reached in turn."""
        segs = self._tenant_segs.get(tenant, {})
        n = len(segs)
        if n <= CAPPED_SCAN:
            self._capped_pos.pop(tenant, None)
            return list(segs)
        start = self._capped_pos.get(tenant, 0) % n
        out = list(itertools.islice(segs, start, start + CAPPED_SCAN))
        if len(out) < CAPPED_SCAN:
            out += itertools.islice(segs, 0, CAPPED_SCAN - len(out))
        self._capped_pos[tenant] = start + CAPPED_SCAN
        return out

    def _rank_new(self, k: tuple[bytes, int]) -> None:
        """A new segment joins the ring (both modes; deleted ones are swept out here)."""
        if len(self._ring) > 2 * len(self._segs) + 1024:
            self._ring = [x for x in self._ring if x in self._segs]
            self._ring_pos = 0
        self._ring.append(k)
        self._rank_dirty.add(k)

    def _rank_push(self, k: tuple[bytes, int], ctx: _ScoreCtx) -> None:
        seg = self._segs.get(k)
        if seg is None:
            return
        dead, idle, over, neg_age = self._segment_score(k[0], k[1], ctx=ctx)
        ver = next(self._rank_vers)
        self._rank_ver[k] = ver
        heapq.heappush(self._rank_heap, ((-dead, -idle, -over, -neg_age, k), ver, k))

    def _rank_refresh(self, ctx: _ScoreCtx) -> None:
        """Rescore what changed, a slice of the ring and the current best (lock held)."""
        # Liveness, retirement or the grace ending change dead bytes everywhere: rare.
        sig = (
            frozenset(n for n, info in self._ns.items() if info.live),
            len(self._retired),
            self._grace_over(),
        )
        if sig != self._rank_sig:
            self._rank_sig = sig
            self._rank_dirty.update(self._segs)
        for k in self._rank_dirty:
            self._rank_push(k, ctx)
        self._rank_dirty.clear()
        ring = self._ring
        for _ in range(min(RANK_SLICE, len(ring))):
            if self._ring_pos >= len(ring):
                self._ring_pos = 0
            k = ring[self._ring_pos]
            self._ring_pos += 1
            self._rank_push(k, ctx)
        if not self._rank_old and len(self._rank_heap) > 2 * len(self._segs) + 1024:
            self._rank_old, self._rank_heap = self._rank_heap, []
        old = self._rank_old
        for _ in range(min(RANK_DRAIN, len(old))):
            e = old.pop()  # the last element: what is left is still a heap
            if self._rank_ver.get(e[2]) == e[1] and e[2] in self._segs:
                heapq.heappush(self._rank_heap, e)
        top: list[tuple[bytes, int]] = []
        while len(top) < RANK_TOP:
            got = self._rank_pop()
            if got is None:
                break
            top.append(got[2])
        for k in top:
            self._rank_push(k, ctx)

    def _score_ctx(self, *, ratios: bool = True) -> _ScoreCtx:
        """What every segment's score shares: computed once per choice."""
        return _ScoreCtx(
            ratios=self._nvme_over_ratios() if ratios else {},
            cutoff=self._clock() - self._policy.idle_nvme_s,
            dead_ns={},
            dead_tag={},
        )

    def _dead_cached(self, ctx: _ScoreCtx, ns_id: bytes, tag: bytes) -> bool:
        d = ctx.dead_ns.get(ns_id)
        if d is None:
            d = ctx.dead_ns[ns_id] = self._dead(ns_id, b"")
        if d or not tag:
            return d
        t = ctx.dead_tag.get(tag)
        if t is None:
            t = ctx.dead_tag[tag] = tag in self._retired
        return t

    def _segment_score(
        self, ns_id: bytes, seg: int, *, ctx: _ScoreCtx | None = None
    ) -> tuple[int, int, float, float]:
        """``(dead bytes, idle bytes, over-share bytes, -mtime)``, compared largest first.

        Dead: records of retired-scope or unregistered blocks, plus the whole file once no
        live record is left in it. Idle: live records unused for longer than
        ``idle_nvme_s``. Over-share: 1 when most of the live bytes are of pairs in the
        NVMe ``over_order``, else 0.
        """
        if ctx is None:
            ctx = self._score_ctx()
        k = (ns_id, seg)
        age, size = self._segs.get(k, (0.0, 0.0))
        dead = live = 0
        over = 0.0
        ratios = ctx.ratios
        acct = self._seg_acct.get(k)
        if acct:
            if self._dead_cached(ctx, ns_id, b""):
                live = dead = sum(acct.values())
            else:
                over_bytes = 0
                for (model, tenant, tag), n in acct.items():
                    live += n
                    if tag and self._dead_cached(ctx, ns_id, tag):
                        dead += n
                    elif ratios and (model, tenant) in ratios:
                        over_bytes += n
                # The shares say whose data goes, age says which of it. A segment counts as
                # over-share when most of its live bytes are, not by how far over: weighted
                # bytes put the fullest segments of an over-share tenant first, whatever
                # their age (the newest whole ones, and among those the namespaces whose
                # records are a few bytes longer: on d5 the 1024-token window groups, the
                # anchors of the last few prompts, with one tenant at 203 GB of a 60 GB share).
                over = 1.0 if over_bytes and 2 * over_bytes >= live else 0.0
        idle = self._idle_bytes(k, ctx, live - dead)
        # Only a segment with no live record left is reclaimed for its garbage (records
        # already dropped: their position left through a peer or a descendant). A half-dead
        # segment still holds live records, and what they are worth is not their bytes: one
        # window-group snapshot (an "anchor", saved only at a prompt's end) makes a whole
        # stored prefix loadable, and one prefix block carries every descendant. Such
        # segments wait for their age like any other (d5, office run: the anchor namespaces
        # kept one segment each, 30 anchors for 96,597 attention blocks, and 222 of 242
        # stored chains could not be matched).
        if live <= 0:
            dead += max(0, int(size) - HEADER_LEN)
        # A segment is as young as its newest use (a load touches records), so the old
        # segments of a chain still in use are not the first to go.
        use = self._seg_use.get(k)
        if use is not None and use[1] > age:
            age = use[1]
        if self._pin_segs.get(k):
            # A keep-warm pin holds a record here: the segment goes after every unpinned one
            # (and no earlier for being idle or over its share), but is never refused, so
            # pins cannot stop the tier from making room. ``dead`` still counts (retired).
            idle, over, age = 0, 0.0, max(age, self._clock())
        return dead, idle, over, -age

    def _idle_bytes(self, k: tuple[bytes, int], ctx: _ScoreCtx, live: int) -> int:
        """Live bytes of the segment's records last used before the idle cutoff."""
        use = self._seg_use.get(k)
        cutoff = ctx.cutoff
        if use is None or use[0] >= cutoff or live <= 0:
            return 0
        if use[1] < cutoff:
            return live
        n = 0
        for key, nb in self._seg_bytes.get(k, {}).items():
            rec = self._nv.get((k[0], key))
            if (
                rec is not None
                and rec.last_used < cutoff
                and not self._dead_cached(ctx, k[0], rec.scope_tag)
            ):
                n += nb
        return n

    def _nvme_over_ratios(self) -> dict[_Pair, float]:
        """``usage / share`` of every pair in the NVMe ``over_order`` (inf: no share)."""
        usage = self._usage("nvme")
        if not usage:
            return {}
        part = parts(self._capacity("nvme"), self._model_weights())
        share = shares(usage, part, self._weight)
        out: dict[_Pair, float] = {}
        for pair in over_order(usage, part, share):
            q = share.get(pair, 0.0)
            out[pair] = usage[pair] / q if q > 0 else float("inf")
        return out

    def _nvme_tenant_cap(self, tenant: bytes) -> float | None:
        pct = self._policy.tenant(tenant).max_nvme_pct
        if pct is None:
            return None
        return self._capacity("nvme") * pct / 100

    def _nvme_capped(self, tenant: bytes, need: int) -> bool:
        """``tenant`` (fair only) cannot add ``need`` bytes without passing its NVMe cap."""
        cap = self._nvme_tenant_cap(tenant) if self._policy.mode == "fair" else None
        if cap is None or self._tenant_nv.get(tenant, 0) + need <= cap:
            return False  # its bytes, dead ones too, fit: no need to count the live ones
        used = sum(
            n
            for (ns_id, _, t, tag), n in self._acct["nvme"].items()
            if t == tenant and not self._dead(ns_id, tag)
        )
        return used + need > cap

    def _drop_position_peers(self, ns_id: bytes, recs: list[_NvRec]) -> None:
        """Drop from their manifests the members, in other namespaces, of these positions.

        No bytes are freed (their segments stay). A member keeps presence through a valid
        RAM copy; one without is dropped only once it has no child in either tier, so
        presence stays prefix-closed in its namespace (members of a chain go leaf first).
        A member being promoted stays.
        """
        peers: set[_Ik] = set()
        for rec in recs:
            for ik in self._positions["nvme"].get((rec.model, rec.pos), ()):
                if ik[0] != ns_id:
                    peers.add(ik)
        pending = sorted(peers)
        while pending:
            rest: list[_Ik] = []
            for ik in pending:
                if ik not in self._nv:
                    continue
                b = self._ram.get(ik)
                if b is not None and b.state == _PROMOTING:
                    continue
                keeps = b is not None and b.state == _VALID
                if not keeps and (self._nv_kids.get(ik, 0) or self._children.get(ik, 0)):
                    rest.append(ik)
                    continue
                self._drop_nvme(*ik)
                self._nvme_evictions += 1
            if len(rest) == len(pending):
                break  # what is left has a child outside these positions: it stays
            pending = rest

    def _plan_reclaim(
        self, ns_id: bytes, seg: int
    ) -> tuple[set[bytes], list[tuple[_Ik, _Block]]] | None:
        """What deleting ``seg`` removes: (NVMe keys, RAM blocks), or None when busy.

        Every block with a record in the segment loses its NVMe copy. One with a valid
        RAM copy stays present; one without is gone, and so is every descendant (in
        either tier), so no stored block is left without its parent.
        """
        known = ns_id in self._manifests
        keys = list(self._seg_bytes.get((ns_id, seg), ())) if known else []
        nvme_drop: set[bytes] = set(keys)
        ram_drop: list[tuple[_Ik, _Block]] = []
        lost: list[bytes] = []
        for key in keys:
            b = self._ram.get((ns_id, key))
            if b is not None and b.state == _PROMOTING:
                self._busy_plans += 1
                return None  # being read from this very segment
            if b is None or b.state != _VALID:
                lost.append(key)
        if not lost:
            return nvme_drop, ram_drop
        seen = set(lost)
        while lost:
            parent = lost.pop()
            kids = set(self._ram_kids.get((ns_id, parent), ()))
            if known:
                on_nvme = self._nv_child.get((ns_id, parent))
                if on_nvme is not None:
                    if isinstance(on_nvme, bytes):
                        kids.add(on_nvme)
                    else:
                        kids.update(on_nvme)
            for kid in kids - seen:
                if self._cascade_cap and len(nvme_drop) - len(keys) > CASCADE_K * max(len(keys), 1):
                    self._cascade_hit = True
                    self._losses["reclaim_plans_refused_cascade"] += 1
                    return None  # it would take far more than the segment holds
                seen.add(kid)
                b = self._ram.get((ns_id, kid))
                if b is not None:
                    if b.state != _VALID or b.pins or b.queued:
                        self._busy_plans += 1
                        return None  # a busy descendant cannot be dropped now
                    ram_drop.append(((ns_id, kid), b))
                nvme_drop.add(kid)
                lost.append(kid)
        return nvme_drop, ram_drop

    def _delete_segment(self, ns_id: bytes, seg: int) -> None:
        """Take one segment out of the count and journal its file's removal (writer
        thread, lock held). The file goes with the next ``_journal_drain``, after the
        rows of its blocks."""
        if self._cur_seg.get(ns_id) == seg:
            writer = self._writers.pop(ns_id, None)
            self._cur_seg.pop(ns_id, None)
            if writer is not None:
                self._journal.append(("close", writer))  # the next write starts a new segment
        self._journal.append(("unlink", ns_id, seg))
        self._seg_floor[ns_id] = max(self._seg_floor.get(ns_id, 1), seg + 1)  # never reused
        rec = self._segs.pop((ns_id, seg), None)
        if rec is not None:
            self._nvme_used -= int(rec[1])
        k = (ns_id, seg)
        self._seg_bytes.pop(k, None)
        for (_, tenant, _), n in list(self._seg_acct.get(k, {}).items()):
            self._tenant_seg_charge(k, tenant, -n)  # normally none left: all were dropped
        self._seg_acct.pop(k, None)
        self._seg_use.pop(k, None)
        self._rank_ver.pop(k, None)
        self._rank_dirty.discard(k)

    # ---- attribution (lock held) ------------------------------------------------

    def _hidden(self, scope_tag: bytes) -> bool:
        """An isolated block that must not be served: its scope is retired, or the
        retired set cannot be trusted (fail closed). Sharing blocks are never hidden."""
        # Lock order: _cond, then RetiredScopes' lock; a slow retired.db write in
        # retire_scopes stalls this check (and so lookups) until it ends. Retires are rare.
        if not scope_tag:
            return False
        return self._retired.isolation_refused or scope_tag in self._retired

    def _dead(self, ns_id: bytes, scope_tag: bytes) -> bool:
        """Class dead: its namespace has no owner (released, or not registered within
        ``UNREGISTERED_GRACE_S`` of this store opening), or its scope is retired."""
        info = self._ns.get(ns_id)
        if info is None:
            if self._grace_over():
                return True
        elif not info.live:
            return True
        return bool(scope_tag) and scope_tag in self._retired

    def _dead_known(self, ns_id: bytes, scope_tag: bytes) -> bool:
        """``_dead`` without reading the clock: the grace as last seen (counter hooks)."""
        info = self._ns.get(ns_id)
        if info is None:
            if self._grace_done:
                return True
        elif not info.live:
            return True
        return bool(scope_tag) and scope_tag in self._retired

    def _grace_over(self) -> bool:
        if not self._grace_done:
            self._grace_done = self._clock() - self._opened_at >= UNREGISTERED_GRACE_S
        return self._grace_done

    def _charge(self, tier: Tier, acct: _Acct, n: int) -> None:
        book = self._acct[tier]
        total = book.get(acct, 0) + n
        if total:
            book[acct] = total
        else:
            book.pop(acct, None)

    def _charge_ram(self, ik: _Ik, b: _Block) -> None:
        """Count a block that just became valid in RAM: one pool slot.

        A staging block is never counted: it is a transfer, not storage, so it never
        weighs on its tenant's RAM cap or share (S8).
        """
        if b.charged or b.staging or self._pool is None:
            return
        b.charged = self._pool.slot_bytes
        self._charge("ram", (ik[0], b.model, b.tenant, b.scope_tag), b.charged)

    def _usage(self, tier: Tier) -> dict[_Pair, int]:
        out: dict[_Pair, int] = {}
        for (ns_id, model, tenant, tag), n in self._tier_acct(tier).items():
            if not self._dead(ns_id, tag):
                out[(model, tenant)] = out.get((model, tenant), 0) + n
        return out

    def _capacity(self, tier: Tier) -> int:
        """What the tier's cap limits: the pool's slots, or the NVMe segment-bytes cap."""
        if tier == "ram":
            pool = self._pool
            return pool.slots_total * pool.slot_bytes if pool is not None else 0
        return self.cfg.nvme_cap_bytes if self._nvme_enabled else 0

    def _model_weights(self) -> dict[bytes, int]:
        """Each live model's weight: the largest ``owner_weights`` value of its live owners."""
        owners: dict[bytes, set[str]] = {}
        for info in self._ns.values():
            if info.live:
                owners.setdefault(info.model, set()).update(info.owners)
        weights = self._policy.owner_weights
        out: dict[bytes, int] = {}
        for model, os_ in owners.items():
            got = [weights[o] for o in os_ if o in weights]
            out[model] = max(got) if got else DEFAULT_OWNER_WEIGHT
        return out

    def _weight(self, tenant: bytes) -> int:
        return self._policy.tenant(tenant).weight

    def _tier_acct(self, tier: Tier) -> dict[_Acct, int]:
        if tier == "nvme" and not self._nvme_enabled:
            return {}
        return self._acct[tier]

    def _pos_add(self, tier: Tier, pos: _Pos, ik: _Ik) -> None:
        self._positions[tier].setdefault(pos, set()).add(ik)

    def _pos_del(self, tier: Tier, pos: _Pos, ik: _Ik) -> None:
        members = self._positions[tier].get(pos)
        if members is None:
            return
        members.discard(ik)
        if not members:
            del self._positions[tier][pos]

    def _nv_add(self, ik: _Ik, rec: _NvRec) -> None:
        self._nv_del(ik)  # a rewrite replaces the old rows
        self._nv[ik] = rec
        pk = (ik[0], rec.parent)
        self._nv_kids[pk] = self._nv_kids.get(pk, 0) + 1
        had = self._nv_child.get(pk)
        if had is None:
            self._nv_child[pk] = ik[1]
        elif isinstance(had, bytes):
            self._nv_child[pk] = {had, ik[1]}
        else:
            had.add(ik[1])
        self._pos_add("nvme", (rec.model, rec.pos), ik)
        for seg, n in rec.segments.items():
            k = (ik[0], seg)
            self._seg_bytes.setdefault(k, {})[ik[1]] = n
            self._seg_charge(k, rec, rec.tenant, n)
            use = self._seg_use.get(k)
            if use is None:
                self._seg_use[k] = [rec.last_used, rec.last_used]
            else:
                use[0] = min(use[0], rec.last_used)
                use[1] = max(use[1], rec.last_used)
        self._charge("nvme", (ik[0], rec.model, rec.tenant, rec.scope_tag), rec.nbytes)

    def _nv_del(self, ik: _Ik) -> None:
        self._tenant_dirty.pop(ik, None)  # a stale change never reaches a rewritten row
        rec = self._nv.pop(ik, None)
        if rec is None:
            return
        pk = (ik[0], rec.parent)
        n = self._nv_kids.get(pk, 0) - 1
        if n > 0:
            self._nv_kids[pk] = n
        else:
            self._nv_kids.pop(pk, None)
        had = self._nv_child.get(pk)
        if isinstance(had, set):
            had.discard(ik[1])
            if len(had) == 1:
                self._nv_child[pk] = next(iter(had))
        elif had is not None:
            del self._nv_child[pk]
        self._pos_del("nvme", (rec.model, rec.pos), ik)
        for seg, nb in rec.segments.items():
            k = (ik[0], seg)
            self._seg_charge(k, rec, rec.tenant, -nb)
            keys = self._seg_bytes.get(k)
            if keys is not None:
                keys.pop(ik[1], None)
                if not keys:
                    del self._seg_bytes[k]
                    self._seg_acct.pop(k, None)
                    self._seg_use.pop(k, None)
        self._charge("nvme", (ik[0], rec.model, rec.tenant, rec.scope_tag), -rec.nbytes)

    def _seg_charge(self, k: tuple[bytes, int], rec: _NvRec, tenant: bytes, n: int) -> None:
        book = self._seg_acct.setdefault(k, {})
        a = (rec.model, tenant, rec.scope_tag)
        total = book.get(a, 0) + n
        if total:
            book[a] = total
        else:
            book.pop(a, None)
        self._tenant_seg_charge(k, tenant, n)
        self._rank_dirty.add(k)

    def _tenant_seg_charge(self, k: tuple[bytes, int], tenant: bytes, n: int) -> None:
        t = self._tenant_nv.get(tenant, 0) + n
        if t:
            self._tenant_nv[tenant] = t
        else:
            self._tenant_nv.pop(tenant, None)
        segs = self._tenant_segs.setdefault(tenant, {})
        got = segs.get(k, 0) + n
        if got:
            segs[k] = got
        else:
            segs.pop(k, None)
            if not segs:
                del self._tenant_segs[tenant]
                self._capped_pos.pop(tenant, None)

    def _nv_touch(self, ik: _Ik, now: float) -> None:
        """The block was used (a RAM hit or a promotion): its NVMe record is not idle."""
        rec = self._nv.get(ik)
        if rec is None:
            return
        rec.last_used = now
        for seg in rec.segments:
            use = self._seg_use.get((ik[0], seg))
            if use is not None and now > use[1]:
                use[1] = now
                self._rank_dirty.add((ik[0], seg))

    def _take_charge(self, b: _Block, tenant: bytes) -> None:
        """Last user pays: ``tenant`` now pays for every member of the position of ``b``."""
        pos = (b.model, b.pos)
        members = self._positions["ram"].get(pos, set()) | self._positions["nvme"].get(pos, set())
        for ik in members:
            rb = self._ram.get(ik)
            if rb is not None and rb.tenant != tenant:
                if rb.charged:
                    self._charge("ram", (ik[0], rb.model, rb.tenant, rb.scope_tag), -rb.charged)
                    self._charge("ram", (ik[0], rb.model, tenant, rb.scope_tag), rb.charged)
                used = self._pos_used.get(pos, rb.last_used)
                self._lru_del(pos, rb.tenant)
                if rb.state == _SAVING and not rb.staging:
                    self._unsaving(rb.tenant)
                    self._saving[tenant] = self._saving.get(tenant, 0) + 1
                rb.tenant = tenant
                self._lru_add(pos, tenant, used)
            rec = self._nv.get(ik)
            if rec is None or rec.tenant == tenant:
                continue
            self._charge("nvme", (ik[0], rec.model, rec.tenant, rec.scope_tag), -rec.nbytes)
            for seg, nb in rec.segments.items():
                self._seg_charge((ik[0], seg), rec, rec.tenant, -nb)
                self._seg_charge((ik[0], seg), rec, tenant, nb)
            rec.tenant = tenant
            self._charge("nvme", (ik[0], rec.model, rec.tenant, rec.scope_tag), rec.nbytes)
            self._tenant_dirty[ik] = tenant  # the manifest learns it outside the lock

    def _persist_tenants(self) -> None:
        """Write pending tenant changes to the manifests, one transaction each (no lock).

        Only namespaces whose NVMe is on are written; the others keep their changes
        pending until it is on again.
        """
        if not self._tenant_dirty:
            return  # nothing to write: no drain (it waits for the whole journal)
        self._journal_drain()  # the rows these changes name are on disk first
        with self._persist_lock:
            batches: dict[bytes, tuple[Manifest, list[tuple[bytes, bytes]]]] = {}
            with self._cond:
                for ik, tenant in list(self._tenant_dirty.items()):
                    m = self._manifests.get(ik[0])
                    if m is None or not self._nvme_on(ik[0]):
                        continue
                    del self._tenant_dirty[ik]
                    batches.setdefault(ik[0], (m, []))[1].append((ik[1], tenant))
            for ns_id, (m, changes) in batches.items():
                try:
                    m.set_tenants(ns_id, changes)
                except sqlite3.Error as exc:
                    with self._cond:
                        self._nvme_off(exc)
                    return

    def _tenant(self, tenant: bytes) -> _TenantStats:
        t = self._tenants.get(tenant)
        if t is None:
            t = self._tenants[tenant] = _TenantStats()
        return t

    def _count_eviction(self, tier: Tier, victim: bytes, model: bytes) -> None:
        """One block of ``victim`` in ``model`` left ``tier`` to make room for
        ``self._evict_for``. Counted per tenant and per (model, tenant)."""
        taker = self._evict_for if self._evict_for is not None else b""
        pair = self._pair_stats.get((model, victim))
        if pair is None:
            pair = self._pair_stats[(model, victim)] = _TenantStats()
            while len(self._pair_stats) > PAIR_STATS_MAX:
                self._pair_stats.popitem(last=False)
        else:
            self._pair_stats.move_to_end((model, victim))
        for t in (self._tenant(victim), pair):
            if tier == "ram":
                t.ram_evictions += 1
            else:
                t.nvme_evictions += 1
            t.evicted_by[taker] = t.evicted_by.get(taker, 0) + 1

    def _attribution_stats(self, reuse: dict[str, Any]) -> dict[str, Any]:
        """``dead_bytes``, ``by_tenant``, ``by_model`` and ``by_namespace`` for ``stats``.

        ``reuse`` is ``ReuseBook.report``: every tenant row and every (model, tenant) row
        carries its ``reuse`` map (zeros when it has none), and so does each
        ``by_model[m].reuse[t]``.
        """
        dead = {"ram": 0, "nvme": 0}
        by_tenant: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}
        by_ns: dict[str, dict[str, Any]] = {}

        def tenant_row(tenant: bytes) -> dict[str, Any]:
            row = by_tenant.get(tenant.hex())
            if row is None:
                row = by_tenant[tenant.hex()] = {
                    "ram_bytes": 0, "nvme_bytes": 0, "ram_evictions": 0,
                    "nvme_evictions": 0, "evicted_by": {}, "ram_tokens": 0, "nvme_tokens": 0,
                    "ram_share": 0.0, "nvme_share": 0.0,
                    "reuse": reuse["by_tenant"].get(tenant.hex()) or empty_report(),
                }  # fmt: skip
            return row

        weights = self._model_weights()
        usage = {tier: self._usage(tier) for tier in _TIERS}
        part = {tier: parts(self._capacity(tier), weights) for tier in _TIERS}
        share = {tier: shares(usage[tier], part[tier], self._weight) for tier in _TIERS}

        def model_row(model: bytes) -> dict[str, Any]:
            row = by_model.get(model.hex())
            if row is None:
                row = by_model[model.hex()] = {
                    "owners": set(), "last_owner": self._last_owner.get(model, ""),
                    "ram_bytes": 0, "nvme_bytes": 0,
                    "weight": weights.get(model, DEFAULT_OWNER_WEIGHT),
                    "ram_part": part["ram"].get(model, 0.0),
                    "nvme_part": part["nvme"].get(model, 0.0),
                    "tenants": {},
                    "reuse": {},
                }  # fmt: skip
            return row

        for ns_id, info in self._ns.items():
            by_ns[ns_id.hex()] = {
                "model": info.model.hex(), "role": info.role, "rank": info.rank,
                "owners": dict(info.owners), "live": info.live,
                "ram_bytes": 0, "nvme_bytes": 0, "staging": info.staging,
                "block_size": info.block_size,
            }  # fmt: skip
            model_row(info.model)["owners"].update(info.owners)
        for tier in _TIERS:
            for (ns_id, model, tenant, tag), n in self._tier_acct(tier).items():
                ns_row = by_ns.get(ns_id.hex())
                if ns_row is not None:
                    ns_row[f"{tier}_bytes"] += n
                if self._dead(ns_id, tag):
                    dead[tier] += n
                    continue
                tenant_row(tenant)[f"{tier}_bytes"] += n
                model_row(model)[f"{tier}_bytes"] += n
        by_pair: dict[_Pair, dict[str, Any]] = reuse["by_model_tenant"]
        pairs = set(usage["ram"]) | set(usage["nvme"]) | set(self._pair_stats)
        for model, tenant in sorted(pairs):
            pair = (model, tenant)
            t_row = tenant_row(tenant)
            m_row: dict[str, Any] = {}
            model_row(model)["tenants"][tenant.hex()] = m_row
            for tier in _TIERS:
                got = share[tier].get(pair, 0.0)
                m_row[f"{tier}_bytes"] = usage[tier].get(pair, 0)
                m_row[f"{tier}_share"] = got
                t_row[f"{tier}_share"] += got
            ps = self._pair_stats.get(pair)
            m_row["ram_evictions"] = ps.ram_evictions if ps is not None else 0
            m_row["nvme_evictions"] = ps.nvme_evictions if ps is not None else 0
            m_row["evicted_by"] = (
                {k.hex(): v for k, v in ps.evicted_by.items()} if ps is not None else {}
            )
        # Beside ``tenants``, not in its rows (whose shape Plan 2's tests fix): the pairs
        # listed there, and every pair with a position stored now in either view.
        for pair, r in sorted(by_pair.items()):
            if pair in pairs or _stored_now(r):
                model_row(pair[0])["reuse"][pair[1].hex()] = r
        for t_hex in reuse["by_tenant"]:  # a saver whose positions others pay for keeps its row
            tenant_row(bytes.fromhex(t_hex))
        for tenant, t in self._tenants.items():
            row = tenant_row(tenant)
            row["ram_evictions"] = t.ram_evictions
            row["nvme_evictions"] = t.nvme_evictions
            row["evicted_by"] = {k.hex(): v for k, v in t.evicted_by.items()}
            row["ram_tokens"] = t.ram_tokens
            row["nvme_tokens"] = t.nvme_tokens
        for row in by_model.values():
            row["owners"] = sorted(row["owners"])
        return {
            "dead_bytes": dead,
            "by_tenant": by_tenant,
            "by_model": by_model,
            "by_namespace": by_ns,
        }


def _stored_now(r: dict[str, Any]) -> bool:
    """A ``reuse`` map with a position stored now, in the charged or the saver view."""
    return bool(sum(r["charged"]["positions"].values()) or r["saver"]["positions"])


class _LiveView(Mapping[_Pos, tuple[bool, bool]]):
    """Where each stored position is, (in RAM, on NVMe), read when asked (lock held)."""

    def __init__(self, store: Store) -> None:
        self._s = store

    def __getitem__(self, pos: _Pos) -> tuple[bool, bool]:
        got = self._s._reuse_live(pos)
        if got is None:
            raise KeyError(pos)
        return got

    def __iter__(self) -> Iterator[_Pos]:
        p = self._s._positions
        return (pos for pos in {**p["ram"], **p["nvme"]} if pos in self)

    def __len__(self) -> int:
        return sum(1 for _ in self)


def _listed(entries: Iterable[tuple[int, _Pos]]) -> Iterator[_Pos]:
    return (pos for _, pos in entries)


def _sorted_del(lst: list[tuple[int, _Pos]], e: tuple[int, _Pos]) -> None:
    i = bisect.bisect_left(lst, e)
    if i < len(lst) and lst[i] == e:
        del lst[i]


def _ns_from_dirname(name: str) -> bytes | None:
    if len(name) != 64:
        return None
    try:
        return bytes.fromhex(name)
    except ValueError:
        return None
