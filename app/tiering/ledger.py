"""The disk ledger every session-state adapter shares: index, cap, free-space floor, eviction.

"Evict oldest, always save new": before a state is written, the least recently used states
(oldest save or restore) are deleted until it fits under the cap and leaves the volume its
free-space floor. A save is skipped only when the one new state alone is bigger than the cap
or than everything eviction could free. The index itself is bounded the same way.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

#: Every state file the ledger writes starts with this, so a directory shared with an operator's
#: own files can be cleaned without touching theirs.
FILE_PREFIX = "lmw-"

#: The one budget of a block reclaim ask: the daemon stops working for the call after this
#: long, and the client's socket gives up ``RECLAIM_SOCKET_MARGIN_S`` later (the same figure
#: as ``lmw_kv.client.RECLAIM_MARGIN_S``).
RECLAIM_DEADLINE_S = 3.0
RECLAIM_SOCKET_MARGIN_S = 2.0
#: The re-measure of the block files after an ask is bounded too.
REMEASURE_BUDGET_S = 5.0
#: The longest a save waits for its turn at the one-ask-at-a-time lock; past it the reclaim is
#: skipped and the save goes on with what room there is.
RECLAIM_LOCK_WAIT_S = 2.0
#: What a save holding its model's gate may spend on one reclaim phase (the gate failsafe is
#: re-armed for it): the lock, the ask and the re-measure.
RECLAIM_PHASE_MAX_S = (
    RECLAIM_LOCK_WAIT_S + RECLAIM_DEADLINE_S + RECLAIM_SOCKET_MARGIN_S + REMEASURE_BUDGET_S
)
#: After a failed, unknown or deadline-long ask no model asks the daemon for this long ...
RECLAIM_BACKOFF_S = 30.0
#: ... and after a prompt answer of "freed nothing" the same kind of ask waits this long.
RECLAIM_ZERO_BACKOFF_S = 2.0
#: What an earlier build named its files (a bare session hash and a counter).
_EARLIER_NAME = re.compile(r"^[0-9a-f]{32}-\d+\.bin$")


def is_ours(name: str) -> bool:
    """True for a file name the ledger wrote (now or in an earlier build)."""
    return name.endswith(".bin") and (
        name.startswith(FILE_PREFIX) or bool(_EARLIER_NAME.match(name))
    )


#: Never fill the volume: the model cache volume holds the weights too.
MIN_FREE_BYTES = 10 * 1000**3
MIN_FREE_FRACTION = 0.10
#: Bound on the file index itself (evict-oldest like everything else; never refuses an entry).
MAX_SESSIONS = 10_000


def disk_usage(path: Path) -> tuple[int, int]:
    """(total, free) bytes of the volume holding ``path``. Separate so tests can fake it."""
    u = shutil.disk_usage(path)
    return u.total, u.free


@dataclass
class Saved:
    """A session's state file."""

    filename: str
    tokens: int
    nbytes: int
    saved_at: float
    used_at: float = 0.0  # last save or restore: eviction is oldest-used first


@dataclass
class Stats:
    saves: int = 0
    save_failures: int = 0
    save_bytes: int = 0
    save_ms: float = 0.0
    restores: int = 0
    restore_failures: int = 0
    restore_bytes: int = 0
    restore_ms: float = 0.0
    evicted_by_cap: int = 0
    skipped_no_room: int = 0
    fallbacks: int = 0
    bypassed: int = 0  # short requests that went ahead of slot I/O still running
    pinned: int = 0
    affinity_hits: int = 0

    def as_dict(self) -> dict[str, float | int]:
        return dict(self.__dict__)


@dataclass
class SharedDisk:
    """The disk is shared with another user of the same cap (the vLLM block tier).

    ``cap_bytes`` is the one cap for everything on the disk, ``other_bytes()`` what the other
    user holds now, and ``floor_fraction`` the share of the volume kept free (the block
    daemon keeps 15 %, so states keep the same margin).
    """

    cap_bytes: int
    other_bytes: Callable[[], int]
    floor_fraction: float = 0.15
    #: ask the block daemon to free about n bytes (``dead_only``: only models no longer
    #: loaded); how many it freed. None: this deployment has no daemon to ask.
    reclaim: Callable[[int, bool], Awaitable[int]] | None = None
    #: re-measure ``other_bytes`` after a reclaim
    refresh: Callable[[], Awaitable[None]] | None = None
    #: one reclaim ask at a time across every model: each recomputes what it still needs from
    #: the re-measured figure once it holds it, so two saves never ask for the same bytes
    lock: asyncio.Lock | None = None


@dataclass
class DiskLedger:
    """One model's saved states on disk."""

    directory: Path | None
    sessions: dict[str, Saved] = field(default_factory=dict)
    stats: Stats = field(default_factory=Stats)
    max_bytes: int = 0
    bytes_per_token: float = 0.0  # learned from the last save
    n_files: int = 0
    shared: SharedDisk | None = None

    def total_bytes(self) -> int:
        return sum(s.nbytes for s in self.sessions.values())

    def unlink(self, filename: str) -> None:
        if self.directory is None:
            return
        try:
            (self.directory / filename).unlink(missing_ok=True)
        except OSError:
            logger.debug("cache: could not delete %s", filename, exc_info=True)

    def forget(self, session: str) -> None:
        s = self.sessions.pop(session, None)
        if s is not None:
            self.unlink(s.filename)

    def purge(self) -> None:
        for s in list(self.sessions.values()):
            self.unlink(s.filename)
        self.sessions.clear()

    def purge_orphans(self) -> None:
        """Delete state files left by an earlier run: nothing tracks them."""
        if self.directory is None:
            return
        try:
            for f in self.directory.glob("*.bin"):
                if is_ours(f.name):  # never an operator's own file
                    f.unlink(missing_ok=True)
        except OSError:
            logger.debug("cache: orphan sweep failed", exc_info=True)

    def new_filename(self, session: str) -> str:
        self.n_files += 1
        return f"{FILE_PREFIX}{session}-{self.n_files}.bin"

    def record(self, session: str, filename: str, tokens: int, nbytes: int, now: float) -> None:
        """A save finished: index it, delete the session's superseded file."""
        old = self.sessions.get(session)
        self.sessions[session] = Saved(filename, tokens, nbytes, now, now)
        if old is not None:
            self.unlink(old.filename)
        if tokens and nbytes:
            self.bytes_per_token = nbytes / tokens

    def limit(self) -> int:
        """The most bytes of states this model may hold: its own cap, and on a shared disk
        also what is left of the one cap after the other user's bytes."""
        if self.shared is None:
            return self.max_bytes
        left = self.shared.cap_bytes - self.shared.other_bytes()
        return min(self.max_bytes, max(0, left))

    def block_gap(self, need: int, session: str, *, own_evictable: bool = True) -> int | None:
        """Bytes of the OTHER user's blocks that would have to go for a state of ``need``
        bytes to fit under the shared cap and the free-space floor. ``own_evictable``: this
        model's other states are taken as gone (they are evicted first); else they count as
        fixed usage. Unclamped, so it can exceed what the blocks hold (then freeing every
        block would not be enough). None: no shared disk or no blocks."""
        sh = self.shared
        if sh is None:
            return None
        other = sh.other_bytes()
        if other <= 0:
            return None
        if need > self.max_bytes:
            return other + need  # over the model's own cap: no block can help
        old = self.sessions.get(session)
        others = self.total_bytes() - (old.nbytes if old else 0)
        used = 0 if own_evictable else others
        gap = used + need - (sh.cap_bytes - other)
        vol = self.volume()
        if vol is not None:
            gap = max(gap, self.floor(vol[0]) - (vol[1] + (others if own_evictable else 0) - need))
        return gap

    def block_shortfall(self, need: int, session: str, *, own_evictable: bool = False) -> int:
        """Bytes of the OTHER user's blocks to free for a state of ``need`` bytes to fit with
        no eviction of this model's own states (``own_evictable``: after they are all gone);
        0 when blocks are not what is in the way, never more than the blocks hold."""
        gap = self.block_gap(need, session, own_evictable=own_evictable)
        if gap is None:
            return 0
        return max(0, min(gap, self.shared.other_bytes()))  # type: ignore[union-attr]

    def floor(self, total: int) -> int:
        frac = self.shared.floor_fraction if self.shared is not None else MIN_FREE_FRACTION
        return max(MIN_FREE_BYTES, int(total * frac))

    def volume(self) -> tuple[int, int] | None:
        try:
            return disk_usage(self.directory) if self.directory is not None else None
        except OSError:
            return None

    def evict_lru(self, keep: str) -> int | None:
        """Delete the least recently used state other than ``keep``; its bytes, or None."""
        victims = [k for k in self.sessions if k != keep]
        if not victims:
            return None
        k = min(victims, key=lambda v: self.sessions[v].used_at)
        n = self.sessions[k].nbytes
        self.forget(k)
        self.stats.evicted_by_cap += 1
        return n

    def make_room(self, need: int, session: str, *, count: bool = True) -> bool:
        """Evict oldest-used states until a state of ``need`` bytes fits the cap and leaves
        the volume its free-space floor. False (nothing evicted) only when it cannot fit even
        with every other state gone: a save is never skipped for anything else."""
        old = self.sessions.get(session)
        old_b = old.nbytes if old else 0  # superseded by the new file right after
        others = self.total_bytes() - old_b
        vol = self.volume()
        if need > self.limit():
            fits = False
        else:
            fits = True
            if vol is not None:
                total, free = vol
                fits = free + others - need >= self.floor(total)
        if not fits:
            if count:
                self.stats.skipped_no_room += 1
                logger.info("cache: a %d byte state cannot fit; not saved", need)
            return False
        while True:
            used = self.total_bytes() - old_b
            vol = self.volume()
            over_cap = used + need > self.limit()
            low = vol is not None and vol[1] - need < self.floor(vol[0])
            if not over_cap and not low:
                return True
            n = self.evict_lru(session)
            if n is None:
                return True  # nothing left to evict; the precheck said it fits

    def evict_to_fit(self, keep: str) -> None:
        """After a save the real size is known: evict the others until cap and floor hold;
        drop the new state only when it alone cannot fit."""
        while True:
            vol = self.volume()
            over = (
                len(self.sessions) > MAX_SESSIONS
                or self.total_bytes() > self.limit()
                or (vol is not None and vol[1] < self.floor(vol[0]))
            )
            if not over:
                return
            if self.evict_lru(keep) is None:
                logger.info("cache: the new state alone is over the limits; dropped")
                self.stats.skipped_no_room += 1
                self.forget(keep)
                return
