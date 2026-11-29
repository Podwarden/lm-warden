"""The cache manager: the one place cache policy lives, whatever the engine.

The proxy makes ONE call around each request (``prepare`` before the engine call,
``dispatched`` when it is sent, ``settle`` when it ends). The manager reads the model's
policy, picks the engine's adapter and lets it do the engine-specific part. Engines with
no usable hook have no adapter here and are forwarded untouched, with the same accounting
the manager gives everyone (their tier columns stay NULL).

Adapters registered today: llama.cpp (session-state save/restore). The vLLM block connector
(``app/kv``, ``app/proxy/kv.py``) joins behind the same interface in a later step; MLX and
SGLang are capability records only (``app.tiering.capabilities``).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.runtime.backends.llamacpp.slot_dir import (
    disk_cap_bytes,
    disk_root,
    slot_state_dir,
    under_disk_root,
)
from app.tiering.adapter import CacheAdapter, CachePlan, CachePolicy, RequestCtx
from app.tiering.ledger import (
    RECLAIM_BACKOFF_S,
    RECLAIM_DEADLINE_S,
    RECLAIM_ZERO_BACKOFF_S,
    REMEASURE_BUDGET_S,
    SharedDisk,
)
from app.tiering.llamacpp import LlamaCppAdapter

logger = logging.getLogger(__name__)


def session_hash(token_id: str, model_id: str, session: str) -> str:
    """A session id scoped to its key and model (a hash, never the raw id)."""
    return hashlib.sha256(f"{token_id}\x00{model_id}\x00{session}".encode()).hexdigest()[:32]


#: How long a measurement of the block tier's bytes on the shared disk is reused.
BLOCK_USAGE_TTL_S = 15.0


def block_bytes_on_disk(root: Path) -> int:
    """Bytes of the block daemon's segment files under ``root`` (what its cap limits).

    Read from the disk, not from the daemon: it is right while the daemon is down or its
    model unloaded, which is when the old blocks still hold the disk.
    """
    total = 0
    try:
        for seg in root.glob("*/??????.seg"):
            try:
                total += seg.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


class CacheManager:
    def __init__(
        self,
        adapters: dict[str, CacheAdapter] | None = None,
        *,
        block_usage: Callable[[Path], int] = block_bytes_on_disk,
    ) -> None:
        self.adapters: dict[str, CacheAdapter] = adapters or {"llamacpp": LlamaCppAdapter()}
        self._block_usage = block_usage
        self._blocks_bytes = 0
        self._blocks_at = float("-inf")
        self._blocks_gen = 0  # moves when a measure in flight can no longer be believed
        self._reclaim_slow_until = float("-inf")
        self._zero_until: dict[bool, tuple[float, int, int]] = {
            True: (0.0, 0, 0),
            False: (0.0, 0, 0),
        }  # by dead_only: (until, the block figure and its generation when the daemon said 0)
        self._kv_minor: tuple[Any, int] | None = None  # (the client, its daemon's minor)
        self._reclaim_lock = asyncio.Lock()
        self._kv_client: Callable[[], Any] = lambda: None
        self._root: Path | None = None

    def set_kv_client_source(self, source: Callable[[], Any]) -> None:
        """Where to get the block daemon's client (None while it is down or not wanted)."""
        self._kv_client = source

    def _invalidate_blocks(self) -> None:
        """The figure is not to be trusted: measure again at the next use, and drop whatever
        measure is in flight (it started before what made the figure stale)."""
        self._blocks_gen += 1
        self._blocks_at = float("-inf")

    async def _measure_blocks(self, *, fresh_on_error: bool = True) -> None:
        if self._root is None:
            return
        gen = self._blocks_gen
        try:
            size = await asyncio.to_thread(self._block_usage, self._root)
        except Exception:  # noqa: BLE001 -- keep the last figure
            logger.debug("cache: block usage failed", exc_info=True)
            if gen == self._blocks_gen and fresh_on_error:
                self._blocks_at = time.monotonic()
            return
        if gen != self._blocks_gen:
            return  # a reclaim ended meanwhile: this figure predates it
        self._blocks_bytes = size
        self._blocks_at = time.monotonic()

    @staticmethod
    def _ask_daemon(
        client: Any, nbytes: int, dead_only: bool, minor: int | None
    ) -> tuple[str, int | None, int, float]:
        """(what happened, freed, daemon minor, seconds the daemon call took), on a worker
        thread. A daemon below minor 4 ignores the deadline and may keep deleting for up to
        a minute, so it is never sent a live reclaim; a dead-only one is sent but its outcome
        is unknown. ``minor`` None: ask the daemon (hello)."""
        if minor is None:
            hello = client.hello()
            if not isinstance(hello, dict):
                return "unreachable", None, 0, 0.0
            minor = int(hello.get("minor", 0) or 0)
        if minor < 3 or (minor < 4 and not dead_only):
            return "skipped", 0, minor, 0.0
        t0 = time.monotonic()
        freed = client.reclaim_nvme(int(nbytes), dead_only=dead_only, deadline_s=RECLAIM_DEADLINE_S)
        took = time.monotonic() - t0
        return ("failed" if freed is None else "reply"), freed, minor, took

    async def _reclaim_blocks(self, nbytes: int, dead_only: bool) -> int:
        """Ask the daemon (never the files: it owns them) to free ``nbytes`` of segments."""
        client = self._kv_client()
        now = time.monotonic()
        if client is None or now < self._reclaim_slow_until:
            return 0
        until, blocks, gen = self._zero_until[dead_only]
        if now < until and (blocks, gen) == (self._blocks_bytes, self._blocks_gen):
            # A 0 means no segment could go; a larger ask (a growing session) cannot do better
            # until something on the disk changed.
            return 0
        known = self._kv_minor[1] if self._kv_minor and self._kv_minor[0] is client else None
        try:
            what, freed, minor, took = await asyncio.to_thread(
                self._ask_daemon, client, nbytes, dead_only, known
            )
        except BaseException as exc:  # failed, or the caller gave up: the outcome is unknown
            self._kv_minor = None
            self._invalidate_blocks()
            self._reclaim_slow_until = time.monotonic() + RECLAIM_BACKOFF_S
            if isinstance(exc, Exception):
                logger.debug("cache: block reclaim failed", exc_info=True)
                return 0
            raise
        if what == "unreachable":
            self._kv_minor = None
            self._reclaim_slow_until = time.monotonic() + RECLAIM_BACKOFF_S
            return 0
        self._kv_minor = (client, minor)
        if what == "skipped":
            return 0
        if what == "failed" or took >= 0.9 * RECLAIM_DEADLINE_S:
            self._kv_minor = None  # a reconnect may meet another daemon
            self._reclaim_slow_until = time.monotonic() + RECLAIM_BACKOFF_S
        if what == "failed" or minor < 4:  # no deadline was kept: what it did is unknown
            self._invalidate_blocks()
            return max(0, int(freed or 0))
        n = max(0, int(freed or 0))
        if n == 0:
            self._zero_until[dead_only] = (
                time.monotonic() + RECLAIM_ZERO_BACKOFF_S,
                self._blocks_bytes,
                self._blocks_gen,
            )
            return 0
        self._blocks_gen += 1  # a measure in flight predates this reclaim
        self._blocks_bytes = max(0, self._blocks_bytes - n)  # in case the re-measure fails
        self._blocks_at = float("-inf")  # and the figure is an estimate until it is measured
        return n

    async def _refresh_blocks(self) -> None:
        """Measure the block files again if a reclaim left the figure unsure; bounded."""
        if self._blocks_at != float("-inf"):
            return
        try:
            await asyncio.wait_for(self._measure_blocks(fresh_on_error=False), REMEASURE_BUDGET_S)
        except TimeoutError:
            logger.debug("cache: block usage re-measure timed out")

    async def _shared_disk(self, directory: Path | None) -> SharedDisk | None:
        """Set when ``directory`` is on the KV disk: one cap and one floor for states and blocks."""
        root, cap = disk_root(), disk_cap_bytes()
        if directory is None or root is None or not cap or not under_disk_root(directory):
            return None
        self._root = root
        if time.monotonic() - self._blocks_at > BLOCK_USAGE_TTL_S:
            await self._measure_blocks()
        return SharedDisk(
            cap_bytes=cap,
            other_bytes=lambda: self._blocks_bytes,
            reclaim=self._reclaim_blocks,
            refresh=self._refresh_blocks,
            lock=self._reclaim_lock,
        )

    def adapter_for(self, model: Any) -> CacheAdapter | None:
        return self.adapters.get(str(getattr(model, "backend", None)))

    def directory(self, model: Any) -> Path | None:
        """The folder the tier keeps its files in, only while it exists (it is made at load)."""
        if self.adapter_for(model) is None:
            return None
        return slot_state_dir(model, must_exist=True)

    def active(self, model: Any) -> bool:
        return self.directory(model) is not None

    def reserved_fields(self, model: Any) -> tuple[str, ...]:
        a = self.adapter_for(model)
        return a.reserved_body_fields if a is not None else ()

    async def prepare(self, ctx: RequestCtx) -> CachePlan | None:
        """Before the request is forwarded. Never raises."""
        adapter = self.adapter_for(ctx.model)
        if adapter is None:
            return None
        policy = CachePolicy.from_model(ctx.model)
        if not policy.enabled:
            return None
        try:
            ctx.shared_disk = await self._shared_disk(ctx.directory)
            plan: CachePlan | None = await adapter.plan(ctx, policy)
            return plan
        except Exception:  # noqa: BLE001 -- the tier never fails a request
            logger.warning("cache: planning failed; forwarding as is", exc_info=True)
            return None

    def dispatched(self, model: Any, plan: CachePlan | None) -> None:
        a = self.adapter_for(model)
        if a is not None and plan is not None:
            a.dispatched(plan)

    def settle(
        self, model: Any, plan: CachePlan | None, req: Any, *, ok: bool, prompt_tokens: int
    ) -> None:
        """The request ended: history columns, then the adapter's own end-of-request work."""
        a = self.adapter_for(model)
        if a is None or plan is None:
            return
        a.annotate(plan, req, getattr(req, "cached_tokens", None))
        a.finish(plan, ok=ok, prompt_tokens=prompt_tokens)

    def stats(self, model: Any) -> dict[str, float | int] | None:
        a = self.adapter_for(model)
        return a.stats(model.id) if a is not None else None
