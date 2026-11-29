"""llama.cpp adapter of the cache manager: session -> slot affinity plus slot save/restore.

llama-server keeps one prompt prefix per slot and spills evicted ones to a RAM cache that
drops them for good. A long agent session (tens of thousands of tokens, one turn every few
minutes) loses its prefix when other clients take the slots in between. This adapter keeps the
session's slot state on disk, through upstream llama-server features only: ``--slot-save-path``,
``POST /slots/{id}?action=save|restore|erase``, ``GET /slots`` and the per-request ``id_slot``.
Nothing is patched.

How it works, per model with the tier on (``app.tiering.manager`` decides that):

* A request whose prompt has at least ``min_tokens`` tokens is pinned to a slot (``id_slot``).
  Smaller requests are never pinned (a pinned request to a slot with another prompt bypasses
  llama.cpp's own RAM prompt-cache lookup, so pinning is only worth it where a state will be
  reused).
* The pinned slot is (a) the one still holding the session's prefix, or (b) an idle slot into
  which the session's saved file was just restored, or (c) an idle slot for a first turn.
* When a pinned request ends, its slot state is saved to ``<hash>-<n>.bin``, at most once per
  ``SAVE_MIN_INTERVAL_S`` per session. A slot whose newest state is not yet saved ("dirty") is
  saved before ANY other request of the model is forwarded: llama.cpp clears idle slots when a
  new task starts (``--cache-idle-slots`` with ``--kv-unified``, the default), and saving after
  that would write an empty state.
* The file is recorded only after the save returned OK and reported about as many tokens as the
  prompt had; the session's previous file is deleted once the new one is recorded. Cap, floor
  and eviction are the shared ledger's (``app.tiering.ledger``).
* Every failure falls back to plain forwarding. The tier never fails a client request.

A llama-server slot id is not returned in OpenAI-format responses, which is why the proxy assigns
slots itself and keeps its own books. ``GET /slots`` is used for the one thing it reports
reliably, whether a slot is processing.

One gate per model (``app.tiering.gate``) covers the books and the slot I/O that must not be
overtaken by another request's launch. It is taken only by ELIGIBLE requests (a session key and
a prompt of at least ``min_tokens``), from planning until the request has been handed to the
engine. Everything else (short or sessionless requests, most of the traffic) never takes it,
never asks ``GET /slots`` and never waits for slot I/O beyond a short bound. Why that is safe:

* llama-server with ``--kv-unified`` clears every idle slot when ANY new task starts. So (1) a
  dirty slot has to be saved before any launch, and (2) a slot that was just restored must not
  be cleared by another launch before its own request has launched.
* A request that is not eligible cannot be pinned, so it asks nothing of the tier but those two
  guarantees. It first waits until no restore/flush/dispatch is in flight (the gate is free)
  and, if a dirty slot still holds a state worth saving, flushes it itself; the wait is bounded
  by ``INELIGIBLE_WAIT_S``. After the bound it goes ahead: the in-flight state may be cleared
  by its launch, which only costs a later recompute of that one session (a save of a cleared
  slot is detected and discarded; a restored slot that was cleared just runs as a first turn).
  A multi-second restore or save therefore delays a short request by at most the bound.
* Saves are also done proactively: the moment a pinned request ends (or, when the previous save
  was too recent, when ``SAVE_MIN_INTERVAL_S`` has passed), so by the time other traffic
  arrives there is normally nothing dirty left and the short request does not wait at all.
* The one window left open on purpose: an ineligible request that has passed its wait can
  launch just as an eligible plan starts a restore. Closing it would mean holding the gate
  through every short request's dispatch, which is the head-of-line blocking this design
  removes; the cost of losing the race is one recompute.
* ``st.seq`` counts launches handed to the engine (``dispatched``), not plans: a request that
  never launched cleared nothing, so no book is discarded for it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from app.tiering.adapter import CacheCapabilities, CachePlan, CachePolicy, RequestCtx
from app.tiering.gate import Gate
from app.tiering.ledger import (
    RECLAIM_LOCK_WAIT_S,
    RECLAIM_PHASE_MAX_S,
    DiskLedger,
    Saved,
    SharedDisk,
)

logger = logging.getLogger(__name__)

#: A session's state is re-saved at most this often while it keeps going; the newest state
#: is still saved before any other request is forwarded (a "dirty" flush).
SAVE_MIN_INTERVAL_S = 30.0
#: A save must report at least this share of the prompt, or it is an empty/cleared slot.
SAVE_MIN_SHARE = 0.9
#: A saved state is not restored for a prompt shorter than this share of it (compaction).
RESTORE_MIN_SHARE = 0.5
#: How long the gate stays closed after a request was handed to the engine.
DISPATCH_HOLD_S = 0.2
#: Failsafe for a holder that stopped making progress: the gate is released this long after the
#: last sign of life. While a slot call is in flight the timer is re-armed to the call's own
#: timeout plus this margin (see ``_ArmedEngine``), so slow slot I/O never trips it.
GATE_FAILSAFE_S = 30.0
IO_TIMEOUT_S = 300.0
#: The longest a short/sessionless request waits for a restore or flush that is in flight.
INELIGIBLE_WAIT_S = 3.0
SLOTS_TIMEOUT_S = 5.0

CAPABILITIES = CacheCapabilities(
    session_state_io=True,
    ram_tier=True,  # the Linux page cache above the files (and llama.cpp's own --cache-ram)
    disk_tier=True,
    request_pinning=True,
    reports_cached_tokens=True,
    reports_tier_hits=True,  # derived: the adapter knows what it restored
    shared_pool_limits_restore=True,
)


class EngineError(Exception):
    """A slot call failed (HTTP error, timeout, refused)."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class Engine(Protocol):
    async def slots(self) -> list[dict[str, Any]]: ...
    async def save(self, slot: int, filename: str) -> dict[str, Any]: ...
    async def restore(self, slot: int, filename: str) -> dict[str, Any]: ...
    async def erase(self, slot: int) -> dict[str, Any]: ...


class HttpEngine:
    """The real llama-server, over an httpx.AsyncClient (its own timeouts are None)."""

    def __init__(self, client: Any, base_url: str) -> None:
        self._c = client
        self._base = base_url.rstrip("/")

    async def _call(
        self, method: str, path: str, body: dict[str, Any] | None, limit_s: float
    ) -> Any:
        try:
            r = await asyncio.wait_for(
                self._c.request(method, self._base + path, json=body), timeout=limit_s
            )
        except Exception as exc:  # noqa: BLE001
            raise EngineError(f"{type(exc).__name__}: {exc}") from exc
        if r.status_code >= 400:
            raise EngineError(f"HTTP {r.status_code}", status=r.status_code)
        try:
            return r.json()
        except Exception as exc:  # noqa: BLE001
            raise EngineError("bad JSON") from exc

    async def slots(self) -> list[dict[str, Any]]:
        d = await self._call("GET", "/slots", None, SLOTS_TIMEOUT_S)
        if not isinstance(d, list):
            raise EngineError("unexpected /slots body")
        return [dict(x) for x in d]

    async def save(self, slot: int, filename: str) -> dict[str, Any]:
        return dict(
            await self._call(
                "POST", f"/slots/{slot}?action=save", {"filename": filename}, IO_TIMEOUT_S
            )
        )

    async def restore(self, slot: int, filename: str) -> dict[str, Any]:
        return dict(
            await self._call(
                "POST", f"/slots/{slot}?action=restore", {"filename": filename}, IO_TIMEOUT_S
            )
        )

    async def erase(self, slot: int) -> dict[str, Any]:
        return dict(await self._call("POST", f"/slots/{slot}?action=erase", {}, IO_TIMEOUT_S))


class _ArmedEngine:
    """An Engine whose every call re-arms the plan's gate failsafe: a slow save or restore is
    progress, not a stuck holder, but a call that outlives its own timeout is."""

    def __init__(self, engine: Engine, arm: Any) -> None:
        self._e = engine
        self._arm = arm

    async def _call(self, limit_s: float, fn: Any, *args: Any) -> Any:
        self._arm(limit_s + GATE_FAILSAFE_S)
        try:
            return await fn(*args)
        finally:
            self._arm(GATE_FAILSAFE_S)

    def rearm(self, limit_s: float) -> None:
        """Keep the gate for ``limit_s`` more (plus the margin): a call that is not slot I/O."""
        self._arm(limit_s + GATE_FAILSAFE_S)

    async def slots(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = await self._call(SLOTS_TIMEOUT_S, self._e.slots)
        return out

    async def save(self, slot: int, filename: str) -> dict[str, Any]:
        out: dict[str, Any] = await self._call(IO_TIMEOUT_S, self._e.save, slot, filename)
        return out

    async def restore(self, slot: int, filename: str) -> dict[str, Any]:
        out: dict[str, Any] = await self._call(IO_TIMEOUT_S, self._e.restore, slot, filename)
        return out

    async def erase(self, slot: int) -> dict[str, Any]:
        out: dict[str, Any] = await self._call(IO_TIMEOUT_S, self._e.erase, slot)
        return out


@dataclass
class Book:
    """What the proxy believes a slot holds (the last pinned request's session)."""

    session: str
    tokens: int
    seq: int  # the launch counter when the request ended: intact while it is unchanged
    last_used: float
    dirty: bool = True  # newest state not on disk yet


@dataclass
class ModelState(DiskLedger):
    epoch: str = ""
    engine: Engine | None = None
    gate: Gate = field(default_factory=Gate)
    seq: int = 0
    book: dict[int, Book] = field(default_factory=dict)
    reserved: set[int] = field(default_factory=set)
    min_tokens: int = 32768


@dataclass
class SlotPlan(CachePlan):
    """What the proxy does for one request; ``slot`` None = forward unpinned."""

    state: ModelState = field(default_factory=lambda: ModelState(directory=None))
    session: str | None = None
    slot: int | None = None
    restored_tokens: int = 0
    restore_s: float | None = None
    holds_gate: bool = False
    _dispatched: bool = False
    _failsafe: asyncio.TimerHandle | None = None
    _hold_release: asyncio.TimerHandle | None = None

    @property
    def pinned(self) -> bool:
        return self.slot is not None


class LlamaCppAdapter:
    name: str = "llamacpp"
    capabilities: CacheCapabilities = CAPABILITIES
    reserved_body_fields: tuple[str, ...] = ("id_slot",)

    def __init__(self, *, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self._states: dict[str, ModelState] = {}
        self._tasks: set[asyncio.Task[Any]] = set()

    # ---- state -------------------------------------------------------------------
    def stats(self, model_id: str) -> dict[str, float | int] | None:
        st = self._states.get(model_id)
        if st is None:
            return None
        d = st.stats.as_dict()
        d["files"] = len(st.sessions)
        d["bytes_on_disk"] = st.total_bytes()
        return d

    def _state(
        self, model_id: str, policy: CachePolicy, epoch: str, directory: Path | None, engine: Engine
    ) -> ModelState:
        st = self._states.get(model_id)
        if st is None or st.epoch != epoch:
            if st is not None:
                st.purge()  # a saved state is only valid for one engine run
                st.book.clear()
            st = ModelState(directory=directory, epoch=epoch)
            self._states[model_id] = st
            st.purge_orphans()
        st.engine = engine
        st.directory = directory
        st.min_tokens = policy.min_tokens
        st.max_bytes = policy.max_bytes
        return st

    # ---- planning ----------------------------------------------------------------
    async def plan(self, ctx: RequestCtx, policy: CachePolicy) -> SlotPlan:
        """Decide the slot for one request. Never raises; the gate may stay held (see
        :meth:`dispatched`)."""
        engine = HttpEngine(ctx.client, ctx.base_url)
        return await self.plan_with(
            ctx.model.id,
            policy,
            ctx.epoch,
            ctx.directory,
            engine,
            ctx.session,
            ctx.prompt_tokens,
            shared=ctx.shared_disk,
        )

    async def plan_with(
        self,
        model_id: str,
        policy: CachePolicy,
        epoch: str,
        directory: Path | None,
        engine: Engine,
        session: str | None,
        prompt_tokens: int,
        shared: SharedDisk | None = None,
    ) -> SlotPlan:
        """:meth:`plan` with the engine given (tests pass a fake llama-server)."""
        st = self._state(model_id, policy, epoch, directory, engine)
        st.shared = shared
        plan = SlotPlan(state=st, session=session)
        if not (bool(session) and prompt_tokens >= st.min_tokens and directory is not None):
            # Not eligible for pinning: no gate, no /slots, bounded wait (see module docstring).
            await self._quiesce(st, engine)
            return plan
        await st.gate.acquire()
        plan.holds_gate = True
        self._arm(plan, GATE_FAILSAFE_S)
        eng: Engine = _ArmedEngine(engine, lambda d: self._arm(plan, d))
        did_io = False
        try:
            keep: int | None = None
            eligible = True
            slots: list[dict[str, Any]] = []
            try:
                slots = await eng.slots()
            except EngineError:
                eligible = False
            busy = {int(s.get("id", -1)) for s in slots if s.get("is_processing")}
            all_ids = [int(s["id"]) for s in slots if "id" in s]
            idle = [i for i in all_ids if i not in busy and i not in st.reserved]
            # (a) the slot still holds this session's prefix
            if eligible:
                for sid, b in st.book.items():
                    if b.session == session and sid in idle and b.seq == st.seq:
                        keep = sid
                        plan.slot = sid
                        st.stats.affinity_hits += 1
                        break
            # Newest states are saved before any other launch can clear the idle slots.
            did_io = await self._flush_dirty(st, eng, except_slot=keep) or did_io
            if eligible and plan.slot is None:
                saved = st.sessions.get(session or "")
                target = self._pick_slot(st, idle)
                if target is not None:
                    if saved is not None and prompt_tokens >= RESTORE_MIN_SHARE * saved.tokens:
                        did_io = True
                        # A failed restore leaves the request unpinned: llama.cpp picks a slot
                        # and recomputes; the session is saved again by a later turn.
                        if await self._restore(st, eng, plan, target, saved, idle):
                            plan.slot = target
                    else:
                        plan.slot = target
            if plan.slot is not None:
                plan.body_edits = {"id_slot": plan.slot}
                st.reserved.add(plan.slot)
                st.stats.pinned += 1
        except Exception:  # noqa: BLE001 -- the tier never fails a request
            logger.warning("cache(llamacpp): planning failed; forwarding unpinned", exc_info=True)
            plan.slot = None
            plan.body_edits = {}
        except BaseException:
            # Cancelled (the client went away) mid-plan: nobody else will release the gate.
            self._release(plan)
            raise
        if not did_io:
            self._release(plan)
        else:
            # Planning (the I/O) is over: from here the failsafe only guards the hand-off.
            self._arm(plan, GATE_FAILSAFE_S)
        return plan

    # ---- requests the tier does not pin --------------------------------------------
    @staticmethod
    def _flushable(st: ModelState) -> bool:
        return any(
            b.dirty and b.seq == st.seq and sid not in st.reserved and b.tokens >= st.min_tokens
            for sid, b in st.book.items()
        )

    async def _quiesce(self, st: ModelState, engine: Engine) -> None:
        """Before a request the tier does not pin is launched: wait (at most
        ``INELIGIBLE_WAIT_S``) for any restore/flush/hand-off in flight and save a dirty slot
        that still holds a state worth keeping. Never raises, never holds the gate afterwards."""
        if not st.gate.locked() and not self._flushable(st):
            return
        entered = False

        async def run() -> None:
            nonlocal entered
            await st.gate.acquire()
            entered = True
            try:
                await self._flush_dirty(st, engine, except_slot=None)
            except Exception:  # noqa: BLE001
                logger.debug("cache(llamacpp): flush before a launch failed", exc_info=True)
            finally:
                st.gate.release()

        t = asyncio.get_running_loop().create_task(run())
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        try:
            done, _ = await asyncio.wait({t}, timeout=INELIGIBLE_WAIT_S)
        except BaseException:
            if not entered:
                t.cancel()
            raise
        if t in done:
            return
        st.stats.bypassed += 1
        logger.info(
            "cache(llamacpp): slot I/O still running after %.1fs; a short request goes ahead",
            INELIGIBLE_WAIT_S,
        )
        if not entered:
            t.cancel()  # still queued for the gate: nothing to flush that others will not do

    @staticmethod
    def _pick_slot(st: ModelState, idle: list[int]) -> int | None:
        if not idle:
            return None

        def key(i: int) -> tuple[int, float]:
            b = st.book.get(i)
            return (0, 0.0) if b is None else (1, b.last_used)

        return min(idle, key=key)

    async def _flush_dirty(
        self, st: ModelState, engine: Engine, *, except_slot: int | None
    ) -> bool:
        did = False
        for sid in list(st.book):
            b = st.book.get(sid)
            if b is None or sid == except_slot or sid in st.reserved:
                continue
            if b.seq != st.seq:  # another launch already cleared it: nothing left to save
                if b.dirty:
                    st.book.pop(sid, None)
                continue
            if b.dirty and b.tokens >= st.min_tokens:
                did = True
                await self._save(st, engine, sid, b)
        return did

    async def _restore(
        self,
        st: ModelState,
        engine: Engine,
        plan: SlotPlan,
        target: int,
        saved: Saved,
        idle: list[int],
    ) -> bool:
        t0 = self._clock()
        attempts = [[target], [target] + [i for i in idle if i != target]]
        for n, erase in enumerate(attempts):
            if n:
                logger.info(
                    "cache(llamacpp): restore refused, making room (erasing %d slots)", len(erase)
                )
            for sid in erase:
                try:
                    await engine.erase(sid)
                except EngineError:
                    pass
                st.book.pop(sid, None)
            try:
                res = await engine.restore(target, saved.filename)
            except EngineError as exc:
                if exc.status == 400 and n + 1 < len(attempts):
                    continue
                st.stats.restore_failures += 1
                if exc.status == 400:
                    # a file the engine cannot read (gone, or from another engine run)
                    st.stats.fallbacks += 1
                    st.forget(plan.session or "")
                logger.info("cache(llamacpp): restore failed (%s); forwarding unpinned", exc)
                try:
                    await engine.erase(target)
                except EngineError:
                    pass
                return False
            dt = self._clock() - t0
            n_rest = int(res.get("n_restored", 0) or 0)
            st.stats.restores += 1
            st.stats.restore_bytes += int(res.get("n_read", 0) or 0)
            st.stats.restore_ms += dt * 1000.0
            plan.restored_tokens = n_rest
            saved.used_at = self._clock()
            plan.restore_s = round(dt, 4)
            st.book[target] = Book(plan.session or "", n_rest, st.seq, self._clock(), dirty=False)
            return True
        return False

    async def _make_room(self, st: ModelState, need: int, session: str, engine: Any = None) -> bool:
        """Room for a state: dead blocks of the shared disk first (only when the other
        user's bytes are what stands in the way, i.e. evicting this model's own states would
        not cover it), then this model's oldest states, then, only if freeing every block
        could let the state fit, the oldest live blocks. A daemon that fails or is slow just
        frees nothing (its client bounds the wait, and the shared disk then stops asking
        for a while); the model's own states are evicted all the same. ``engine``: the gate's
        engine wrapper, whose failsafe is kept armed while the daemon is asked."""
        ok = await self._room(st, need, session, getattr(engine, "rearm", None))
        if not ok:
            st.stats.skipped_no_room += 1  # once per skipped save, whatever stopped it
            logger.info("cache(llamacpp): a %d byte state does not fit; not saved", need)
        return ok

    async def _room(self, st: ModelState, need: int, session: str, rearm: Any) -> bool:
        await self._ask_blocks(st, need, session, dead_only=True, rearm=rearm)
        if st.make_room(need, session, count=False):
            return True
        # whatever the ask came to (another model's may have made the room meanwhile)
        await self._ask_blocks(st, need, session, dead_only=False, rearm=rearm)
        return st.make_room(need, session, count=False)

    async def _ask_blocks(
        self, st: ModelState, need: int, session: str, *, dead_only: bool, rearm: Any
    ) -> int | None:
        """One reclaim phase. The gap is worked out again once the (shared) ask lock is held,
        from the figure the previous ask left: a save that waited may need nothing now."""
        sh = st.shared
        if sh is None or sh.reclaim is None:
            return None
        if rearm is not None:
            rearm(RECLAIM_PHASE_MAX_S)  # waiting for the lock counts as progress
        held = False
        try:
            if sh.lock is not None:
                try:
                    async with asyncio.timeout(RECLAIM_LOCK_WAIT_S):
                        await sh.lock.acquire()
                except TimeoutError:  # the queue of asks is long: go on with what room there is
                    logger.debug("cache(llamacpp): block reclaim lock busy; not asking")
                    return None
                held = True
                if rearm is not None:
                    rearm(RECLAIM_PHASE_MAX_S)
            gap = st.block_gap(need, session)  # with this model's own states gone
            # blocks that cannot make it fit even if all of them go are left alone
            if not gap or gap <= 0 or gap > sh.other_bytes():
                return None
            n = st.block_shortfall(need, session) if dead_only else gap
            if n <= 0:
                return None
            return await self._reclaim_blocks(st, n, dead_only=dead_only)
        finally:
            if held and sh.lock is not None:
                sh.lock.release()
            if rearm is not None:
                rearm(0)

    async def _reclaim_blocks(self, st: ModelState, nbytes: int, *, dead_only: bool) -> int:
        sh = st.shared
        if sh is None or sh.reclaim is None:
            return 0
        try:
            freed = await sh.reclaim(nbytes, dead_only)  # bounded by the daemon's deadline
            if sh.refresh is not None:
                await sh.refresh()  # bounded; measures only if the figure is unsure
        except Exception:  # noqa: BLE001 -- the daemon is an optimisation
            logger.debug("cache(llamacpp): block reclaim failed", exc_info=True)
            return 0
        if freed:
            logger.info("cache(llamacpp): freed %d bytes of block files for a state", freed)
        return freed

    async def _save(self, st: ModelState, engine: Engine, slot: int, b: Book) -> bool:
        """Save ``slot`` (gate held by the caller). Records the file only when sane."""
        need = int(st.bytes_per_token * b.tokens)
        if not await self._make_room(st, need, b.session, engine):
            return False
        name = st.new_filename(b.session)
        t0 = self._clock()
        try:
            res = await engine.save(slot, name)
        except EngineError as exc:
            st.stats.save_failures += 1
            logger.info("cache(llamacpp): save failed (%s)", exc)
            st.unlink(name)
            return False
        n_saved = int(res.get("n_saved", 0) or 0)
        nbytes = int(res.get("n_written", 0) or 0)
        if n_saved < SAVE_MIN_SHARE * b.tokens:
            # a slot cleared by another launch saves "successfully" with zero tokens
            st.stats.save_failures += 1
            st.unlink(name)
            st.book.pop(slot, None)
            logger.info("cache(llamacpp): save held %d of %d tokens; discarded", n_saved, b.tokens)
            return False
        dt = self._clock() - t0
        st.record(b.session, name, n_saved, nbytes, self._clock())
        b.dirty = False
        b.tokens = max(b.tokens, n_saved)
        st.stats.saves += 1
        st.stats.save_bytes += nbytes
        st.stats.save_ms += dt * 1000.0
        st.evict_to_fit(keep=b.session)
        return b.session in st.sessions

    # ---- request lifecycle ---------------------------------------------------------
    def dispatched(self, plan: SlotPlan) -> None:
        """The request is about to be sent to the engine. This is the one place the launch
        counter moves (the launch may clear every other idle slot), for every request the proxy
        forwards, pinned or not. With the gate held, it is reopened shortly after, so a launch
        cannot overtake a restored slot's request."""
        if not plan._dispatched:
            plan._dispatched = True
            plan.state.seq += 1
        if not plan.holds_gate or plan._hold_release is not None:
            return
        plan._hold_release = asyncio.get_running_loop().call_later(
            DISPATCH_HOLD_S, self._release, plan
        )

    def _arm(self, plan: SlotPlan, delay_s: float) -> None:
        """(Re)start the plan's failsafe: release the gate ``delay_s`` from now."""
        if not plan.holds_gate:
            return
        if plan._failsafe is not None:
            plan._failsafe.cancel()
        plan._failsafe = asyncio.get_running_loop().call_later(delay_s, self._release, plan)

    def _release(self, plan: SlotPlan) -> None:
        if not plan.holds_gate:
            return
        plan.holds_gate = False
        for h in (plan._failsafe, plan._hold_release):
            if h is not None:
                h.cancel()
        plan.state.gate.release()

    def finish(self, plan: SlotPlan, *, ok: bool, prompt_tokens: int) -> None:
        """The request ended (any path). Never raises; may start a background save."""
        try:
            self._release(plan)
            st = plan.state
            if plan.slot is None or plan.session is None:
                return
            st.reserved.discard(plan.slot)
            if not ok:
                if plan._dispatched or plan.restored_tokens:
                    st.book.pop(plan.slot, None)
                # else: nothing was launched, the slot (and its book) are as they were
                if plan.restored_tokens:
                    self._spawn(self._erase_later(st, plan.slot))
                return
            b = Book(plan.session, max(prompt_tokens, plan.restored_tokens), st.seq, self._clock())
            st.book[plan.slot] = b
            if b.tokens < st.min_tokens:
                return
            saved = st.sessions.get(plan.session)
            age = self._clock() - saved.saved_at if saved is not None else None
            if age is None or age >= SAVE_MIN_INTERVAL_S:
                self._spawn(self._save_now(st, plan.slot, b))
            else:
                # Too soon for another save: do it when the interval is over rather than
                # leaving it to the next request (which would have to wait for it).
                slot = plan.slot
                asyncio.get_running_loop().call_later(
                    SAVE_MIN_INTERVAL_S - age + 0.01,
                    lambda: self._spawn(self._save_now(st, slot, b)),
                )
        except Exception:  # noqa: BLE001
            logger.debug("cache(llamacpp): finish failed", exc_info=True)

    def annotate(self, plan: SlotPlan | None, req: Any, cached: int | None) -> None:
        """Set the history row's tier columns for a pinned request (nothing for others)."""
        if plan is None or plan.slot is None:
            return
        try:
            nvme = min(plan.restored_tokens, cached) if (plan.restored_tokens and cached) else 0
            req.served_ram_tokens = 0
            req.served_nvme_tokens = nvme
            if cached is not None:
                req.served_gpu_tokens = max(cached - nvme, 0)
            if plan.restore_s is not None:
                req.load_s = plan.restore_s
        except Exception:  # noqa: BLE001
            logger.debug("cache(llamacpp): annotate failed", exc_info=True)

    # ---- background work -----------------------------------------------------------
    def _spawn(self, coro: Any) -> None:
        try:
            t = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()
            return
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _save_now(self, st: ModelState, slot: int, b: Book) -> None:
        # Take the gate at once when free: no other launch may clear the slot first.
        if not st.gate.try_acquire():
            return  # busy: the next plan() flushes this dirty slot before forwarding
        try:
            cur = st.book.get(slot)
            if cur is b and b.dirty and b.seq == st.seq and slot not in st.reserved and st.engine:
                await self._save(st, st.engine, slot, b)
        except Exception:  # noqa: BLE001
            logger.debug("cache(llamacpp): background save failed", exc_info=True)
        finally:
            st.gate.release()

    async def _erase_later(self, st: ModelState, slot: int) -> None:
        if st.engine is None:
            return
        try:
            await st.engine.erase(slot)
        except EngineError:
            pass
