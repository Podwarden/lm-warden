"""Blocking, fail-open client for the KV store daemon.

Plain ``socket`` with a hard per-call deadline, safe to call from many threads:
each thread has its own connection and no lock, so one thread's slow call (a
promotion in ``begin_load``) never delays or fails another thread's. A thread's connection closes when the thread
ends. Any timeout, connection error, malformed reply or ``ok: false`` makes the call return ``None`` (``0`` for ``lookup``); nothing is
raised. A failed connection is dropped (a late reply could not be matched to its
request) and not retried by that thread for ``RETRY_AFTER_S``, so a dead or hung daemon
costs a thread at most one timeout per half second (one save deadline per
``SAVE_RETRY_AFTER_S`` after a save call). Failures are logged at most once
a minute.
"""

from __future__ import annotations

import itertools
import logging
import math
import socket
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import asdict
from typing import Any

from lmw_kv import calib
from lmw_kv import protocol as p
from lmw_kv.calib import TieredCounts
from lmw_kv.keys import Namespace

log = logging.getLogger("lmw_kv.client")

LOG_EVERY_S = 60.0
RETRY_AFTER_S = 0.5
#: ``begin_load`` may promote every key from NVMe: its deadline is the slow deadline
#: plus this much per key, at most ``LOAD_MAX_S``.
LOAD_PER_KEY_S = 0.05
LOAD_MAX_S = 30.0
#: ``register_ns`` runs once per namespace at engine start, never on a request path. It
#: may wait for the write queue to drain or a pool re-slab, so its deadline is generous,
#: and a call that fails on the transport (timeout, dropped connection) is tried once
#: more: registering is idempotent, and a failure here turns the engine's tier off for
#: its whole life.
REGISTER_TIMEOUT_S = 30.0
REGISTER_TRIES = 2
#: Deadline of ``begin_save``, ``commit_save`` and ``abort_save``. A save may wait in the
#: daemon: for the store lock (held by the writer while it records a block) and, in a
#: staging namespace, for room (``store.STAGING_SAVE_WAIT_S``). A timeout here costs more
#: than the wait: it drops the thread's connection, the daemon aborts every save begun
#: on it, and each later block of that prompt is refused for want of its parent.
SAVE_TIMEOUT_S = 2.0
#: After a save call fails on the transport, that thread makes no daemon call for this
#: long (instead of ``RETRY_AFTER_S``): a hung daemon then costs the engine one save
#: deadline every few seconds, not one per step.
SAVE_RETRY_AFTER_S = 5.0
_SAVE_OPS = frozenset(
    {"begin_save", "commit_save", "abort_save", "begin_saves", "commit_saves", "abort_saves"}
)
#: Most blocks in one ``begin_saves``, ``commit_saves`` or ``abort_saves`` frame; a larger
#: step is sent as several frames (each is one lock hold in the daemon).
SAVE_BATCH = 2048

#: ``reclaim_nvme``: the socket outlasts the daemon's own deadline (``deadline_s``) by this much.
RECLAIM_MARGIN_S = 2.0
#: ... and a longer deadline means the daemon's own cap (``store.RECLAIM_WAIT_S``).
RECLAIM_MAX_DEADLINE_S = 60.0


def _close_box(box: list[socket.socket | None]) -> None:
    sock, box[0] = box[0], None
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass


class _Conn:
    """One thread's connection, its unread bytes and its back-off.

    The socket is closed when this object is collected (the thread ended), so the
    daemon sees the connection drop and cleans up what the thread left open.
    """

    def __init__(self) -> None:
        self._box: list[socket.socket | None] = [None]
        self._finalizer = weakref.finalize(self, _close_box, self._box)
        self.buf = b""
        self.retry_at = 0.0
        #: the daemon's protocol minor as its ``hello`` on this connection said; None
        #: until asked (binary frames are sent only to a daemon that announced them)
        self.minor: int | None = None

    @property
    def sock(self) -> socket.socket | None:
        return self._box[0]

    @sock.setter
    def sock(self, s: socket.socket | None) -> None:
        self._box[0] = s

    def close(self) -> None:
        _close_box(self._box)
        self.minor = None


class Client:
    def __init__(
        self,
        socket_path: str,
        timeout_s: float = 0.05,
        slow_timeout_s: float = 2.0,
        load_per_key_s: float = LOAD_PER_KEY_S,
        register_timeout_s: float = REGISTER_TIMEOUT_S,
        save_timeout_s: float = SAVE_TIMEOUT_S,
    ) -> None:
        """``register_timeout_s`` is the deadline of each ``register_ns`` try (see
        ``REGISTER_TIMEOUT_S``). ``begin_load`` may promote every key from NVMe, so its
        deadline is ``slow_timeout_s + load_per_key_s * len(keys)``, at most
        ``LOAD_MAX_S``. ``save_timeout_s`` is the deadline of the save calls (see
        ``SAVE_TIMEOUT_S``)."""
        self.socket_path = socket_path
        self.save_timeout_s = save_timeout_s
        self.timeout_s = timeout_s
        self.slow_timeout_s = slow_timeout_s
        self.register_timeout_s = register_timeout_s
        self.load_per_key_s = load_per_key_s
        self._local = threading.local()  # one connection per calling thread
        self._all: weakref.WeakSet[_Conn] = weakref.WeakSet()
        self._all_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._last_log = float("-inf")

    def close(self) -> None:
        """Close every live thread's connection; each thread's next call fails once, then reconnects."""
        with self._all_lock:
            conns = list(self._all)
        for c in conns:
            sock = c.sock
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            c.close()

    def reset_backoff(self) -> None:
        """End every thread's back-off: its next call is sent, not dropped.

        For a caller that knows the daemon answers now (a new daemon just turned
        healthy). A thread whose call failed against a daemon that was not listening
        yet, or against the one before it, would otherwise drop each call it makes for
        up to ``RETRY_AFTER_S`` (``SAVE_RETRY_AFTER_S``) unsent, to a live daemon."""
        with self._all_lock:
            conns = list(self._all)
        for c in conns:
            c.retry_at = 0.0

    # ---- ops --------------------------------------------------------------------

    def hello(self) -> dict[str, Any] | None:
        """``{"protocol", "minor", "ram_path", "ram_bytes"}`` (no ``minor`` before minor 1)."""
        return self._call({"op": "hello"})

    def register_ns(
        self,
        ns: Namespace,
        groups: dict[str, int],
        nvme: bool = True,
        *,
        owner: str = "",
        model: bytes = b"",
        role: str = "attention",
        rank: int = 0,
        staging: bool = False,
        payload: str = "",
        raw_bytes: dict[str, int] | None = None,
    ) -> bytes | None:
        """``payload`` (minor 10, sent only when set): ``slotframe.PAYLOAD_FORMAT`` says the
        groups' bytes start with a slot-frame header. An older daemon ignores it, and then
        stores whole slots, which stays correct.

        ``nvme`` False: the namespace's blocks stay in RAM, never on NVMe.

        ``owner`` names who holds the namespace (NVMe is on only if every owner wants
        it); ``model`` (16 bytes) groups namespaces for accounting; ``role`` and ``rank``
        say which part of the model it is. A minor 0 daemon ignores them.

        ``staging`` (minor 2, sent only when true) asks the daemon to keep a block in
        RAM only while it moves to or from NVMe. An older daemon ignores it.

        A transport failure is tried once more (after the back-off); a refusal is not.
        """
        req = {
            "op": "register_ns",
            "namespace": asdict(ns),
            "groups": groups,
            "nvme": nvme,
            "owner": owner,
            "model": model.hex(),
            "role": role,
            "rank": rank,
        }
        if staging:
            req["staging"] = True
        if payload:
            req["payload"] = payload
            if raw_bytes:
                req["raw_bytes"] = raw_bytes
        for attempt in range(1, REGISTER_TRIES + 1):
            r, transport = self._call_once(req, self.register_timeout_s)
            if r is not None or not transport:
                break
            if attempt < REGISTER_TRIES:
                log.warning(
                    "KV daemon register_ns failed (try %d of %d); retrying", attempt, REGISTER_TRIES
                )
                time.sleep(max(0.0, self._conn().retry_at - time.monotonic()))
        if r is not None and attempt > 1:
            log.warning("KV daemon register_ns succeeded on try %d", attempt)
        return _unhex(r, "ns")

    def lookup(self, ns_id: bytes, keys: list[bytes]) -> int:
        r = self._call({"op": "lookup", "ns": ns_id.hex(), "keys": [k.hex() for k in keys]})
        n = r.get("n") if r else None
        return n if isinstance(n, int) and not isinstance(n, bool) else 0

    def lookup_many(self, queries: Sequence[tuple[bytes, Sequence[bytes]]]) -> list[int] | None:
        """``lookup`` for every (namespace id, keys) query in one call (minor 5, a binary
        frame): the stored-prefix length of each, or None when the call failed or the
        daemon is older. Queries that share one key list object send it once."""
        if not queries:
            return []
        r = self._call_bin(p.BIN_LOOKUP_MANY, lambda: p.pack_lookup_many(queries))
        counts = r.get("counts") if r else None
        if (
            not isinstance(counts, list)
            or len(counts) != len(queries)
            or not all(isinstance(n, int) and not isinstance(n, bool) for n in counts)
        ):
            return None
        # minor 6 adds the tiers of each prefix and the daemon's cost model; an older
        # daemon, or a malformed report, leaves them unknown (the plain list of counts)
        out = TieredCounts(counts)
        tiers = r.get("tiers") if r else None
        if (
            isinstance(tiers, list)
            and len(tiers) == len(counts)
            and all(
                isinstance(t, list)
                and len(t) == 5
                and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in t)
                for t in tiers
            )
        ):
            out.tiers = tiers
            out.lines = calib.lines_from_params(r.get("cost") if r else None)
        return out

    def begin_saves(self, blocks: Sequence[dict[str, Any]]) -> list[dict[str, int] | None] | None:
        """``begin_save`` for all the blocks of one engine step in one call (minor 5, a
        binary frame). Each block is a dict of ``begin_save``'s arguments as bytes, with
        ``ns`` for the namespace id (``depth`` an int or None). The reply has one entry
        per block, in order: its offsets, or None (already stored, no slot, parent
        missing). None for the whole call: it failed, the daemon is older, or a later
        frame of a large step failed (the frames that had begun are aborted)."""
        out: list[dict[str, int] | None] = []
        for i in range(0, len(blocks), SAVE_BATCH):
            part = blocks[i : i + SAVE_BATCH]
            r = self._call_bin(
                p.BIN_BEGIN_SAVES, lambda part=part: p.pack_begin_saves(part), self.save_timeout_s
            )
            offs = r.get("offsets") if r else None
            if not isinstance(offs, list) or len(offs) != len(part):
                begun = [(b["ns"], b["key"]) for b, o in zip(blocks, out, strict=False) if o]
                if begun:
                    self.abort_saves(begun)
                return None
            out.extend(o if isinstance(o, dict) else None for o in offs)
        return out

    def commit_saves(self, pairs: Sequence[tuple[bytes, bytes]]) -> bool | None:
        """``commit_save`` for every (namespace id, key) in one call (minor 5); True when
        the daemon took them all."""
        return self._pairs(p.BIN_COMMIT_SAVES, pairs)

    def abort_saves(self, pairs: Sequence[tuple[bytes, bytes]]) -> bool | None:
        """``abort_save`` for every (namespace id, key) in one call (minor 5)."""
        return self._pairs(p.BIN_ABORT_SAVES, pairs)

    def _pairs(self, op: int, pairs: Sequence[tuple[bytes, bytes]]) -> bool | None:
        ok: bool | None = True
        for i in range(0, len(pairs), SAVE_BATCH):
            part = pairs[i : i + SAVE_BATCH]
            if (
                self._call_bin(op, lambda part=part: p.pack_pairs(part), self.save_timeout_s)
                is None
            ):
                ok = None  # the rest is still sent: each frame stands alone
        return ok

    def begin_save(
        self,
        ns_id: bytes,
        key: bytes,
        parent: bytes,
        scope: bytes = b"",
        *,
        tenant: bytes = b"",
        scope_tag: bytes = b"",
        pos: bytes = b"",
        depth: int | None = None,
    ) -> dict[str, int] | None:
        """``tenant`` pays for the block, ``scope_tag`` names its isolation scope (empty
        for a sharing key), ``pos`` is its position key (sent only when set; the daemon
        uses ``key`` otherwise). ``depth`` (minor 2) is the block's index in its prefix chain,
        sent only when set; above 0 the daemon refuses a block whose parent is not stored."""
        req: dict[str, Any] = {
            "op": "begin_save",
            "ns": ns_id.hex(),
            "key": key.hex(),
            "parent": parent.hex(),
            "scope": scope.hex(),
            "tenant": tenant.hex(),
            "scope_tag": scope_tag.hex(),
        }
        if pos:
            req["pos"] = pos.hex()
        if depth is not None:
            req["depth"] = depth
        r = self._call(req, self.save_timeout_s)
        off = r.get("offsets") if r else None
        return off if isinstance(off, dict) else None

    def commit_save(self, ns_id: bytes, key: bytes) -> bool | None:
        r = self._call(
            {"op": "commit_save", "ns": ns_id.hex(), "key": key.hex()}, self.save_timeout_s
        )
        return True if r is not None else None

    def abort_save(self, ns_id: bytes, key: bytes) -> bool | None:
        r = self._call(
            {"op": "abort_save", "ns": ns_id.hex(), "key": key.hex()}, self.save_timeout_s
        )
        return True if r is not None else None

    def begin_load(
        self, ns_id: bytes, keys: list[bytes], *, tenant: bytes = b"", tag: str = ""
    ) -> tuple[int, list[dict[str, int]], int] | None:
        """``(handle, slots, nvme_blocks)``; ``slots`` may be shorter than ``keys``;
        ``nvme_blocks`` of them were promoted from NVMe by this call. A ``tenant`` takes
        over the charge of the loaded blocks. ``tag`` (minor 2, sent only when set) names
        the request, so its loads count once per position."""
        req: dict[str, Any] = {
            "op": "begin_load",
            "ns": ns_id.hex(),
            "keys": [k.hex() for k in keys],
            "tenant": tenant.hex(),
        }
        if tag:
            req["tag"] = tag
        r = self._call(req, self.load_timeout(len(keys)))
        if (
            r is None
            or not isinstance(r.get("handle"), int)
            or not isinstance(r.get("slots"), list)
        ):
            return None
        nvme = r.get("nvme", 0)
        if not isinstance(nvme, int) or isinstance(nvme, bool) or nvme < 0:
            nvme = 0
        return r["handle"], r["slots"], min(nvme, len(r["slots"]))

    def load_timeout(self, n_keys: int) -> float:
        """The ``begin_load`` deadline for ``n_keys`` keys."""
        return min(self.slow_timeout_s + self.load_per_key_s * max(n_keys, 0), LOAD_MAX_S)

    def end_load(self, handle: int, *, used: bool | None = None) -> bool | None:
        """``used`` (minor 2, sent only when set): True once every slot was copied and
        checked, which counts a reload of each loaded position."""
        req: dict[str, Any] = {"op": "end_load", "handle": handle}
        if used is not None:
            req["used"] = used
        # The slow deadline: it runs on the loading thread and waits for the store lock.
        # A timeout drops that thread's connection and holds its next load back for
        # ``RETRY_AFTER_S``, which turns a slow reply into a failed load.
        r = self._call(req, self.slow_timeout_s)
        return True if r is not None else None

    def record_hits(
        self,
        tag: str,
        ram_tokens: int,
        nvme_tokens: int,
        load_s: float,
        *,
        tenant: bytes = b"",
        owner: str = "",
    ) -> bool | None:
        r = self._call(
            {
                "op": "record_hits",
                "tag": tag,
                "ram_tokens": ram_tokens,
                "nvme_tokens": nvme_tokens,
                "load_s": load_s,
                "tenant": tenant.hex(),
                **({"owner": owner} if owner else {}),  # minor 13; older daemons ignore it
            },
            self.slow_timeout_s,  # as ``end_load``: the loading thread, behind the store lock
        )
        return True if r is not None else None

    # ---- minor 6 (an older daemon answers unknown_op: None) ------------------------

    def record_compute(self, tokens: int, seconds: float, owner: str = "") -> bool | None:
        """One prefill sample for ``owner``'s cost model: ``tokens`` computed in ``seconds``."""
        r = self._call(
            {
                "op": "calib_sample",
                "kind": "compute",
                "tokens": tokens,
                "seconds": seconds,
                **({"owner": owner} if owner else {}),  # minor 13
            }
        )
        return bool(r.get("recorded")) if r else None

    def record_decision(
        self,
        loaded_ram: int,
        loaded_nvme: int,
        skipped_ram: int,
        skipped_nvme: int,
        why: str = "",
        owner: str = "",
    ) -> bool | None:
        """Tell the daemon what the scheduler loaded and skipped (tokens) for one request."""
        r = self._call(
            {
                "op": "record_decision",
                "loaded_ram": loaded_ram,
                "loaded_nvme": loaded_nvme,
                "skipped_ram": skipped_ram,
                "skipped_nvme": skipped_nvme,
                "why": why,
                **({"owner": owner} if owner else {}),  # minor 13
            }
        )
        return True if r is not None else None

    def prefetch(self, ns_id: bytes, keys: Sequence[bytes], *, tenant: bytes = b"") -> int | None:
        """Ask the daemon to promote the NVMe-only blocks among ``keys`` into RAM, in the
        background (minor 7); the number queued, or None when it failed or the daemon is
        older. Never waits for a disk read: the daemon answers once the keys are queued."""
        r = self._call(
            {
                "op": "prefetch",
                "ns": ns_id.hex(),
                "keys": [k.hex() for k in keys],
                "tenant": tenant.hex(),
            },
            max(self.timeout_s, 0.25),
        )
        n = r.get("queued") if r else None
        return n if isinstance(n, int) and not isinstance(n, bool) else None

    def pin(
        self,
        ns_id: bytes,
        keys: Sequence[bytes],
        ttl_s: float,
        *,
        tenant: bytes = b"",
        preload: bool = False,
        session: bytes = b"",
    ) -> dict[str, Any] | None:
        """Keep the stored blocks among ``keys`` (or, with ``session`` and no keys, the prefix
        noted for that session tag) warm for ``ttl_s`` seconds (0 releases), minor 9;
        the daemon's counts (``pinned``, ``ram``, ``nvme``, ``missing``, ``refused``, ...), or
        None when it failed or the daemon is older."""
        r = self._call(
            {
                "op": "pin",
                "ns": ns_id.hex(),
                "keys": [k.hex() for k in keys],
                "tenant": tenant.hex(),
                "ttl_s": ttl_s,
                "preload": preload,
                "session": session.hex(),
            },
            self.slow_timeout_s,
        )
        return {k: v for k, v in r.items() if k not in ("id", "ok")} if r else None

    def note_session(
        self, session: bytes, tenant: bytes, ns_id: bytes, tips: Sequence[bytes]
    ) -> bool | None:
        """Tell the daemon where a session's stored prefix ends (minor 9): ``tips`` are keys of one
        namespace's chain, the deepest last. None when it failed or the daemon is older."""
        r = self._call(
            {
                "op": "note_session",
                "session": session.hex(),
                "tenant": tenant.hex(),
                "ns": ns_id.hex(),
                "tips": [k.hex() for k in tips],
            }
        )
        return True if r is not None else None

    def record_shadow(
        self,
        lookups: int,
        lookups_missed: int,
        matched_tokens: int,
        hypothetical_tokens: int,
        chunk_tokens: int,
        feature_on: bool,
    ) -> bool | None:
        """Add the scheduler's shadow counts (minor 8) to the daemon's ``stats.shadow``; None
        when it failed or the daemon is older."""
        r = self._call(
            {
                "op": "record_shadow",
                "lookups": lookups,
                "lookups_missed": lookups_missed,
                "matched_tokens": matched_tokens,
                "hypothetical_tokens": hypothetical_tokens,
                "chunk_tokens": chunk_tokens,
                "feature_on": feature_on,
            }
        )
        return True if r is not None else None

    def pop_hits(self, tag: str) -> dict[str, Any] | None:
        """The hits recorded for ``tag`` (forgotten once read); ``{}`` when the daemon
        answered and nothing was recorded; None only when the call failed."""
        # Read by LM Warden in a worker thread after the turn ends, so it may wait like the
        # other calls on the loading threads. With the 50 ms hot-path deadline a daemon busy
        # with saves made it time out, and the request's served tiers were recorded NULL.
        r = self._call({"op": "pop_hits", "tag": tag}, self.slow_timeout_s)
        if r is None:
            return None
        hits = r.get("hits")
        if hits is None:  # a daemon from before ``{}``: it answered, nothing recorded
            return {}
        return hits if isinstance(hits, dict) else None

    def stats(self) -> dict[str, Any] | None:
        r = self._call({"op": "stats"})
        st = r.get("stats") if r else None
        return st if isinstance(st, dict) else None

    # ---- minor 1 (a minor 0 daemon answers unknown_op: None) ---------------------

    def release_owner(self, owner: str) -> int | None:
        """Drop ``owner`` from every namespace; how many were left with no owner."""
        r = self._call({"op": "release_owner", "owner": owner}, self.slow_timeout_s)
        return _count(r, "released")

    def reclaim_nvme(
        self, nbytes: int, *, dead_only: bool = False, deadline_s: float | None = None
    ) -> int | None:
        """Ask the daemon to free about ``nbytes`` of NVMe (whole segments, dead namespaces
        first, then the oldest); how many bytes it freed. ``deadline_s``: the most the caller
        will wait (minor 4; a non-positive or non-finite value is ignored): the daemon stops
        deleting for the call by then (an older daemon ignores it) and the socket gives up
        ``RECLAIM_MARGIN_S`` after. A minor 2 daemon answers unknown_op: None."""
        req: dict[str, Any] = {
            "op": "reclaim_nvme",
            "bytes": int(nbytes),
            "dead_only": bool(dead_only),
        }
        wait = max(self.slow_timeout_s, 90.0)
        if (
            isinstance(deadline_s, int | float)
            and not isinstance(deadline_s, bool)
            and math.isfinite(deadline_s)
            and deadline_s > 0
        ):
            d = min(float(deadline_s), RECLAIM_MAX_DEADLINE_S)
            req["deadline_s"] = d
            wait = d + RECLAIM_MARGIN_S
        return _count(self._call(req, wait), "freed")

    def retire_scopes(self, tags: Sequence[bytes]) -> int | None:
        """Retire isolation scope tags for good (idempotent); how many were new."""
        r = self._call(
            {"op": "retire_scopes", "scope_tags": [t.hex() for t in tags]}, self.slow_timeout_s
        )
        return _count(r, "added")

    def set_policy(self, policy: dict[str, Any]) -> bool | None:
        """Send the eviction policy (PROTOCOL.md ``set_policy``); True once applied."""
        r = self._call({"op": "set_policy", "policy": policy}, self.slow_timeout_s)
        return True if r is not None else None

    # ---- minor 2 (an older daemon answers unknown_op: None) -----------------------

    def top_reused(
        self,
        *,
        model: bytes | None = None,
        tenant: bytes | None = None,
        view: str = "admin",
        n: int = 10,
    ) -> list[dict[str, Any]] | None:
        """The most reloaded stored positions as label rows (PROTOCOL.md ``top_reused``);
        None when the daemon cannot say (down, slow, or a minor 1 daemon)."""
        req: dict[str, Any] = {"op": "top_reused", "view": view, "n": n}
        if model:
            req["model"] = model.hex()
        if tenant:
            req["tenant"] = tenant.hex()
        r = self._call(req, self.slow_timeout_s)
        rows = r.get("rows") if r else None
        if not isinstance(rows, list) or not all(isinstance(x, dict) for x in rows):
            return None
        return rows

    # ---- transport --------------------------------------------------------------

    def _call(self, req: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any] | None:
        return self._call_once(req, timeout_s)[0]

    def _call_once(
        self, req: dict[str, Any], timeout_s: float | None = None
    ) -> tuple[dict[str, Any] | None, bool]:
        """(reply or None, whether a None came from the transport rather than a refusal)."""
        return self._exchange(
            req["op"], lambda rid: p.encode({**req, "id": rid}), timeout_s, retry_stale=True
        )

    def _call_bin(
        self, op: int, payload: Callable[[], bytes], timeout_s: float | None = None
    ) -> dict[str, Any] | None:
        """One binary frame (minor 5); None when it failed, or when the daemon on this
        connection did not announce minor 5: a frame is never sent to a daemon that could
        not read it, so a mismatched pair only loses the cache (fail open)."""
        name = p.BIN_OPS[op]
        conn = self._conn()
        if conn.minor is None or conn.sock is None:
            if time.monotonic() < conn.retry_at:
                return None
            # on this thread's connection, with the deadline of the call it precedes
            hello = self._call({"op": "hello"}, timeout_s)
            if hello is None or conn.sock is None:
                return None
            minor = hello.get("minor", 0)
            ok = hello.get("protocol") == p.VERSION and isinstance(minor, int)
            conn.minor = minor if ok and not isinstance(minor, bool) else -1
        if conn.minor < p.BIN_MINOR:
            self._note(f"{name}: the daemon is older than this client (no binary frames)")
            return None
        try:
            body = payload()
        except (ValueError, KeyError, TypeError) as exc:
            self._note(f"{name}: {exc}")
            return None
        return self._exchange(name, lambda rid: p.frame(op, rid, body), timeout_s)[0]

    def _exchange(
        self,
        name: str,
        make: Callable[[int], bytes],
        timeout_s: float | None,
        *,
        retry_stale: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        """``retry_stale``: a call that finds its thread's connection closed by the daemon
        since the thread's last call (the daemon restarted) is made once more on a new
        connection, inside the same deadline. Without it every thread of a pool failed
        its first call after a restart, and three such threads in a row looked like a
        dead daemon to a liveness check. Never for a binary frame: a new connection may
        be a daemon of another minor, so the frame waits for its ``hello``."""
        deadline = time.monotonic() + (self.timeout_s if timeout_s is None else timeout_s)
        conn = self._conn()
        if time.monotonic() < conn.retry_at:
            return None, True
        for last in (not retry_stale, True):
            reused = conn.sock is not None
            try:
                reply = self._roundtrip(conn, make, deadline)
                break
            except (OSError, ValueError, p.ProtocolError) as exc:
                conn.close()
                conn.buf = b""
                conn.minor = None
                if not last and reused and isinstance(exc, ConnectionError):
                    continue  # the old connection was dead: once more on a new one
                back_off = SAVE_RETRY_AFTER_S if name in _SAVE_OPS else RETRY_AFTER_S
                conn.retry_at = time.monotonic() + back_off
                self._note(f"{name}: {exc or type(exc).__name__}")
                return None, True
        if reply.get("ok") is not True:  # the connection is fine; this request was not
            self._note(f"{name} refused: {reply.get('error')}")
            return None, False
        return reply, False

    def _conn(self) -> _Conn:
        c: _Conn | None = getattr(self._local, "conn", None)
        if c is None:
            c = self._local.conn = _Conn()
            with self._all_lock:
                self._all.add(c)
        return c

    def _roundtrip(
        self, conn: _Conn, make: Callable[[int], bytes], deadline: float
    ) -> dict[str, Any]:
        sock = conn.sock or self._connect(conn, deadline)
        rid = next(self._ids) & 0xFFFFFFFF  # a binary frame carries 32 bits of it
        sock.settimeout(_left(deadline))
        sock.sendall(make(rid))
        while b"\n" not in conn.buf:
            sock.settimeout(_left(deadline))
            chunk = sock.recv(65536)
            if not chunk:
                raise ConnectionError("daemon closed the connection")
            conn.buf += chunk
            if len(conn.buf) > p.MAX_LINE:
                raise ValueError("reply too long")
        line, _, conn.buf = conn.buf.partition(b"\n")
        reply = p.decode(line)
        if reply.get("id") != rid:
            raise ValueError("reply does not match the request")
        return reply

    def _connect(self, conn: _Conn, deadline: float) -> socket.socket:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(_left(deadline))
            s.connect(self.socket_path)
        except BaseException:
            s.close()
            raise
        conn.sock = s
        conn.buf = b""
        conn.minor = None
        return s

    def _note(self, msg: str) -> None:
        now = time.monotonic()
        if now - self._last_log >= LOG_EVERY_S:
            self._last_log = now
            log.warning("KV daemon call failed, continuing without it: %s", msg)


def _left(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("deadline passed")
    return left


def _unhex(r: dict[str, Any] | None, field: str) -> bytes | None:
    v = r.get(field) if r else None
    try:
        return bytes.fromhex(v) if isinstance(v, str) else None
    except ValueError:
        return None


def _count(r: dict[str, Any] | None, field: str) -> int | None:
    v = r.get(field) if r else None
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None
