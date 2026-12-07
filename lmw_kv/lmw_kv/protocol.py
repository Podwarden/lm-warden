"""Wire protocol of the KV store daemon, version 1, minor 12.

One JSON object per line (UTF-8, ``\\n`` terminated) in each direction over a
Unix stream socket. A request is ``{"op": str, "id": int, ...}``; the reply is
``{"id": int, "ok": bool, ...}`` and, when ``ok`` is false, an ``error`` string
``"<code>: <message>"``. Byte fields (keys, ids) are lower-case hex. The
protocol is engine-neutral: it speaks of namespaces, block keys, groups and byte
slots, nothing else. ``PROTOCOL.md`` is the full reference.

Minor 1 adds optional fields (each with a stated default, so a minor 0 request means
what it always meant) and three ops; minor 2 adds more optional fields and the op
``top_reused``; minor 3 adds the op ``reclaim_nvme``; minor 4 its field ``deadline_s``.
The daemon ignores fields it does not know.

Minor 5 adds binary request frames for the hot path (``BIN_OPS``): a whole engine step's
saves in one call, and the lookups of one request in one call, with keys as raw bytes.
A frame starts with ``BIN_MAGIC``, a byte no JSON line starts with, so both kinds share
a connection; every reply is still a JSON line. The ``pack_*`` and ``unpack_*``
functions below are the reference encoding.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from typing import Any

VERSION = 1
MINOR = 13
MAX_LINE = 8 << 20  # bytes per request or reply line, and per binary frame payload

#: First minor with binary frames and the batch ops; an adapter that needs them checks it.
BIN_MINOR = 5
#: First byte of a binary request frame (a JSON line starts with ``{``).
BIN_MAGIC = 0xB5
#: Frame header: magic, op code, request id, payload length (little-endian).
BIN_HEADER = struct.Struct("<BBII")
BIN_LOOKUP_MANY = 1
BIN_BEGIN_SAVES = 2
BIN_COMMIT_SAVES = 3
BIN_ABORT_SAVES = 4
#: Binary op code -> its name (in logs, errors and the daemon's dispatch).
BIN_OPS: dict[int, str] = {
    BIN_LOOKUP_MANY: "lookup_many",
    BIN_BEGIN_SAVES: "begin_saves",
    BIN_COMMIT_SAVES: "commit_saves",
    BIN_ABORT_SAVES: "abort_saves",
}
#: Most queries, or blocks, in one frame (a ``u16`` count).
BIN_MAX_ITEMS = 0xFFFF
#: ``lookup_many``: a query's key count that means "the previous query's keys".
SAME_KEYS = 0xFFFFFFFF
KEY_LEN = 32
TAG_LEN = 16
#: One ``begin_saves`` block before its scope bytes: ns, key, parent, pos, tenant, scope
#: tag, depth (-1: none), flags, scope length.
_SAVE = struct.Struct("<32s32s32s32s16s16siBB")
_F_TENANT, _F_SCOPE_TAG, _F_POS = 1, 2, 4
#: Minor 12: a speculative block (a per-chunk window snapshot). An older daemon ignores the bit
#: and stores it as any other block.
_F_SPEC = 8
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")

# op -> the request fields it takes (besides "op" and "id"); every field added in
# minor 1 is optional (the comments give the default).
OPS: dict[str, tuple[str, ...]] = {
    "hello": (),
    # nvme: true; owner: ""; model: "" (16 bytes); role: "attention"; rank: 0;
    # staging (minor 2): false
    "register_ns": ("namespace", "groups", "nvme", "owner", "model", "role", "rank", "staging"),
    "lookup": ("ns", "keys"),
    # tenant, scope_tag: "" (16 bytes); pos: the key (32 bytes); depth (minor 2): unknown
    "begin_save": ("ns", "key", "parent", "scope", "tenant", "scope_tag", "pos", "depth"),
    "commit_save": ("ns", "key"),
    "abort_save": ("ns", "key"),
    # tenant: ""; tag (minor 2): none, a load that never counts a reload
    "begin_load": ("ns", "keys", "tenant", "tag"),
    "end_load": ("handle", "used"),  # used (minor 2): unknown, no reload
    # tenant: ""; owner (minor 13): "" (the model id whose cost model learns the load)
    "record_hits": ("tag", "ram_tokens", "nvme_tokens", "load_s", "tenant", "owner"),
    "pop_hits": ("tag",),
    "stats": (),
    # minor 1
    "release_owner": ("owner",),
    "retire_scopes": ("scope_tags",),
    "set_policy": ("policy",),
    # minor 2: model, tenant (16 bytes, default any); view "admin" or "holder"; n 1 to 50
    "top_reused": ("model", "tenant", "view", "n"),
    # minor 3: bytes (int, 1 to 2**50); dead_only (default false); minor 4: deadline_s (number,
    # the caller's own wait: the daemon stops working for it then; older daemons ignore it)
    "reclaim_nvme": ("bytes", "dead_only", "deadline_s"),
    # minor 6: the load-or-recompute cost model. kind "compute" (a prefill sample: tokens
    # computed, seconds), "ram" or "nvme" (a load sample); both optional ops, fail open
    # minor 13: owner "" (the model id; "" is the shared model, or the one model served)
    "calib_sample": ("kind", "tokens", "seconds", "owner"),
    # what the scheduler decided to load and skip (tokens), and why
    "record_decision": ("loaded_ram", "loaded_nvme", "skipped_ram", "skipped_nvme", "why", "owner"),
    # minor 7: promote the NVMe-only blocks among the keys into RAM in the background (reply
    # "queued"); tenant: "" (16 bytes). Optional: an older daemon answers unknown_op.
    "prefetch": ("ns", "keys", "tenant"),
    # minor 8: the scheduler's shadow measurement of per-chunk window storage (counts since its
    # last call: lookups, lookups that would have matched more, tokens matched, tokens that
    # would have matched, the chunk assumed in tokens, whether the feature is on). Optional.
    # minor 9: keep a conversation's stored blocks warm: pin the blocks among the keys for
    # ttl_s seconds (0 releases) in the tenant's name, optionally also promoting NVMe-only
    # ones into RAM (preload). tenant: "" (16 bytes); preload: false. Optional.
    # With "session" (16 bytes, see scopes.session_tag) and no keys it pins the prefix the
    # connector last noted for that session (``note_session``) instead.
    "pin": ("ns", "keys", "tenant", "ttl_s", "preload", "session"),
    # the connector: where this session's stored prefix ends. tips: hex keys, the deepest last.
    "note_session": ("session", "tenant", "ns", "tips"),
    "record_shadow": (
        "lookups",
        "lookups_missed",
        "matched_tokens",
        "hypothetical_tokens",
        "chunk_tokens",
        "feature_on",
    ),
}

# fields that appear only in replies
REPLY_FIELDS = (
    "counts",
    "tiers",
    "cost",
    "protocol",
    "minor",
    "ram_path",
    "ram_bytes",
    "ns",
    "n",
    "offsets",
    "handle",
    "slots",
    "nvme",
    "hits",
    "stats",
    "released",
    "queued",
    "added",
    "freed",
    "nvme_used",
    "rows",
    "error",
)

ENVELOPE_FIELDS = ("op", "id", "ok")

# error codes
BAD_REQUEST = "bad_request"
UNKNOWN_OP = "unknown_op"
INTERNAL = "internal"


class ProtocolError(Exception):
    """A request the daemon cannot accept; ``code`` goes into the reply."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def encode(msg: dict[str, Any]) -> bytes:
    return json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\n"


def decode(line: bytes) -> dict[str, Any]:
    try:
        msg = json.loads(line)
    except ValueError as exc:
        raise ProtocolError(BAD_REQUEST, f"not JSON: {exc}") from None
    if not isinstance(msg, dict):
        raise ProtocolError(BAD_REQUEST, "a message is a JSON object")
    return msg


# ---- binary frames (minor 5) ----------------------------------------------------


def frame(op: int, rid: int, payload: bytes) -> bytes:
    """One binary request frame."""
    if len(payload) > MAX_LINE:
        raise ValueError("binary frame too long")
    return BIN_HEADER.pack(BIN_MAGIC, op, rid & 0xFFFFFFFF, len(payload)) + payload


def _bad(what: str) -> ProtocolError:
    return ProtocolError(BAD_REQUEST, what)


def pack_lookup_many(queries: Sequence[tuple[bytes, Sequence[bytes]]]) -> bytes:
    """``lookup_many``: ``u16`` query count, then per query the namespace id (32 bytes),
    a ``u32`` key count and the keys (32 bytes each). A query whose key list is the very
    list object of the query before it is sent as ``SAME_KEYS`` with no keys."""
    if len(queries) > BIN_MAX_ITEMS:
        raise ValueError("too many queries")
    parts = [_U16.pack(len(queries))]
    prev: Sequence[bytes] | None = None
    for ns, keys in queries:
        if len(ns) != KEY_LEN:
            raise ValueError("namespace id must be 32 bytes")
        if keys is prev and prev is not None:
            parts += [ns, _U32.pack(SAME_KEYS)]
            continue
        blob = b"".join(keys)
        if len(blob) != KEY_LEN * len(keys):
            raise ValueError("block keys must be 32 bytes")
        parts += [ns, _U32.pack(len(keys)), blob]
        prev = keys
    return b"".join(parts)


def unpack_lookup_many(payload: bytes) -> list[tuple[bytes, list[bytes]]]:
    try:
        (n,) = _U16.unpack_from(payload, 0)
        at = _U16.size
        out: list[tuple[bytes, list[bytes]]] = []
        keys: list[bytes] | None = None
        for _ in range(n):
            ns = payload[at : at + KEY_LEN]
            (count,) = _U32.unpack_from(payload, at + KEY_LEN)
            at += KEY_LEN + _U32.size
            if count == SAME_KEYS:
                if keys is None:
                    raise _bad("lookup_many: the first query has no keys to repeat")
            else:
                end = at + KEY_LEN * count
                if end > len(payload):
                    raise _bad("lookup_many: truncated")
                keys = [payload[i : i + KEY_LEN] for i in range(at, end, KEY_LEN)]
                at = end
            out.append((ns, keys))
    except struct.error:
        raise _bad("lookup_many: truncated") from None
    if at != len(payload):
        raise _bad("lookup_many: trailing bytes")
    return out


def pack_begin_saves(blocks: Sequence[dict[str, Any]]) -> bytes:
    """``begin_saves``: ``u16`` block count, then per block ``ns``, ``key``, ``parent``,
    ``pos`` (32 bytes each), ``tenant``, ``scope_tag`` (16 bytes each), ``depth`` (``i32``,
    -1: none), flags (``u8``: 1 tenant, 2 scope tag, 4 pos given; a field not given is
    zero bytes; 8, minor 12: speculative, ``spec`` true), the scope's length (``u8``) and the scope. Each block is a dict with
    ``begin_save``'s fields as bytes (``depth`` an int or None)."""
    if len(blocks) > BIN_MAX_ITEMS:
        raise ValueError("too many blocks")
    parts = [_U16.pack(len(blocks))]
    for b in blocks:
        tenant, tag, pos = b.get("tenant") or b"", b.get("scope_tag") or b"", b.get("pos") or b""
        scope = b.get("scope") or b""
        depth = b.get("depth")
        flags = (_F_TENANT if tenant else 0) | (_F_SCOPE_TAG if tag else 0) | (_F_POS if pos else 0)
        if b.get("spec"):
            flags |= _F_SPEC
        if (
            len(b["ns"]) != KEY_LEN
            or len(b["key"]) != KEY_LEN
            or len(b["parent"]) != KEY_LEN
            or len(pos) not in (0, KEY_LEN)
            or len(tenant) not in (0, TAG_LEN)
            or len(tag) not in (0, TAG_LEN)
            or len(scope) > 255
            or (depth is not None and not 0 <= depth < 1 << 31)
        ):
            raise ValueError("begin_saves: a field has the wrong length")
        parts.append(
            _SAVE.pack(
                b["ns"],
                b["key"],
                b["parent"],
                pos,
                tenant,
                tag,
                -1 if depth is None else depth,
                flags,
                len(scope),
            )  # fmt: skip
        )
        parts.append(scope)
    return b"".join(parts)


def unpack_begin_saves(payload: bytes) -> list[dict[str, Any]]:
    """The blocks of a ``begin_saves`` frame, each a dict of ``Store.begin_save``'s
    arguments (fields not given are left out; ``depth`` is None when not given)."""
    try:
        (n,) = _U16.unpack_from(payload, 0)
        at = _U16.size
        out: list[dict[str, Any]] = []
        for _ in range(n):
            ns, key, parent, pos, tenant, tag, depth, flags, slen = _SAVE.unpack_from(payload, at)
            at += _SAVE.size
            scope = payload[at : at + slen]
            if len(scope) != slen:
                raise _bad("begin_saves: truncated")
            at += slen
            if depth < -1:
                raise _bad("begin_saves: depth: -1 (none) or an int of 0 or more required")
            b: dict[str, Any] = {
                "ns": ns, "key": key, "parent": parent, "scope": scope,
                "depth": None if depth < 0 else depth,
            }  # fmt: skip
            if flags & _F_TENANT:
                b["tenant"] = tenant
            if flags & _F_SCOPE_TAG:
                b["scope_tag"] = tag
            if flags & _F_POS:
                b["pos"] = pos
            if flags & _F_SPEC:
                b["spec"] = True
            out.append(b)
    except struct.error:
        raise _bad("begin_saves: truncated") from None
    if at != len(payload):
        raise _bad("begin_saves: trailing bytes")
    return out


def pack_pairs(pairs: Sequence[tuple[bytes, bytes]]) -> bytes:
    """``commit_saves`` and ``abort_saves``: ``u16`` count, then (namespace id, key) pairs."""
    if len(pairs) > BIN_MAX_ITEMS:
        raise ValueError("too many blocks")
    blob = b"".join(ns + key for ns, key in pairs)
    if len(blob) != 2 * KEY_LEN * len(pairs):
        raise ValueError("namespace ids and block keys must be 32 bytes")
    return _U16.pack(len(pairs)) + blob


def unpack_pairs(payload: bytes) -> list[tuple[bytes, bytes]]:
    try:
        (n,) = _U16.unpack_from(payload, 0)
    except struct.error:
        raise _bad("truncated") from None
    at = _U16.size
    if len(payload) != at + 2 * KEY_LEN * n:
        raise _bad("wrong length for its block count")
    return [
        (payload[i : i + KEY_LEN], payload[i + KEY_LEN : i + 2 * KEY_LEN])
        for i in range(at, len(payload), 2 * KEY_LEN)
    ]
