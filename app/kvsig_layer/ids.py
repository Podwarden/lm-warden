"""Content ids: LM Warden's calls into kvsig.

``kvsig.ids`` derives every id (``H(key, label, scope, payload)``, epoch byte
first, 34 hex chars) and the conversation id; this module owns what LM Warden
adds around it: the process-wide id cache, the scope from a request's
``cache_salt``, and the reply's ids. Public kvsig API only.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Any

import kvsig
from kvsig import Canon, IdCache, Ids, Key, Message

__all__ = [
    "ID_CACHE",
    "ID_CACHE_MAX",
    "HeadPartIds",
    "Ids",
    "ReplyIds",
    "head_part_ids",
    "ids_for",
    "keyed_digest",
    "reply_ids",
    "scope_salt",
]

#: Exact id -> loose id, so the loose transform only runs for what this process
#: has not hashed yet (in a conversation: the new tail). Ids only, never text.
#: About 200 bytes an entry; thread-safe (the hash runs on the loop and, for a
#: big body, in a worker thread).
ID_CACHE_MAX = 65_536
ID_CACHE = IdCache(ID_CACHE_MAX)


@dataclass(frozen=True)
class HeadPartIds:
    """The two halves of the head, separately: the system/developer messages
    and the tool list, exact and loose (kvsig's ``Ids.sys`` and friends).
    Display only: never stored, never used by lineage or routing."""

    sys: str
    tools: str
    loose_sys: str
    loose_tools: str


def head_part_ids(ids: Ids) -> HeadPartIds:
    return HeadPartIds(ids.sys, ids.tools, ids.loose_sys, ids.loose_tools)


def scope_salt(body: dict[str, Any]) -> bytes:
    """kvsig's scope for a request: its ``cache_salt`` (empty without one)."""
    s = body.get("cache_salt")
    return kvsig.scope_from(cache_salt=s if isinstance(s, str) else None)


def ids_for(canon: Canon, key: Key, scope: bytes) -> Ids:
    return kvsig.ids(canon, key, scope, cache=ID_CACHE)


@dataclass(frozen=True)
class ReplyIds:
    msg: str
    loose_msg: str
    #: the reply as a canonical message (for its loose text)
    canon: Message


def reply_ids(message: dict[str, Any], key: Key, scope: bytes) -> ReplyIds | None:
    """The ids of a generated assistant message, exactly as the NEXT request
    will carry it (kvsig: a reply hashed alone equals the same message inside
    the request that sends it back). None when it cannot be canonicalised."""
    m = kvsig.canonicalize_reply(message, "openai.chat", max_bytes=2 << 20)
    if m is None:
        return None
    return ReplyIds(
        kvsig.message_id(m, key, scope),
        kvsig.message_id(m, key, scope, profile=kvsig.LOOSE_V1),
        m,
    )


def keyed_digest(key: Key, label: bytes, scope: bytes, payload: bytes) -> bytes:
    """LM Warden's own 16-byte keyed digest (Prompt Lens probes and versions):
    ``HMAC-SHA-256(secret, "lmw/1" 0 label 0 len(scope) scope payload)[:16]``.
    Not a kvsig id, and independent of its epoch byte and its spec label."""
    pre = b"lmw/1\x00" + label + b"\x00" + bytes([len(scope) & 0xFF]) + scope
    return hmac.digest(key.secret, pre + payload, "sha256")[:16]
