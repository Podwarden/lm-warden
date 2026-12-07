"""LM Warden's thin layer over kvsig's canonical form.

The canonical form itself (CBOR bytes, the dialect rules, the loose profile)
is the ``kvsig`` package's: this module only adapts it to what the proxy needs
and holds the few helpers LM Warden keeps for itself (display metrics that are
not identity). It uses kvsig's public API only (``kvsig.__all__``).

Every API shape the proxy accepts reaches ``_forward`` as an OpenAI chat body
(``/v1/messages`` and ``/v1/responses`` are translated first), so the body is
canonicalised as ``openai.chat``: what is hashed is what is forwarded.
"""

from __future__ import annotations

import json
import re
from typing import Any

import kvsig
from kvsig import Canon, Message

from app.cache_obs import canonical as _chain_caps

__all__ = [
    "HEAD_ROLES",
    "Canon",
    "boilerplate_chars",
    "canon_json",
    "canon_message",
    "canonicalize",
    "loose_message",
    "loose_text",
    "tool_chars",
]

#: A leading run of these roles is the head (kvsig's rule); one after the first
#: body message is a body message.
HEAD_ROLES = ("system", "developer")


def canonicalize(body: Any) -> Canon | None:
    """The canonical form of an OpenAI chat body, or None when it has no
    ``messages`` list, is over ``MAX_CHAIN_BYTES`` of canonical CBOR, or cannot
    be read. Never raises."""
    return kvsig.canonicalize(body, "openai.chat", max_bytes=_chain_caps.MAX_CHAIN_BYTES)


def canon_json(obj: Any) -> bytes:
    """Compact sorted JSON bytes. For LM Warden's own display values (the shape
    column, toolset digests); never an identity input (those are kvsig's CBOR)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8", "surrogatepass"
    )


def canon_message(msg: Any) -> Message | None:
    """One chat message in canonical form, canonicalised alone (a tool result
    then has no call to refer to: ``ref`` -1, as in a lone reply). None when it
    cannot be read."""
    c = canonicalize({"messages": [msg]})
    if c is None:
        return None
    if c.head:
        return c.head[0]
    return c.messages[0] if c.messages else None


def loose_message(m: Message) -> Message:
    """One canonical message in kvsig's loose form (``loose/1``)."""
    return kvsig.loose(Canon(head=[], tools=[], messages=[m])).messages[0]


def loose_text(v: str) -> str:
    """One text in its loose form: "" when the loose profile drops it."""
    parts = loose_message({"role": "user", "parts": [{"t": "text", "v": v}]})["parts"]
    return parts[0]["v"] if parts else ""


def tool_chars(t: Any) -> int:
    """Characters in one canonical tool definition (name, description and
    schema, or the opaque definition)."""
    if not isinstance(t, dict):
        return 0
    n = 0
    for k in ("name", "desc", "schema", "def"):
        v = t.get(k)
        if isinstance(v, str):
            n += len(v)
    return n


# ---- display metric: harness boilerplate in a text ------------------------
#
# "Dead weight" (sessions pages) counts the characters of harness boilerplate
# in a text: the blocks and date-only lines kvsig's loose profile drops. The
# block tags are the profile's own (public ``LOOSE_V1.block_tags``); kvsig has
# no public "how much did loose remove" primitive, so the scan is kept here.
# It is a display figure, never an identity input.

_DATE_LINE_RE = re.compile(
    r"^[ \t]*\d{4}-\d{2}-\d{2}"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?[ \t]*$",
    re.MULTILINE | re.ASCII,
)
_DATE_AT_START_RE = re.compile(r"[ \t]*\d{4}-\d{2}-\d{2}", re.ASCII)
_DATE_AFTER_NL_RE = re.compile(r"\n[ \t]*\d{4}-\d{2}-\d{2}", re.ASCII)


def _strip_blocks(v: str, open_tag: str, close_tag: str) -> str:
    low = v.lower()
    if len(low) != len(v):  # case folding changed the length: no safe offsets
        low = v
    out: list[str] = []
    pos = 0
    while True:
        i = low.find(open_tag, pos)
        if i < 0:
            break
        j = low.find(close_tag, i + len(open_tag))
        if j < 0:
            break
        out.append(v[pos:i])
        pos = j + len(close_tag)
    out.append(v[pos:])
    return "".join(out)


def boilerplate_chars(v: str) -> int:
    """Chars of harness boilerplate in ``v``: the loose profile's tagged blocks
    and date-only lines. Linear time, gated like the loose transform."""
    n = 0
    if "<" in v:
        for open_tag, close_tag in kvsig.LOOSE_V1.block_tags:
            stripped = _strip_blocks(v, open_tag.lower(), close_tag.lower())
            n += len(v) - len(stripped)
            v = stripped
    if _DATE_AT_START_RE.match(v) or _DATE_AFTER_NL_RE.search(v):
        n += sum(len(m.group(0).strip()) for m in _DATE_LINE_RE.finditer(v))
    return n
