"""The store's hook for block codecs: a plug-in point and the size of a block frame.

This build stores blocks as they are (format version 1). A block codec is an optional
plug-in, found through the ``lmw_kv.block_codecs`` entry point group when the daemon starts
(``load_plugins``) or put in place with ``install``. Without one, nothing is compressed, and
a segment written by a build that had one (format version 2) is read as a miss: the record
is skipped with one log line, never an error (``format.py``).

A plug-in is an object with:

- ``names() -> list[str]`` and ``has(name) -> bool``: the codecs it can run here;
- ``encode(payload, codec, transform) -> bytes``: the framed block to encrypt and store;
- ``decode(frame, out) -> int | None``: decode a frame into the start of ``out``; the raw
  length, or ``None`` for anything wrong with it;
- ``raw_len(frame) -> int``: the raw length a frame announces, bounded (0 if unreadable);
- ``transform_for(kv_dtype) -> str``: the transform it wants for a namespace's dtype.

The frame is ``BLOCK_HEADER_LEN`` bytes of header (codec id, transform id, raw length,
stored length) followed by the stored bytes; the header is inside the encryption envelope,
so compression happens before encryption.
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Protocol

log = logging.getLogger("lmw_kv.codec")

ENTRY_POINT_GROUP = "lmw_kv.block_codecs"
#: Bytes of the frame header of a compressed block (format version 2).
BLOCK_HEADER_LEN = 10


class BlockCodecs(Protocol):
    def names(self) -> list[str]: ...

    def has(self, name: str) -> bool: ...

    def encode(self, payload: bytes, codec: str, transform: str) -> bytes: ...

    def decode(self, frame: bytes | memoryview, out: memoryview) -> int | None: ...

    def raw_len(self, frame: bytes | memoryview) -> int: ...

    def transform_for(self, kv_dtype: str) -> str: ...


_plugin: BlockCodecs | None = None


def install(plugin: BlockCodecs) -> None:
    """Make ``plugin`` the block codec of this process."""
    global _plugin
    _plugin = plugin


def uninstall() -> None:
    global _plugin
    _plugin = None


def plugin() -> BlockCodecs | None:
    return _plugin


def load_plugins() -> BlockCodecs | None:
    """Install the first plug-in the entry point group offers (a failing one is logged and
    skipped); returns the installed plug-in, or None when this build has none."""
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            install(ep.load())
        except Exception as exc:  # noqa: BLE001 -- a plug-in must never stop the daemon
            log.warning("block codec plug-in %s failed to load: %r", ep.name, exc)
            continue
        return _plugin
    return _plugin


def available(name: str) -> bool:
    p = _plugin
    return p is not None and p.has(name)


def available_names() -> list[str]:
    return [] if _plugin is None else _plugin.names()
