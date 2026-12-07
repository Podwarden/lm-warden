"""The engine-side (GPU) block codec hook of the vLLM connector.

A plug-in found through the ``lmw_kv.device_codecs`` entry point group compresses a step's
blocks on the GPU, inside the engine process, before they cross to host memory, and expands
them on the way back. The community build ships none and never looks beyond this module's
``load``; the paid package provides one that uses customer-installed
NVIDIA nvCOMP.

The object the entry point names is a factory ``() -> DeviceCodec``. ``DeviceCodec`` (the
connector calls it from several threads; implementations serialise themselves):

- ``name`` and ``codec_id``: what the slot header records (``slotframe``).
- ``transform_for(kv_dtype) -> int | None``: the transform id for a namespace's dtype, or
  None when this codec does not take it (the connector then keeps raw slots).
- ``probe(device) -> str | None``: None when it can run on that CUDA device, else why not.
  Proves the way of calling the library in child processes (never in the engine).
- ``align``: the byte alignment of every block's offset in the scratch tensors.
- ``batch_bytes``: the most scratch bytes of one call.
- ``encode(scratch, offsets, sizes, after) -> list[tuple[bytes, ...] | None]``: ``scratch`` is
  a device uint8 tensor holding block ``i`` at ``offsets[i]`` (``sizes[i]`` raw bytes), written
  by work on a stream the caller recorded ``after`` on. Returns the stored parts of each block
  in slot order (the header's ``aux`` is the length of the first part), or None for a block
  to keep raw. Blocks until the device work is done. Raises on a device failure.
- ``decode(bodies, auxs, sizes) -> (out, offsets)``: ``bodies`` are host int8 tensors (the
  stored bytes of each block, in the mapped RAM file); returns a device tensor holding block
  ``i``'s raw bytes at ``offsets[i]``, valid until the next ``decode`` call. Blocks until the
  device work is done. Raises on any failure (the load is then a miss).
- ``stats() -> dict``: counters for logs and tests.
"""

from __future__ import annotations

import logging
from importlib.metadata import entry_points
from typing import Any, Protocol

log = logging.getLogger("lmw_kv.devcodec")

ENTRY_POINT_GROUP = "lmw_kv.device_codecs"


class DeviceCodec(Protocol):
    name: str
    codec_id: int
    align: int
    batch_bytes: int

    def transform_for(self, kv_dtype: str) -> int | None: ...

    def probe(self, device: int) -> str | None: ...

    def encode(
        self, scratch: Any, offsets: list[int], sizes: list[int], after: Any
    ) -> list[tuple[bytes, ...] | None]: ...

    def decode(
        self, bodies: list[Any], auxs: list[int], sizes: list[int]
    ) -> tuple[Any, list[int]]: ...

    def stats(self) -> dict[str, Any]: ...


def load(want: str) -> tuple[DeviceCodec | None, str]:
    """The device codec called ``want`` (the daemon's compression setting, e.g. ``nvcomp``),
    or ``(None, why)``. Never raises."""
    try:
        eps = list(entry_points(group=ENTRY_POINT_GROUP))
    except Exception as exc:  # noqa: BLE001
        return None, f"cannot list device codec plug-ins ({exc!r})"
    if not eps:
        return (
            None,
            "no GPU block codec is installed in this Python environment (an engine runs from its own)",
        )
    for ep in eps:
        try:
            codec = ep.load()()
        except Exception as exc:  # noqa: BLE001 -- a plug-in must never stop the engine
            log.warning("device codec plug-in %s failed to load: %r", ep.name, exc)
            continue
        if want in (codec.name, getattr(codec, "setting", codec.name)):
            return codec, ""
    return None, f"no device codec plug-in answers to {want!r}"


#: The daemon compression settings that are not engine-side codecs.
NOT_DEVICE = ("", "off", "zstd")
#: The daemon protocol minor that knows slot-frame namespaces.
SLOT_FRAME_MINOR = 10
#: Appended to a namespace's ``attention_layout``: slot-frame blocks never mix with plain ones.
LAYOUT_TAG = "slotframe1"


def parse_pack(raw: str) -> tuple[float, str]:
    """``LMW_KV_RAM_PACK``: ``(ratio, "")`` for 0.5 to 0.99, ``(0.0, "")`` when off (empty, 0, 1,
    off), ``(0.0, why)`` for anything else (never read as off silently)."""
    raw = raw.strip()
    if raw in ("", "0", "1", "off"):
        return 0.0, ""
    try:
        r = float(raw)
    except ValueError:
        r = 0.0
    if not 0.5 <= r < 1.0:
        return 0.0, f"LMW_KV_RAM_PACK={raw!r} is not a ratio from 0.5 to 0.99"
    return r, ""


def decide(hello: dict[str, Any], kv_dtype: str) -> tuple[DeviceCodec | None, int | None, str]:
    """Does this engine use slot-frame namespaces, and with which codec?

    The answer depends only on what the daemon says and on which plug-ins are installed, never
    on the GPU, so the scheduler and every worker of one engine reach the same one (the
    namespace id depends on it). ``(codec, transform, "")`` when yes; ``(None, None, why)``
    when no, where ``why`` is empty when nothing was asked for."""
    want = hello.get("compress", "off")
    if not isinstance(want, str) or want in NOT_DEVICE:
        return None, None, ""
    minor = hello.get("minor", 0)
    if not isinstance(minor, int) or isinstance(minor, bool) or minor < SLOT_FRAME_MINOR:
        return None, None, f"the daemon (minor {minor}) is too old to keep compressed slots"
    codec, why = load(want)
    if codec is None:
        return None, None, why
    transform = codec.transform_for(kv_dtype)
    if transform is None:
        return None, None, f"the {codec.name} codec does not take KV dtype {kv_dtype!r}"
    return codec, transform, ""
