"""The header of a block group that the engine compressed before it reached host memory.

A namespace registered with ``payload="slot-frame-v1"`` (``register_ns``, protocol minor 10)
has slots that are ``HEADER_LEN`` bytes larger than the raw group. Every group payload the
engine writes into such a slot starts with this header, followed by ``stored_len`` bytes:

    2s magic "LF" | u8 codec | u8 transform | u32 raw_len | u32 stored_len | u32 aux

(little-endian, 16 bytes). Codec 0 is a raw copy (``stored_len == raw_len``, the bytes are the
group as it is in the GPU cache). Any other codec id names an engine-side codec that only a
process with that codec can read; ``aux`` and ``transform`` are the codec's own. The store
never decodes: it keeps the header and the stored bytes (RAM slot, NVMe record) and trims the
unused tail of the slot when it writes to disk. A block whose header does not parse is kept
whole and the engine treats it as a miss on load.

This module is community code and needs nothing but the standard library: the codecs live
in the paid package and the engine's connector.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

#: The ``register_ns`` ``payload`` value that says "group payloads begin with this header".
PAYLOAD_FORMAT = "slot-frame-v1"
HEADER_LEN = 16
MAGIC = b"LF"
CODEC_RAW = 0
_HDR = struct.Struct("<2sBBIII")
assert _HDR.size == HEADER_LEN


@dataclass(frozen=True)
class SlotFrame:
    codec: int
    transform: int
    raw_len: int
    stored_len: int
    aux: int

    @property
    def total(self) -> int:
        """Header plus stored bytes: what is worth keeping of the slot."""
        return HEADER_LEN + self.stored_len


def pack(codec: int, transform: int, raw_len: int, stored_len: int, aux: int = 0) -> bytes:
    return _HDR.pack(MAGIC, codec, transform, raw_len, stored_len, aux)


#: Why an engine stored a group raw, carried in a raw frame's ``aux`` (which nothing else uses
#: there) so the store's stats can say what kept blocks from being compressed.
REASONS = {
    0: "unspecified",
    1: "not_shrunk",  # the codec ran and the result was not smaller
    2: "step_too_big",  # the step did not fit the device scratch
    3: "no_scratch",  # every scratch buffer was busy
    4: "no_kernel",  # the copy kernel was unavailable
    5: "codec_off",  # compression was switched off after repeated device failures
    6: "ineligible",  # a block too small or odd for the codec
    7: "encode_error",  # the device call failed
    8: "gather_error",  # the gather into the scratch failed
    9: "codec_unavailable",  # this worker could not run the codec at all
    10: "sync_path",  # the synchronous or direct save path took the step
}
REASON_BY_NAME = {v: k for k, v in REASONS.items()}


def raw_header(raw_len: int, reason: int = 0) -> bytes:
    """The header of an uncompressed group of ``raw_len`` bytes (``reason``: see ``REASONS``)."""
    return pack(CODEC_RAW, 0, raw_len, raw_len, reason)


def parse(buf: bytes | bytearray | memoryview, slot_len: int | None = None) -> SlotFrame | None:
    """The header at the start of ``buf``, or None when it is not one.

    With ``slot_len`` (the registered size of the group, header included) the frame must fit
    in it, and a raw frame must be exactly as long as it says."""
    if len(buf) < HEADER_LEN:
        return None
    magic, codec, transform, raw_len, stored_len, aux = _HDR.unpack_from(buf, 0)
    if magic != MAGIC:
        return None
    if slot_len is not None and HEADER_LEN + stored_len > slot_len:
        return None
    if codec == CODEC_RAW and stored_len != raw_len:
        return None
    return SlotFrame(codec, transform, raw_len, stored_len, aux)
