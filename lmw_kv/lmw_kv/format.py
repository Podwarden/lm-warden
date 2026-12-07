"""Encrypted append-only segment files for the NVMe tier.

Segment file ``NNNNNN.seg`` (a plain counter, never a hash)::

    header: magic "LMWKVSEG" | u16 version | 32B ns id | 12B header nonce
    record: u32 total_len | 32B block key | u8 len(group) + group | 12B nonce
            | AES-256-GCM(payload, AAD = ns id + block key + group) | u32 crc32

``total_len`` counts the whole record including itself and the CRC; the CRC
covers everything before it. Any mismatch on read is a miss, never an error.

Format versions. Version 1 (the only one before compression existed): the plaintext
is the payload. Version 2: the plaintext is a framed block (a 10 byte header naming the
codec, the transform, the raw and the stored length, then the bytes) made by a block codec
plug-in (``codec.py``), compressed before it is encrypted. A segment's version is in its header
and every record in it is of that version. A writer made without a codec writes version 1
(a build from before still reads those segments, so turning compression off, or going
back to an older build, loses nothing); a writer with a codec writes version 2. This
build reads version 1 always, and version 2 only with a plug-in; without one a version 2
record is a miss (one log line per process), as it is for a build from before them.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import secrets
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from lmw_kv import codec as codecs

log = logging.getLogger("lmw_kv.format")

MAGIC = b"LMWKVSEG"
FORMAT_VERSION = 1  # plain payloads; what a writer without a codec writes
FORMAT_VERSION_FRAMED = 2  # codec-framed payloads (``codec.py``)
READ_VERSIONS = (FORMAT_VERSION, FORMAT_VERSION_FRAMED)
HEADER_LEN = len(MAGIC) + 2 + 32 + 12
KEY_FILENAME = "data.key"
_NONCE_LEN = 12
_TAG_LEN = 16
_MIN_RECORD = 4 + 32 + 1 + _NONCE_LEN + _TAG_LEN + 4
_LINK_UNSUPPORTED = {
    errno.EPERM,
    errno.EACCES,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.ENOSYS,
    errno.EMLINK,
    errno.EXDEV,
}


# sync_file_range flags: WAIT_BEFORE | WRITE | WAIT_AFTER
_SYNC_FILE_RANGE_FLAGS = 1 | 2 | 4


def _load_sync_file_range() -> ctypes._NamedFuncPointer | None:
    try:
        fn = ctypes.CDLL(None, use_errno=True).sync_file_range
        fn.argtypes = [ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_uint]
        fn.restype = ctypes.c_int
        return fn
    except (OSError, AttributeError):
        return None


_LIBC_SYNC_FILE_RANGE = _load_sync_file_range()
_drop_error_logged = False


def _sync_range(fd: int, offset: int, length: int) -> None:
    """Wait for writeback of one byte range, without a device cache flush when libc allows."""
    fn = _LIBC_SYNC_FILE_RANGE
    if fn is None:
        os.fdatasync(fd)
        return
    if fn(fd, offset, length, _SYNC_FILE_RANGE_FLAGS) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def drop_range(fd: int, offset: int, length: int, *, written: bool) -> None:
    """Drop a byte range from the page cache. Never raises.

    ``written``: the range was just written, so wait for its writeback first
    (DONTNEED leaves dirty pages cached). A no-op where ``posix_fadvise`` is missing.
    """
    global _drop_error_logged
    advise = getattr(os, "posix_fadvise", None)
    if advise is None:
        return
    try:
        if written:
            _sync_range(fd, offset, length)
        advise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except OSError as e:
        if not _drop_error_logged:
            _drop_error_logged = True
            log.debug("page cache drop failed: %s", e)


@dataclass(frozen=True)
class Location:
    segment: int
    offset: int
    length: int


def record_size(group: str, payload_len: int, *, framed: bool = False) -> int:
    """Bytes one record takes in a segment file (see the layout above). ``framed``: the most
    a version 2 record can take (a payload that does not compress is stored whole, plus the
    block header). Compressed records are smaller; their real size is their ``Location``."""
    extra = codecs.BLOCK_HEADER_LEN if framed else 0
    return 4 + 32 + 1 + len(group.encode("utf-8")) + _NONCE_LEN + payload_len + extra + _TAG_LEN + 4


def _seg_path(directory: Path, segment: int) -> Path:
    return directory / f"{segment:06d}.seg"


def _existing_segments(directory: Path) -> list[int]:
    return sorted(int(p.name[:6]) for p in directory.glob("??????.seg") if p.name[:6].isdigit())


class SegmentWriter:
    """Appends records to counter-named segments, rolling at ``segment_bytes``."""

    def __init__(
        self,
        dir: Path,
        ns_id: bytes,
        data_key: bytes,
        segment_bytes: int = 64 << 20,
        *,
        first_segment: int = 1,
        codec: str = "none",
        transform: str = "none",
    ) -> None:
        """``first_segment``: the lowest number a new segment may take, so a caller that
        deleted the newest files never sees their numbers again.

        ``codec`` and ``transform`` (``codec.py``): with the defaults the writer writes
        version 1 segments, exactly as before compression existed. With a codec (or a
        transform) it writes version 2 segments, compressing each payload before it is
        encrypted. A codec that is not available here is the same as none."""
        if codec != "none" and not codecs.available(codec):
            log.warning("codec %r is not available here; writing uncompressed blocks", codec)
            codec = "none"
        #: (codec id, transform id) of the last frame ``append`` wrote; None before one
        self.last_frame: tuple[int, int] | None = None
        self._framed = codec != "none"
        self._codec, self._transform = codec, transform if self._framed else "none"
        if len(ns_id) != 32 or len(data_key) != 32:
            raise ValueError("ns_id and data_key must be 32 bytes")
        self._dir = dir
        self._ns_id = ns_id
        self._aead = AESGCM(data_key)
        self._segment_bytes = segment_bytes
        self._f: BinaryIO | None = None
        self._segment = 0
        self._size = 0
        existing = _existing_segments(dir)
        self._next = max((existing[-1] + 1) if existing else 1, first_segment)

    def _roll(self) -> None:
        # No fsync of the segment left behind: each record's writeback was waited for
        # when it was appended, and a flush of the device here stalled every other write
        # to the disk (and the filesystem journal) once per segment. As before, records
        # are written back, not flushed: a power loss can cost the newest ones (a miss).
        if self._f is not None:
            self._f.close()
            self._f = None
        self._segment = self._next
        self._next += 1
        # "xb": never reuse or overwrite a segment file
        f = open(_seg_path(self._dir, self._segment), "xb")  # noqa: SIM115
        version = FORMAT_VERSION_FRAMED if self._framed else FORMAT_VERSION
        header = MAGIC + struct.pack("<H", version) + self._ns_id + secrets.token_bytes(12)
        f.write(header)
        f.flush()
        drop_range(f.fileno(), 0, len(header), written=True)
        self._f = f
        self._size = len(header)

    def pre_encode(self, payloads: dict[str, bytes]) -> dict[str, bytes]:
        """Frames for several groups of one block made in one batch, when the codec plug-in
        can (``encode_many``: a GPU codec); ``{}`` otherwise. Pass each result to ``append``
        as ``encoded``. Never raises: an empty answer means ``append`` encodes as before."""
        plug = codecs.plugin()
        many = getattr(plug, "encode_many", None)
        if not self._framed or len(payloads) < 2 or not callable(many):
            return {}
        try:
            names = list(payloads)
            frames = many([payloads[g] for g in names], self._codec, self._transform)
            if len(frames) != len(names):
                return {}
            return dict(zip(names, frames, strict=True))
        except Exception as exc:  # noqa: BLE001 -- fall back to one by one
            log.warning("batch encode failed (%r); encoding block by block", exc)
            return {}

    def encode_frames(self, payloads: list[bytes]) -> list[bytes] | None:
        """Frames for ``payloads`` (any blocks of this writer's namespace) in one batch, or
        ``None`` when this writer has no codec or the plug-in cannot batch or failed."""
        plug = codecs.plugin()
        many = getattr(plug, "encode_many", None)
        if not self._framed or not callable(many):
            return None
        try:
            frames = many(payloads, self._codec, self._transform)
            return list(frames) if len(frames) == len(payloads) else None
        except Exception as exc:  # noqa: BLE001
            log.warning("batch encode failed (%r); encoding block by block", exc)
            return None

    def append(
        self, block_key: bytes, group: str, payload: bytes, *, encoded: bytes | None = None
    ) -> Location:
        g = group.encode("utf-8")
        if len(block_key) != 32 or len(g) > 255:
            raise ValueError("block key must be 32 bytes and group at most 255 bytes")
        nonce = secrets.token_bytes(_NONCE_LEN)
        if self._framed:  # compress, then encrypt: the frame is inside the envelope
            plug = codecs.plugin()
            assert plug is not None  # ``_framed`` means the codec was available
            payload = (
                encoded
                if encoded is not None
                else plug.encode(payload, self._codec, self._transform)
            )
            self.last_frame = (payload[0], payload[1])  # codec id and transform id declared
        ct = self._aead.encrypt(nonce, payload, self._ns_id + block_key + g)
        body = block_key + bytes([len(g)]) + g + nonce + ct
        total = 4 + len(body) + 4
        if self._f is None or (
            self._size > HEADER_LEN and self._size + total > self._segment_bytes
        ):
            self._roll()
        assert self._f is not None
        head = struct.pack("<I", total) + body
        record = head + struct.pack("<I", zlib.crc32(head))
        offset = self._size
        self._f.write(record)
        self._f.flush()
        drop_range(self._f.fileno(), offset, total, written=True)
        self._size += total
        return Location(self._segment, offset, total)

    def close(self) -> None:
        if self._f is not None:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()
            self._f = None


class ReadBuffer:
    """A reusable buffer for raw records, so a reading thread allocates (and page-faults)
    once instead of per record. One per thread: it is not locked."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._frame = bytearray()

    def view(self, n: int) -> memoryview:
        if len(self._buf) < n:
            self._buf = bytearray(n)
        return memoryview(self._buf)[:n]

    def frame(self, n: int) -> memoryview:
        """A second buffer, for the decrypted frame of a version 2 record."""
        if len(self._frame) < n:
            self._frame = bytearray(n)
        return memoryview(self._frame)[:n]


def _read_raw(dir: Path, loc: Location, rec: memoryview) -> bytes | None:
    """The segment header, with the record read into ``rec``; ``None`` on any I/O error.

    The segment is opened with ``POSIX_FADV_RANDOM`` (no readahead past the record) and
    both ranges are dropped from the page cache after the read (spec 4.5).
    """
    try:
        fd = os.open(_seg_path(dir, loc.segment), os.O_RDONLY)
    except OSError:
        return None
    try:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass
        header = os.pread(fd, HEADER_LEN, 0)
        if hasattr(os, "preadv"):
            got = os.preadv(fd, [rec], loc.offset)
        else:  # pragma: no cover - platforms without preadv
            data = os.pread(fd, loc.length, loc.offset)
            got = len(data)
            rec[:got] = data
        drop_range(fd, 0, HEADER_LEN, written=False)
        drop_range(fd, loc.offset, loc.length, written=False)
    except OSError:
        return None
    finally:
        os.close(fd)
    return header if got == loc.length else None


def _checked(
    header: bytes, rec: memoryview, loc: Location, expect_key: bytes, expect_group: str
) -> tuple[bytes, memoryview, bytes, int] | None:
    """(nonce, ciphertext with tag, AAD, segment version) of a record whose frame, CRC, key
    and group check out; ``None`` otherwise. Views into ``rec``, never copies."""
    if len(header) != HEADER_LEN:
        return None
    if header[:8] != MAGIC:
        return None
    (version,) = struct.unpack("<H", header[8:10])
    if version not in READ_VERSIONS:
        return None
    (total,) = struct.unpack("<I", rec[:4])
    if total != loc.length:
        return None
    (crc,) = struct.unpack("<I", rec[-4:])
    if zlib.crc32(rec[:-4]) != crc:
        return None
    key = bytes(rec[4:36])
    glen = rec[36]
    group = bytes(rec[37 : 37 + glen])
    nonce_at = 37 + glen
    nonce = bytes(rec[nonce_at : nonce_at + _NONCE_LEN])
    ct = rec[nonce_at + _NONCE_LEN : -4]
    if key != expect_key or group != expect_group.encode("utf-8") or len(ct) < _TAG_LEN:
        return None
    return nonce, ct, header[10:42] + key + group, version


def read_record(
    dir: Path, loc: Location, data_key: bytes, expect_key: bytes, expect_group: str
) -> bytes | None:
    """Decrypt one record; ``None`` on any mismatch or damage."""
    if loc.length < _MIN_RECORD:
        return None
    rec = memoryview(bytearray(loc.length))
    header = _read_raw(dir, loc, rec)
    got = None if header is None else _checked(header, rec, loc, expect_key, expect_group)
    if got is None:
        return None
    nonce, ct, aad, version = got
    try:
        plain = AESGCM(data_key).decrypt(nonce, ct, aad)
    except InvalidTag:
        return None
    if version == FORMAT_VERSION:
        return plain
    plug = _framed_reader()
    if plug is None:
        return None
    out = bytearray(plug.raw_len(plain))
    n = plug.decode(plain, memoryview(out))
    return None if n is None else bytes(out[:n])


_no_codec_logged = False


def _framed_reader() -> codecs.BlockCodecs | None:
    """The plug-in that reads version 2 records, or None (a miss, with one log line)."""
    global _no_codec_logged
    plug = codecs.plugin()
    if plug is None and not _no_codec_logged:
        _no_codec_logged = True
        log.warning(
            "a KV segment holds compressed blocks and this build has no block codec; "
            "those blocks are skipped (cache misses)"
        )
    return plug


def read_record_into(
    dir: Path,
    loc: Location,
    data_key: bytes,
    expect_key: bytes,
    expect_group: str,
    out: memoryview,
    buf: ReadBuffer,
) -> int | None:
    """``read_record`` decrypting into ``out`` (the payload's first bytes): the payload
    length, or ``None`` on any mismatch or damage, or when ``out`` is too small.

    The same checks in the same order (frame, CRC, key, group, then the GCM tag), with
    the raw record read into ``buf`` and no other copy. Large reads, the CRC and the
    decrypt release the GIL, so several threads can run this at once. On a
    ``None`` the bytes left in ``out`` are undefined.
    """
    if loc.length < _MIN_RECORD:
        return None
    rec = buf.view(loc.length)
    header = _read_raw(dir, loc, rec)
    if header is None:
        return None
    return _open_into(header, rec, loc, AESGCM(data_key), expect_key, expect_group, out, buf)


def read_records_into(
    dir: Path,
    items: list[tuple[Location, bytes, str, memoryview]],
    data_key: bytes,
    buf: ReadBuffer,
) -> list[int | None]:
    """``read_record_into`` for several records at once (``(loc, key, group, out)`` each):
    one result per item, in order, each as ``read_record_into`` would return it.

    A block's records are appended back to back, so they are read as few times as the
    file allows: each segment is opened once, its header read once, and every run of
    adjacent records is one read (measured on the production disk: about 4x the
    throughput of a read per record). Both ranges leave the page cache after the read.
    """
    out: list[int | None] = [None] * len(items)
    by_seg: dict[int, list[int]] = {}
    for i, (loc, _k, _g, _o) in enumerate(items):
        if loc.length >= _MIN_RECORD:
            by_seg.setdefault(loc.segment, []).append(i)
    aead = AESGCM(data_key)
    for segment, idx in by_seg.items():
        idx.sort(key=lambda i: items[i][0].offset)
        runs: list[list[int]] = []
        for i in idx:
            loc = items[i][0]
            if runs:
                last = items[runs[-1][-1]][0]
                if last.offset + last.length == loc.offset:
                    runs[-1].append(i)
                    continue
            runs.append([i])
        try:
            fd = os.open(_seg_path(dir, segment), os.O_RDONLY)
        except OSError:
            continue
        try:
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                except OSError:
                    pass
            header = os.pread(fd, HEADER_LEN, 0)
            drop_range(fd, 0, HEADER_LEN, written=False)
            for run in runs:
                start = items[run[0]][0].offset
                total = sum(items[i][0].length for i in run)
                raw = buf.view(total)
                got = (
                    os.preadv(fd, [raw], start)
                    if hasattr(os, "preadv")
                    else _pread_into(fd, raw, start)
                )
                drop_range(fd, start, total, written=False)
                if got != total:
                    continue
                at = 0
                for i in run:
                    loc, key, group, dst = items[i]
                    rec = raw[at : at + loc.length]
                    at += loc.length
                    out[i] = _open_into(header, rec, loc, aead, key, group, dst, buf)
        except OSError:
            pass
        finally:
            os.close(fd)
    return out


def _pread_into(fd: int, view: memoryview, offset: int) -> int:  # pragma: no cover
    data = os.pread(fd, len(view), offset)
    view[: len(data)] = data
    return len(data)


def _open_into(
    header: bytes,
    rec: memoryview,
    loc: Location,
    aead: AESGCM,
    expect_key: bytes,
    expect_group: str,
    out: memoryview,
    buf: ReadBuffer,
) -> int | None:
    """Check one raw record (frame, CRC, key, group) and decrypt it into ``out``: the
    payload length, or ``None`` on any mismatch, damage or a too small ``out``."""
    got = _checked(header, rec, loc, expect_key, expect_group)
    if got is None:
        return None
    nonce, ct, aad, version = got
    n = len(ct) - _TAG_LEN
    if version == FORMAT_VERSION_FRAMED:
        # version 2: the plaintext is a frame; decrypt it aside, then decode into ``out``
        plug = _framed_reader()
        if plug is None:
            return None
        frame = buf.frame(n)
        try:
            if hasattr(aead, "decrypt_into"):
                aead.decrypt_into(nonce, ct, aad, frame)
            else:  # pragma: no cover - cryptography older than 45
                frame[:] = aead.decrypt(nonce, ct, aad)
        except InvalidTag:
            return None
        return plug.decode(frame, out)
    if len(out) < n:
        return None
    try:
        if hasattr(aead, "decrypt_into"):
            aead.decrypt_into(nonce, ct, aad, out[:n])
        else:  # pragma: no cover - cryptography older than 45
            out[:n] = aead.decrypt(nonce, ct, aad)
    except InvalidTag:
        return None
    return n


def _parse_key(path: Path) -> bytes:
    try:
        key = path.read_bytes()
    except OSError:
        key = b""
    if len(key) != 32:
        raise RuntimeError(f"KV data key {path} is empty or corrupt; restore it from backup")
    return key


def load_or_create_data_key(nvme_dir: Path) -> bytes:
    """32 random bytes in ``<nvme_dir>/data.key`` (0600), created race-safely."""
    path = nvme_dir / KEY_FILENAME
    if path.exists():
        return _parse_key(path)
    key = secrets.token_bytes(32)
    fd, tmp_name = tempfile.mkstemp(dir=nvme_dir, prefix=f".{KEY_FILENAME}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(key)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return _parse_key(path)  # another starter won the race: use its key
        except OSError as e:
            if e.errno not in _LINK_UNSUPPORTED:
                raise
            try:
                efd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return _parse_key(path)
            try:
                with os.fdopen(efd, "wb") as f:
                    f.write(key)
                    f.flush()
                    os.fsync(f.fileno())
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)
    return key
