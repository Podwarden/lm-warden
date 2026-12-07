"""The open-source build has no block codec: it writes and reads version 1, and treats a
compressed (version 2) record as a clean miss. A stand-in plug-in checks the hook itself."""

from __future__ import annotations

import logging
import secrets
import struct
import zlib
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from lmw_kv import codec
from lmw_kv import format as fmt
from lmw_kv.format import Location, ReadBuffer, SegmentWriter, read_record, read_record_into
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import _cfg

NS = b"N" * 32
KEY = b"\x05" * 32


def _k(i: int) -> bytes:
    return bytes([i]) * 32


class _Reverse:
    """A stand-in codec plug-in: the frame header, then the bytes reversed."""

    def names(self) -> list[str]:
        return ["rev"]

    def has(self, name: str) -> bool:
        return name == "rev"

    def encode(self, payload: bytes, codec_name: str, transform: str) -> bytes:
        n = len(payload)
        return struct.pack("<BBII", 9, 0, n, n) + bytes(payload)[::-1]

    def decode(self, frame: bytes | memoryview, out: memoryview) -> int | None:
        if len(frame) < codec.BLOCK_HEADER_LEN:
            return None
        n = len(frame) - codec.BLOCK_HEADER_LEN
        out[:n] = bytes(frame[codec.BLOCK_HEADER_LEN :])[::-1]
        return n

    def raw_len(self, frame: bytes | memoryview) -> int:
        return max(0, len(frame) - codec.BLOCK_HEADER_LEN)

    def transform_for(self, kv_dtype: str) -> str:
        return "none"


@pytest.fixture(autouse=True)
def _clean_hook():
    codec.uninstall()
    fmt._no_codec_logged = False
    yield
    codec.uninstall()


def _version(path: Path) -> int:
    return struct.unpack("<H", path.read_bytes()[8:10])[0]


def _v1_segment_from_the_documented_layout(path: Path, items: list) -> list[Location]:
    aead = AESGCM(KEY)
    out = bytearray(b"LMWKVSEG" + struct.pack("<H", 1) + NS + secrets.token_bytes(12))
    locs = []
    for key, group, payload in items:
        g = group.encode()
        nonce = secrets.token_bytes(12)
        body = key + bytes([len(g)]) + g + nonce + aead.encrypt(nonce, payload, NS + key + g)
        head = struct.pack("<I", 8 + len(body)) + body
        rec = head + struct.pack("<I", zlib.crc32(head))
        locs.append(Location(1, len(out), len(rec)))
        out += rec
    path.write_bytes(bytes(out))
    return locs


def test_this_build_has_no_codec_and_a_writer_asked_for_one_writes_version_1(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert codec.plugin() is None and codec.available_names() == []
    with caplog.at_level(logging.WARNING):
        w = SegmentWriter(tmp_path, NS, KEY, codec="zstd", transform="anything")
    loc = w.append(_k(1), "full", b"payload")
    w.close()
    assert _version(tmp_path / "000001.seg") == 1
    assert read_record(tmp_path, loc, KEY, _k(1), "full") == b"payload"
    assert any("not available" in r.getMessage() for r in caplog.records)


def test_version_1_segments_from_any_earlier_build_are_read(tmp_path: Path) -> None:
    items = [(_k(1), "full", b"abc" * 100), (_k(2), "swa", b""), (_k(3), "g", b"x")]
    locs = _v1_segment_from_the_documented_layout(tmp_path / "000001.seg", items)
    for (k, g, p), loc in zip(items, locs, strict=True):
        assert read_record(tmp_path, loc, KEY, k, g) == p
        out = memoryview(bytearray(len(p) + 4))
        assert read_record_into(tmp_path, loc, KEY, k, g, out, ReadBuffer()) == len(p)


def _compressed_segment(path: Path) -> list[Location]:
    codec.install(_Reverse())
    w = SegmentWriter(path, NS, KEY, codec="rev")
    locs = [w.append(_k(i), "full", bytes([i]) * 50) for i in (1, 2, 3)]
    w.close()
    codec.uninstall()
    return locs


def test_a_compressed_record_is_a_miss_with_one_log_line_never_a_crash(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    locs = _compressed_segment(tmp_path)
    assert _version(tmp_path / "000001.seg") == 2
    with caplog.at_level(logging.WARNING, logger="lmw_kv.format"):
        for i, loc in enumerate(locs, start=1):
            assert read_record(tmp_path, loc, KEY, _k(i), "full") is None
            out = memoryview(bytearray(64))
            assert read_record_into(tmp_path, loc, KEY, _k(i), "full", out, ReadBuffer()) is None
    lines = [r for r in caplog.records if "no block codec" in r.getMessage()]
    assert len(lines) == 1  # once per process, not once per block


def test_the_hook_round_trips_with_a_plugin_and_forgets_it_cleanly(tmp_path: Path) -> None:
    locs = _compressed_segment(tmp_path)
    codec.install(_Reverse())
    for i, loc in enumerate(locs, start=1):
        assert read_record(tmp_path, loc, KEY, _k(i), "full") == bytes([i]) * 50
        out = memoryview(bytearray(64))
        assert read_record_into(tmp_path, loc, KEY, _k(i), "full", out, ReadBuffer()) == 50
        assert bytes(out[:50]) == bytes([i]) * 50
    codec.uninstall()
    assert read_record(tmp_path, locs[0], KEY, _k(1), "full") is None


def test_the_store_without_a_codec_is_off_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _cfg(tmp_path)
    cfg.compress = "zstd"
    with caplog.at_level(logging.WARNING):
        s = Store(cfg)
    try:
        assert s.stats()["compress"]["codec"] == "none"
        assert any("not available in this build" in r.getMessage() for r in caplog.records)
    finally:
        s.close()


def test_loading_plugins_with_none_installed_or_a_broken_one_never_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(codec, "entry_points", lambda group: [])
    assert codec.load_plugins() is None

    class Broken:
        name = "broken"

        def load(self):
            raise ImportError("no such module")

    class Good:
        name = "good"

        def load(self):
            return _Reverse()

    monkeypatch.setattr(codec, "entry_points", lambda group: [Broken(), Good()])
    with caplog.at_level(logging.WARNING):
        assert isinstance(codec.load_plugins(), _Reverse)
    assert any("failed to load" in r.getMessage() for r in caplog.records)
