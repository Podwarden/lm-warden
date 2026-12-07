from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest

from lmw_kv.format import Location, SegmentWriter, load_or_create_data_key, read_record

NS_A = b"A" * 32
NS_B = b"B" * 32
KEY = b"\x01" * 32


def _k(i: int) -> bytes:
    return bytes([i]) * 32


def test_round_trip(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    items = [(_k(1), "full", b"alpha" * 10), (_k(2), "swa", b"beta"), (_k(3), "full", b"")]
    locs = [w.append(k, g, p) for k, g, p in items]
    w.close()
    for (k, g, p), loc in zip(items, locs, strict=True):
        assert read_record(tmp_path, loc, KEY, k, g) == p


def test_wrong_expectations_are_a_miss(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc = w.append(_k(1), "full", b"data")
    w.close()
    assert read_record(tmp_path, loc, KEY, _k(2), "full") is None
    assert read_record(tmp_path, loc, KEY, _k(1), "swa") is None
    assert read_record(tmp_path, loc, b"\x02" * 32, _k(1), "full") is None


def test_tamper_is_a_miss(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc = w.append(_k(1), "full", b"payload-bytes")
    w.close()
    seg = tmp_path / "000001.seg"
    orig = seg.read_bytes()

    # flip a payload (ciphertext) byte; the trailing CRC is recomputed-free, so the
    # CRC check alone must already reject it, and so would the AEAD tag
    end = loc.offset + loc.length
    b = bytearray(orig)
    b[end - 4 - 20] ^= 0x01
    seg.write_bytes(bytes(b))
    assert read_record(tmp_path, loc, KEY, _k(1), "full") is None

    # flip the stored block key (just after the u32 length)
    b = bytearray(orig)
    b[loc.offset + 4] ^= 0x01
    seg.write_bytes(bytes(b))
    assert read_record(tmp_path, loc, KEY, _k(1), "full") is None

    seg.write_bytes(orig)
    assert read_record(tmp_path, loc, KEY, _k(1), "full") == b"payload-bytes"


def test_bad_header_or_missing_file_is_a_miss(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc = w.append(_k(1), "full", b"x")
    w.close()
    seg = tmp_path / "000001.seg"
    orig = seg.read_bytes()
    seg.write_bytes(b"XXXXXXXX" + orig[8:])
    assert read_record(tmp_path, loc, KEY, _k(1), "full") is None
    seg.write_bytes(orig[:-3])  # truncated
    assert read_record(tmp_path, loc, KEY, _k(1), "full") is None
    seg.unlink()
    assert read_record(tmp_path, loc, KEY, _k(1), "full") is None
    assert read_record(tmp_path, Location(9, 0, 10), KEY, _k(1), "full") is None


def test_wrong_namespace_is_a_miss(tmp_path: Path) -> None:
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    wa = SegmentWriter(dir_a, NS_A, KEY)
    loc_a = wa.append(_k(1), "full", b"secret")
    wa.close()
    wb = SegmentWriter(dir_b, NS_B, KEY)
    wb.append(_k(9), "full", b"other-ns-data")
    wb.close()
    # ns A's location read against ns B's file set: never returns data
    assert read_record(dir_b, loc_a, KEY, _k(1), "full") is None
    # the same bytes moved under B's file name still do not decrypt for B's key
    (dir_b / "000001.seg").write_bytes((dir_a / "000001.seg").read_bytes())
    assert read_record(dir_b, loc_a, KEY, _k(1), "full") == b"secret"  # same file, same ns A
    # splice A's record into a file whose header says B: AAD (ns id) mismatches
    hdr_b = bytearray((dir_a / "000001.seg").read_bytes())
    hdr_b[10:42] = NS_B
    (dir_b / "000001.seg").write_bytes(bytes(hdr_b))
    assert read_record(dir_b, loc_a, KEY, _k(1), "full") is None


def test_segment_rolls_over(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY, segment_bytes=300)
    locs = [w.append(_k(i), "full", bytes([i]) * 100) for i in range(1, 6)]
    w.close()
    names = sorted(p.name for p in tmp_path.glob("*.seg"))
    assert len(names) > 1
    assert names[0] == "000001.seg"
    assert all(len(n) == len("000001.seg") and n[:6].isdigit() for n in names)
    assert {loc.segment for loc in locs} == {int(n[:6]) for n in names}
    for i, loc in enumerate(locs, start=1):
        assert read_record(tmp_path, loc, KEY, _k(i), "full") == bytes([i]) * 100


def test_rolling_to_a_new_segment_does_not_flush_the_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flush per segment stalled every other write to the disk; only ``close`` flushes."""
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    w = SegmentWriter(tmp_path, NS_A, KEY, segment_bytes=300)
    locs = [w.append(_k(i), "full", bytes([i]) * 100) for i in range(1, 6)]
    assert len({loc.segment for loc in locs}) > 2 and synced == []
    for i, loc in enumerate(locs, start=1):  # every record of the rolled segments reads back
        assert read_record(tmp_path, loc, KEY, _k(i), "full") == bytes([i]) * 100
    w.close()
    assert len(synced) == 1


def test_reopen_continues_with_new_segment(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc1 = w.append(_k(1), "full", b"one")
    w.close()
    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc2 = w.append(_k(2), "full", b"two")
    w.close()
    assert loc2.segment > loc1.segment
    assert read_record(tmp_path, loc1, KEY, _k(1), "full") == b"one"
    assert read_record(tmp_path, loc2, KEY, _k(2), "full") == b"two"


def test_data_key_created_once_with_mode_0600(tmp_path: Path) -> None:
    k1 = load_or_create_data_key(tmp_path)
    k2 = load_or_create_data_key(tmp_path)
    assert len(k1) == 32
    assert k1 == k2
    assert stat.S_IMODE(os.stat(tmp_path / "data.key").st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["data.key"]  # no temp litter


def test_corrupt_data_key_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "data.key").write_bytes(b"short")
    with pytest.raises(RuntimeError):
        load_or_create_data_key(tmp_path)


# ---- read_record_into (Task 13): the same checks, decrypted into a caller's buffer -----


def _into(tmp_path: Path, loc: Location, key: bytes, bk: bytes, group: str, size: int = 64):
    from lmw_kv.format import ReadBuffer, read_record_into

    out = bytearray(size)
    n = read_record_into(tmp_path, loc, key, bk, group, memoryview(out), ReadBuffer())
    return None if n is None else bytes(out[:n])


def test_read_record_into_round_trips_and_reuses_one_buffer(tmp_path: Path) -> None:
    from lmw_kv.format import ReadBuffer, read_record_into

    w = SegmentWriter(tmp_path, NS_A, KEY)
    items = [(_k(1), "full", b"alpha" * 10), (_k(2), "swa", b"beta"), (_k(3), "full", b"")]
    locs = [w.append(k, g, p) for k, g, p in items]
    w.close()
    buf = ReadBuffer()
    for (k, g, p), loc in zip(items, locs, strict=True):
        out = bytearray(len(p))
        assert read_record_into(tmp_path, loc, KEY, k, g, memoryview(out), buf) == len(p)
        assert bytes(out) == p
        assert read_record(tmp_path, loc, KEY, k, g) == p


def test_read_record_into_misses_exactly_where_read_record_does(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc = w.append(_k(1), "full", b"payload-bytes")
    w.close()
    assert _into(tmp_path, loc, KEY, _k(1), "full") == b"payload-bytes"
    assert _into(tmp_path, loc, KEY, _k(2), "full") is None
    assert _into(tmp_path, loc, KEY, _k(1), "swa") is None
    assert _into(tmp_path, loc, b"\x02" * 32, _k(1), "full") is None  # GCM tag
    assert _into(tmp_path, loc, KEY, _k(1), "full", size=5) is None  # buffer too small
    seg = tmp_path / "000001.seg"
    orig = seg.read_bytes()
    end = loc.offset + loc.length
    for at in (end - 4 - 20, loc.offset + 4, end - 1):  # ciphertext, block key, CRC
        b = bytearray(orig)
        b[at] ^= 0x01
        seg.write_bytes(bytes(b))
        assert _into(tmp_path, loc, KEY, _k(1), "full") is None
        assert read_record(tmp_path, loc, KEY, _k(1), "full") is None
    seg.write_bytes(orig[:-3])  # truncated
    assert _into(tmp_path, loc, KEY, _k(1), "full") is None
    seg.unlink()
    assert _into(tmp_path, loc, KEY, _k(1), "full") is None


def test_read_record_into_checks_the_crc_before_the_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CRC mismatch is a miss without decrypting: the CRC check stays on the read path."""
    from lmw_kv import format as format_

    w = SegmentWriter(tmp_path, NS_A, KEY)
    loc = w.append(_k(1), "full", b"payload-bytes")
    w.close()
    seg = tmp_path / "000001.seg"
    b = bytearray(seg.read_bytes())
    b[loc.offset + loc.length - 1] ^= 0x01  # only the stored CRC
    seg.write_bytes(bytes(b))
    calls: list[int] = []
    real = format_.AESGCM

    class Spy:
        def __init__(self, key: bytes) -> None:
            self._aead = real(key)

        def decrypt_into(self, *a: Any) -> Any:
            calls.append(1)
            return self._aead.decrypt_into(*a)

    monkeypatch.setattr(format_, "AESGCM", Spy)
    assert _into(tmp_path, loc, KEY, _k(1), "full") is None
    assert calls == []


def _many(
    tmp_path: Path, locs: list[Location], keys: list[bytes], groups: list[str], size: int = 128
):
    from lmw_kv.format import ReadBuffer, read_records_into

    outs = [bytearray(size) for _ in locs]
    items = [
        (loc, k, g, memoryview(o)) for loc, k, g, o in zip(locs, keys, groups, outs, strict=True)
    ]
    got = read_records_into(tmp_path, items, KEY, ReadBuffer())
    return [None if n is None else bytes(o[:n]) for n, o in zip(got, outs, strict=True)]


def test_read_records_into_reads_a_blocks_adjacent_records_in_one_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A block's records lie back to back: one header read and one data read for all."""
    w = SegmentWriter(tmp_path, NS_A, KEY)
    groups = ["full", "swa0", "swa1", "swa2"]
    payloads = [bytes([i]) * (20 + 30 * i) for i in range(4)]
    locs = [w.append(_k(1), g, p) for g, p in zip(groups, payloads, strict=True)]
    w.close()
    reads: list[int] = []
    real = os.preadv
    monkeypatch.setattr(
        os, "preadv", lambda fd, bufs, off: reads.append(off) or real(fd, bufs, off)
    )
    assert _many(tmp_path, locs, [_k(1)] * 4, groups) == payloads
    assert reads == [locs[0].offset]


def test_read_records_into_matches_read_record_across_segments_and_out_of_order(
    tmp_path: Path,
) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY, segment_bytes=300)
    payloads = [bytes([i]) * 100 for i in range(1, 6)]
    locs = [w.append(_k(i), "full", p) for i, p in enumerate(payloads, start=1)]
    w.close()
    assert len({loc.segment for loc in locs}) > 1
    order = [3, 0, 4, 1, 2]
    got = _many(tmp_path, [locs[i] for i in order], [_k(i + 1) for i in order], ["full"] * 5)
    assert got == [payloads[i] for i in order]


def test_read_records_into_misses_only_the_damaged_or_mismatched_record(tmp_path: Path) -> None:
    w = SegmentWriter(tmp_path, NS_A, KEY)
    locs = [w.append(_k(i), "full", bytes([i]) * 40) for i in range(1, 5)]
    w.close()
    seg = tmp_path / "000001.seg"
    b = bytearray(seg.read_bytes())
    b[locs[1].offset + locs[1].length - 30] ^= 0x01  # record 2's ciphertext
    seg.write_bytes(bytes(b))
    keys = [_k(1), _k(2), _k(9), _k(4)]  # record 3 asked under the wrong block key
    got = _many(tmp_path, locs, keys, ["full"] * 4)
    assert got == [bytes([1]) * 40, None, None, bytes([4]) * 40]
    missing = Location(99, locs[0].offset, locs[0].length)  # no such segment file
    assert _many(tmp_path, [missing, locs[0]], [_k(1), _k(1)], ["full", "full"]) == [
        None,
        bytes([1]) * 40,
    ]
