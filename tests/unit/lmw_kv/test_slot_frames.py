# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""Slot-frame namespaces: the engine compresses a group before it reaches host memory, the store
keeps header and stored bytes and trims the rest. Community code only: a stand-in plug-in and
hand-made frames, no GPU and no paid package."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import codec, devcodec, slotframe
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    GROUPS,
    ROOT,
    Conn,
    _cfg,
    _disk,
    _ns,
    opened,  # noqa: F401  (fixture)
)

H = slotframe.HEADER_LEN
SIZES = {g: n + H for g, n in GROUPS.items()}  # what an engine registers: raw plus the header
CODEC_ID = 99


def _frame(group: str, raw: int, stored: int, fill: int) -> bytes:
    """A compressed-looking group: header, ``stored`` bytes, then junk up to the slot size."""
    head = slotframe.pack(CODEC_ID, 1, raw, stored, stored // 2)
    body = bytes([fill]) * stored
    return head + body + b"\xee" * (SIZES[group] - H - stored)


def _save_frames(s: Store, c: Conn, ns_id: bytes, key: bytes, frames: dict[str, bytes]) -> None:
    offsets = s.begin_save(ns_id, key, ROOT, b"")
    assert offsets is not None
    for g, off in offsets.items():
        c._mm[off : off + len(frames[g])] = frames[g]
    s.commit_save(ns_id, key)


def _open(opened: list, tmp_path: Path, compress: str = "off") -> tuple[Store, bytes, Conn, Any]:
    cfg = dataclasses.replace(_cfg(tmp_path), compress=compress)
    s = Store(cfg)
    opened.append(s)
    ns_id = s.register_namespace(_ns(), SIZES, slot_frames=True)
    c = Conn(cfg.ram_path, SIZES)
    opened.append(c)
    return s, ns_id, c, cfg


def _reopen(opened: list, cfg: Any) -> tuple[Store, bytes, Conn]:
    for t in reversed(opened):
        t.close()
    opened.clear()
    s = Store(cfg)
    opened.append(s)
    ns_id = s.register_namespace(_ns(), SIZES, slot_frames=True)
    c = Conn(cfg.ram_path, SIZES)
    opened.append(c)
    return s, ns_id, c


class _Rev:
    """A daemon-side codec that would mangle anything it is given."""

    def names(self) -> list[str]:
        return ["rev"]

    def has(self, name: str) -> bool:
        return name == "rev"

    def encode(self, payload: bytes, codec_name: str, transform: str) -> bytes:
        raise AssertionError("the daemon must not encode a slot-frame namespace")

    def decode(self, frame: Any, out: Any) -> int | None:
        raise AssertionError("the daemon must not decode a slot-frame namespace")

    def raw_len(self, frame: Any) -> int:
        return 0

    def transform_for(self, kv_dtype: str) -> str:
        return "none"


def test_a_header_round_trips_and_bad_ones_are_refused() -> None:
    head = slotframe.pack(64, 1, 1000, 600, 300)
    assert len(head) == H
    fr = slotframe.parse(head + b"x" * 600, 700)
    assert fr == slotframe.SlotFrame(64, 1, 1000, 600, 300) and fr.total == H + 600
    assert slotframe.parse(head, 100) is None  # does not fit the slot
    assert slotframe.parse(b"XX" + head[2:]) is None  # magic
    assert slotframe.parse(head[: H - 1]) is None  # short
    assert slotframe.parse(slotframe.pack(0, 0, 10, 9)) is None  # a raw frame holds what it says
    assert slotframe.parse(slotframe.raw_header(10)) is not None


def test_only_the_stored_bytes_of_a_slot_frame_reach_the_disk(tmp_path: Path, opened: list) -> None:
    s, ns_id, c, cfg = _open(opened, tmp_path)
    key = b"\x01" * 32
    frames = {"full": _frame("full", 1000, 200, 7), "gdn": _frame("gdn", 300, 50, 9)}
    _save_frames(s, c, ns_id, key, frames)
    s.flush()
    whole = sum(len(f) for f in frames.values())
    assert _disk(cfg) < whole - 700  # about 250 stored bytes, not the 1316 of the slots
    st = s.stats()["compress"]["engine_side"]
    assert st["blocks"] == 2 and st["compressed_blocks"] == 2 and st["invalid"] == 0
    assert st["raw_bytes"] == (1000 + H) + (300 + H)
    assert st["stored_bytes"] == (200 + H) + (50 + H)
    # from disk: the head of each slot is what was stored, nothing is claimed past it
    s, ns_id, c = _reopen(opened, cfg)
    h = s.begin_load(ns_id, [key])
    assert len(h.slots) == 1
    for g, off in h.slots[0].items():
        fr = slotframe.parse(c._mm[off : off + H])
        assert fr is not None
        want = frames[g][: fr.total]
        assert bytes(c._mm[off : off + fr.total]) == want
    s.end_load(h.id)


def test_the_daemon_codec_never_touches_a_slot_frame_namespace(
    tmp_path: Path, opened: list
) -> None:
    codec.install(_Rev())
    try:
        s, ns_id, c, cfg = _open(opened, tmp_path, compress="rev")
        key = b"\x02" * 32
        _save_frames(s, c, ns_id, key, {"full": _frame("full", 1000, 100, 1),
                                        "gdn": _frame("gdn", 300, 100, 2)})  # fmt: skip
        s.flush()  # an AssertionError in the writer would have lost the block
        s, ns_id, c = _reopen(opened, dataclasses.replace(cfg, compress="rev"))
        h = s.begin_load(ns_id, [key])
        assert len(h.slots) == 1
        s.end_load(h.id)
    finally:
        codec.uninstall()


def test_a_payload_without_a_valid_header_is_written_whole_and_read_as_a_miss(
    tmp_path: Path, opened: list
) -> None:
    s, ns_id, c, cfg = _open(opened, tmp_path)
    good, bad = b"\x03" * 32, b"\x04" * 32
    _save_frames(s, c, ns_id, good, {"full": _frame("full", 1000, 100, 3),
                                     "gdn": _frame("gdn", 300, 100, 4)})  # fmt: skip
    junk = {g: bytes([5]) * SIZES[g] for g in SIZES}
    # a header that claims more stored bytes than the slot has is junk too
    liar = dict(junk, gdn=slotframe.pack(CODEC_ID, 1, 300, 9999, 0) + b"\0" * (SIZES["gdn"] - H))
    _save_frames(s, c, ns_id, bad, liar)
    s.flush()
    assert s.stats()["compress"]["engine_side"]["invalid"] == 2
    s, ns_id, c = _reopen(opened, cfg)
    h = s.begin_load(ns_id, [bad])
    assert h.slots == []  # never promoted: the engine would only see a bad header
    s.end_load(h.id)
    h = s.begin_load(ns_id, [good])
    assert len(h.slots) == 1  # the valid block beside it is unaffected
    s.end_load(h.id)


def test_the_payload_format_is_fixed_by_the_first_registration(
    tmp_path: Path, opened: list
) -> None:
    s, ns_id, c, cfg = _open(opened, tmp_path)
    with pytest.raises(ValueError, match="payload format"):
        s.register_namespace(_ns(), SIZES, slot_frames=False)
    assert s.register_namespace(_ns(), SIZES, slot_frames=True) == ns_id


def test_decide_follows_the_daemon_and_the_installed_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Fake:
        name = "fake-gpu"
        setting = "fake"
        codec_id = CODEC_ID
        align = 64
        batch_bytes = 1 << 20

        def transform_for(self, kv_dtype: str) -> int | None:
            return 1 if "bfloat16" in kv_dtype else None

    monkeypatch.setattr(
        devcodec, "load", lambda want: (Fake(), "") if want == "fake" else (None, "none")
    )
    dt = "auto/torch.bfloat16"
    # nothing asked: no frames, no warning text
    assert devcodec.decide({"minor": 10}, dt) == (None, None, "")
    assert devcodec.decide({"minor": 10, "compress": "zstd"}, dt) == (None, None, "")
    got = devcodec.decide({"minor": 10, "compress": "fake"}, dt)
    assert got[0] is not None and got[1] == 1 and got[2] == ""
    # asked, but it cannot be done: the reason is returned so the connector says it out loud
    assert "too old" in devcodec.decide({"minor": 9, "compress": "fake"}, dt)[2]
    assert "too old" in devcodec.decide({"compress": "fake"}, dt)[2]
    assert devcodec.decide({"minor": 10, "compress": "other"}, dt)[2] == "none"
    assert "does not take" in devcodec.decide({"minor": 10, "compress": "fake"}, "fp8/fp8")[2]


def test_a_build_without_device_codecs_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(devcodec, "entry_points", lambda group: [])
    codec_, why = devcodec.load("nvcomp")
    assert codec_ is None and "no GPU block codec" in why
    assert devcodec.decide({"minor": 10, "compress": "nvcomp"}, "auto/bfloat16")[2] == why

    class Broken:
        name = "broken"

        def load(self) -> Any:
            raise ImportError("no such module")

    monkeypatch.setattr(devcodec, "entry_points", lambda group: [Broken()])
    assert devcodec.load("nvcomp")[0] is None


def test_raw_frames_say_why_and_the_stats_split_by_group_and_reason(
    tmp_path: Path, opened: list
) -> None:
    s, ns_id, c, cfg = _open(opened, tmp_path)

    def raw(group: str, reason: int) -> bytes:
        n = GROUPS[group]
        return slotframe.raw_header(n, reason) + b"\x01" * n

    _save_frames(s, c, ns_id, b"\x05" * 32, {
        "full": raw("full", slotframe.REASON_BY_NAME["step_too_big"]),
        "gdn": _frame("gdn", 300, 50, 1),
    })  # fmt: skip
    _save_frames(s, c, ns_id, b"\x06" * 32, {
        "full": _frame("full", 1000, 200, 2),
        "gdn": raw("gdn", slotframe.REASON_BY_NAME["not_shrunk"]),
    })  # fmt: skip
    s.flush()
    es = s.stats()["compress"]["engine_side"]
    assert es["raw_reasons"] == {"step_too_big": 1, "not_shrunk": 1}
    assert (
        es["by_group"]["full"]["blocks"] == 2 and es["by_group"]["full"]["compressed_blocks"] == 1
    )
    assert es["by_group"]["gdn"]["compressed_blocks"] == 1
