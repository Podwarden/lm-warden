# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""RAM packing: slot-frame namespaces registered with capped group sizes make the daemon's RAM
tier hold more blocks, with no daemon change beyond reporting it. Fills the tier to capacity."""

from __future__ import annotations

from pathlib import Path

import pytest

from lmw_kv import devcodec, slotframe
from lmw_kv.store import Store
from tests.unit.lmw_kv.test_store import (
    ROOT,
    Conn,
    _cfg,
    _ns,
    opened,  # noqa: F401  (fixture)
)

H = slotframe.HEADER_LEN
RAW = {"full": 65536, "gdn": 32768}


def _capped(ratio: float) -> dict[str, int]:
    return {g: H + int(n * ratio) + 1 for g, n in RAW.items()}


def _fill(tmp_path: Path, opened: list, sizes: dict[str, int], packed: bool) -> tuple[int, Store]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = _cfg(tmp_path, slots=8)
    cfg.ram_bytes = 40 * (65536 + 32768)  # whatever fits: the slot size decides the count
    s = Store(cfg)
    opened.append(s)
    ns_id = s.register_namespace(
        _ns(),
        sizes,
        nvme=False,
        slot_frames=True,
        raw_bytes={g: n + H for g, n in RAW.items()} if packed else None,
    )
    c = Conn(cfg.ram_path, sizes)
    opened.append(c)
    keys = [i.to_bytes(4, "big") * 8 for i in range(300)]  # more than any tier here holds
    for key in keys:
        offs = s.begin_save(ns_id, key, ROOT, b"")
        assert offs is not None  # RAM only: a full tier evicts its oldest block, never refuses
        for g, off in offs.items():
            fr = slotframe.pack(7, 1, RAW[g], sizes[g] - H, 1) + b"\x01" * (sizes[g] - H)
            c._mm[off : off + len(fr)] = fr
        s.commit_save(ns_id, key)
    s.flush()
    resident = sum(s.lookup(ns_id, [k]) for k in keys)  # blocks still in the tier
    return resident, s


def test_a_packed_tier_holds_about_one_over_the_ratio_more_blocks(
    tmp_path: Path, opened: list
) -> None:
    plain, _ = _fill(tmp_path / "a", opened, {g: n + H for g, n in RAW.items()}, False)
    packed, s = _fill(tmp_path / "b", opened, _capped(0.73), True)
    print(f"blocks in RAM: unpacked {plain}, packed at 0.73 {packed}")
    assert plain > 0 and 1.3 < packed / plain < 1.5  # 1 / 0.73 = 1.37, less page rounding
    st = s.stats()["compress"]["ram_pack"]
    assert st["blocks_capacity"] >= packed and st["blocks_used"] <= st["blocks_capacity"]
    assert st["blocks_capacity_unpacked"] < st["blocks_capacity"]
    assert st["slot_bytes"] < st["raw_slot_bytes"]


def test_without_packing_the_stat_says_the_two_capacities_are_equal(
    tmp_path: Path, opened: list
) -> None:
    n, s = _fill(tmp_path, opened, {g: v + H for g, v in RAW.items()}, False)
    st = s.stats()["compress"]["ram_pack"]
    assert st["blocks_capacity"] == st["blocks_capacity_unpacked"] and st["blocks_used"] >= n


def test_the_ratio_is_part_of_what_the_setting_means() -> None:
    assert devcodec.parse_pack("") == (0.0, "") == devcodec.parse_pack("0")
    assert devcodec.parse_pack("1") == (0.0, "") and devcodec.parse_pack("off") == (0.0, "")
    assert devcodec.parse_pack("0.73") == (0.73, "")
    for bad in ("0.2", "1.5", "abc", "-1", "0.499"):
        r, why = devcodec.parse_pack(bad)
        assert r == 0.0 and "LMW_KV_RAM_PACK" in why  # refused out loud, not read as off


def test_a_frame_longer_than_a_packed_slot_is_never_written_or_saved() -> None:
    torch = pytest.importorskip("torch")
    from lmw_kv import gpuframes

    class C:
        name, codec_id, align, batch_bytes = "c", 7, 64, 1 << 20

        def stats(self):
            return {}

    eng = gpuframes.FrameEngine(C(), 1, "cpu", scratch_bytes=1 << 16)  # type: ignore[arg-type]
    eng.slot_cap = {0: H + 100}
    views = {0: [torch.zeros(4, 512, dtype=torch.int8)]}
    lay = gpuframes.layout(views, [(0, 0), (0, 1)], 64)

    class Sv:
        def __init__(self, b: int) -> None:
            self.gid, self.block_id = 0, b

    parts = [(b"x" * 100,), (b"x" * 101,)]  # the second does not fit
    kept = eng.fitting([Sv(0), Sv(1)], lay, parts)  # type: ignore[arg-type]
    assert [k.block_id for k in kept] == [0] and eng.counts["pack_skipped"] == 1
    host = torch.zeros(4096, dtype=torch.int8)
    scratch = torch.zeros(1 << 12, dtype=torch.uint8)
    eng.write(host, 0, 0, lay, scratch, parts, gid=0)
    with pytest.raises(ValueError, match="packed slot"):
        eng.write(host, 0, 1, lay, scratch, parts, gid=0)
    with pytest.raises(ValueError, match="packed slot"):
        eng.write(host, 0, 0, lay, scratch, [None, None], gid=0)  # raw never fits
    assert eng.fitting([Sv(0)], lay, [None, None]) == []  # a block the codec left raw is skipped
