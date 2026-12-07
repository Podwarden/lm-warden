"""Batched block copies are byte-identical to the per-block path (``lmw_kv.gather``).

CPU tensors stand in for the GPU's: the ops are the same torch calls, so the layout and the
bytes are what a GPU run produces. Skipped where torch is not installed.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from lmw_kv import gather  # noqa: E402

NB = 40  # blocks in a fake KV cache


def _layers(pages: list[int], pad: int = 64, seed: int = 0) -> list[Any]:
    """Per-layer ``(NB, page)`` views with a row stride wider than the page, filled with
    random bytes, built like the connector's (``set_`` on a larger storage)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for page in pages:
        stride = page + pad
        store = torch.randint(-128, 128, (NB * stride,), dtype=torch.int8, generator=g)
        out.append(
            torch.tensor([], dtype=torch.int8).set_(
                store.untyped_storage(), 0, (NB, page), (stride, 1)
            )
        )
    return out


def _snapshot(views: list[Any]) -> list[bytes]:
    return [bytes(v.untyped_storage()) if hasattr(v, "untyped_storage") else b"" for v in views]


def _old_out(views: list[Any], block_id: Any, buf: Any, off: int) -> int:
    """The per-block path of ``_stage_saves``."""
    for bid in block_id if isinstance(block_id, tuple) else (block_id,):
        for v in views:
            n = v.shape[1]
            if bid is not None:
                buf[off : off + n].copy_(v[bid])
            off += n
    return off


def _old_in(views: list[Any], block_id: Any, host: Any, off: int) -> None:
    """``LmwKVConnector._copy_in``."""
    for bid in block_id if isinstance(block_id, tuple) else (block_id,):
        for v in views:
            n = v.shape[1]
            if bid is not None:
                v[bid].copy_(host[off : off + n])
            off += n


PAGES = [[48], [48, 80, 16], [128] * 5, [1, 7, 3]]


@pytest.mark.parametrize("pages", PAGES)
@pytest.mark.parametrize("max_bytes", [1 << 20, 1, 200])  # one chunk, one row, a few rows
def test_gather_rows_equals_the_per_block_copies(pages: list[int], max_bytes: int) -> None:
    views = _layers(pages)
    total = sum(pages)
    bids = [3, 0, 17, 39, 5, 6, 22]
    ref = torch.zeros(len(bids) * total, dtype=torch.int8)
    off = 0
    for b in bids:
        off = _old_out(views, b, ref, off)
    out = torch.full((len(bids), total), 99, dtype=torch.int8)
    gather.gather_rows(views, bids, out, max_bytes=max_bytes)
    assert torch.equal(out.view(-1), ref)


@pytest.mark.parametrize("max_bytes", [1 << 20, 1, 150])
def test_a_null_block_leaves_a_zero_row_and_the_others_are_exact(max_bytes: int) -> None:
    pages = [48, 80]
    views = _layers(pages)
    total = sum(pages)
    bids: list[int | None] = [2, None, 9, None, None, 11]
    out = torch.full((len(bids), total), 55, dtype=torch.int8)
    gather.gather_rows(views, bids, out, max_bytes=max_bytes)
    for i, b in enumerate(bids):
        if b is None:
            assert not out[i].any()
        else:
            want = torch.cat([v[b] for v in views])
            assert torch.equal(out[i], want)
    # a batch of nothing but null blocks
    only_none = torch.full((3, total), 7, dtype=torch.int8)
    gather.gather_rows(views, [None, None, None], only_none, max_bytes=max_bytes)
    assert not only_none.any()


def test_gather_rows_refuses_a_wrongly_shaped_destination() -> None:
    views = _layers([16])
    with pytest.raises(ValueError):
        gather.gather_rows(views, [1, 2], torch.zeros((3, 16), dtype=torch.int8))


@pytest.mark.parametrize("pages", PAGES)
@pytest.mark.parametrize("max_bytes", [1 << 20, 1, 300])
def test_scatter_rows_equals_the_per_block_copies(pages: list[int], max_bytes: int) -> None:
    total = sum(pages)
    host = torch.randint(-128, 128, (50 * total,), dtype=torch.int8)
    bids = [4, 31, 0, 12, 13, 38]
    slots = [7, 0, 21, 3, 49, 10]  # scattered slots of the mapped file
    a, b = _layers(pages, seed=1), _layers(pages, seed=1)
    for bid, slot in zip(bids, slots, strict=True):
        _old_in(a, bid, host, slot * total)
    gather.scatter_rows(
        b,
        [
            (bid, host[slot * total : (slot + 1) * total])
            for bid, slot in zip(bids, slots, strict=True)
        ],
        max_bytes=max_bytes,
    )
    for va, vb in zip(a, b, strict=True):
        assert torch.equal(va, vb)
    # the storage between the pages and the blocks nobody named are untouched, byte for byte
    for va, vb in zip(a, b, strict=True):
        assert bytes(va.untyped_storage()) == bytes(vb.untyped_storage())


def test_gather_then_scatter_round_trips_into_another_cache() -> None:
    pages = [48, 80, 16]
    src, dst = _layers(pages, seed=2), _layers(pages, seed=3)
    total = sum(pages)
    bids = [1, 8, 20, 21]
    stage = torch.zeros((len(bids), total), dtype=torch.int8)
    gather.gather_rows(src, bids, stage)
    gather.scatter_rows(dst, [(b, stage[i]) for i, b in enumerate(bids)])
    for b in bids:
        for vs, vd in zip(src, dst, strict=True):
            assert torch.equal(vs[b], vd[b])


def _old_stage(views_by_gid: dict[int, list[Any]], saves: list[tuple[int, Any]], buf: Any) -> dict:
    offsets: dict[tuple[int, Any], int] = {}
    off = 0
    for gid, block_id in saves:
        if (gid, block_id) in offsets:
            continue
        offsets[(gid, block_id)] = off
        off = _old_out(views_by_gid[gid], block_id, buf, off)
    return offsets


def test_stage_saves_gives_every_block_the_same_bytes_as_the_per_block_path() -> None:
    rng = random.Random(7)
    views = {0: _layers([48, 80], seed=4), 1: _layers([128] * 3, seed=5), 2: _layers([16], seed=6)}
    saves: list[tuple[int, Any]] = []
    for _ in range(40):
        gid = rng.choice([0, 1, 2])
        if gid == 2:  # a group of small blocks packed four to a store block, some null
            bid: Any = tuple(rng.choice([None, rng.randrange(NB)]) for _ in range(4))
        else:
            bid = rng.randrange(NB)
        saves.append((gid, bid))
    saves += saves[:5]  # offered twice: staged once
    size = sum(
        len(b) * sum(v.shape[1] for v in views[g])
        if isinstance(b, tuple)
        else sum(v.shape[1] for v in views[g])
        for g, b in dict.fromkeys(saves)
    )
    old = torch.zeros(size, dtype=torch.int8)
    new = torch.zeros(size, dtype=torch.int8)
    off_old = _old_stage(views, saves, old)
    off_new = gather.stage_saves(views, saves, new, max_bytes=500)
    assert set(off_old) == set(off_new)
    for (gid, bid), o in off_old.items():
        total = sum(v.shape[1] for v in views[gid])
        n = (len(bid) if isinstance(bid, tuple) else 1) * total
        got = new[off_new[(gid, bid)] : off_new[(gid, bid)] + n]
        want = old[o : o + n]
        if isinstance(bid, tuple):  # a null sub-block's bytes are unspecified (never read)
            for j, sub in enumerate(bid):
                if sub is not None:
                    assert torch.equal(
                        got[j * total : (j + 1) * total], want[j * total : (j + 1) * total]
                    )
        else:
            assert torch.equal(got, want)


def test_a_staged_block_survives_the_full_save_to_load_cycle() -> None:
    """gather -> (the daemon's slot, a plain copy) -> scatter, against the per-block path."""
    pages = [48, 80]
    total = sum(pages)
    src = {0: _layers(pages, seed=8)}
    saves = [(0, 3), (0, 9), (0, 30)]
    stage = torch.zeros(len(saves) * total, dtype=torch.int8)
    offs = gather.stage_saves(src, saves, stage)
    host = torch.zeros(10 * total, dtype=torch.int8)  # slots of the mapped file
    for slot, (gid, bid) in enumerate(saves):
        host[slot * total : (slot + 1) * total] = stage[offs[(gid, bid)] : offs[(gid, bid)] + total]
    a, b = _layers(pages, seed=9), _layers(pages, seed=9)
    for slot, (_gid, bid) in enumerate(saves):
        _old_in(a, bid, host, slot * total)
    gather.scatter_rows(
        b, [(bid, host[slot * total : (slot + 1) * total]) for slot, (_g, bid) in enumerate(saves)]
    )
    for va, vb in zip(a, b, strict=True):
        assert torch.equal(va, vb)
    for _gid, bid in saves:  # and the restored blocks are the saved ones
        for vs, vb in zip(src[0], b, strict=True):
            assert torch.equal(vs[bid], vb[bid])


# ---- direct saves (LMW_KV_SAVE_DIRECT=1) write the staged path's bytes ----------------


def _host_after_staged(views: dict[int, list[Any]], saves: list[tuple[int, Any]], slots: dict):
    """The old path: GPU -> staging buffer (``stage_saves``), then buffer -> each slot."""
    host = torch.zeros(1 << 16, dtype=torch.int8)
    size = sum(
        (len(b) if isinstance(b, tuple) else 1) * gather.row_bytes(views[g]) for g, b in saves
    )
    buf = torch.zeros(size, dtype=torch.int8)
    offs = gather.stage_saves(views, saves, buf, max_bytes=300)
    for (gid, bid), slot in slots.items():
        n = (len(bid) if isinstance(bid, tuple) else 1) * gather.row_bytes(views[gid])
        host[slot : slot + n].copy_(buf[offs[(gid, bid)] : offs[(gid, bid)] + n])
    return host


@pytest.mark.parametrize("batched", [False, True])
def test_direct_saves_write_the_same_bytes_as_the_staged_path(batched: bool) -> None:
    views = {
        0: _layers(PAGES[1], seed=1),
        1: _layers(PAGES[2], seed=2),
        2: _layers(PAGES[3], seed=3),
    }
    saves: list[tuple[int, Any]] = [(0, 4), (1, 9), (0, 30), (2, (5, 6, 7, 8)), (1, 21)]
    slots: dict[tuple[int, Any], int] = {}
    off = 0
    for gid, bid in saves:
        slots[(gid, bid)] = off
        off += (len(bid) if isinstance(bid, tuple) else 1) * gather.row_bytes(views[gid]) + 17
    want = _host_after_staged(views, saves, slots)
    got = torch.zeros(1 << 16, dtype=torch.int8)
    if batched:
        for gid in views:
            items = [(b, slots[(g, b)]) for g, b in saves if g == gid]
            gather.gather_to_slots(views[gid], items, got, max_bytes=250)
    else:
        for gid, bid in saves:
            gather.copy_block_to_host(views[gid], bid, got, slots[(gid, bid)])
    assert torch.equal(got, want)


def test_a_null_sub_block_is_skipped_and_the_others_are_exact() -> None:
    views = {0: _layers([48, 80], seed=4)}
    total = gather.row_bytes(views[0])
    for fn in ("each", "batch"):
        got = torch.full((4 * total,), 5, dtype=torch.int8)
        bid = (3, None, 9)
        if fn == "each":
            gather.copy_block_to_host(views[0], bid, got, 0)
        else:
            gather.gather_to_slots(views[0], [(bid, 0)], got)
        assert torch.equal(got[:total], torch.cat([v[3] for v in views[0]]))
        assert (got[total : 2 * total] == 5).all()  # untouched
        assert torch.equal(got[2 * total : 3 * total], torch.cat([v[9] for v in views[0]]))
