"""Batched GPU <-> host block copies for the vLLM connector (opt-in, see ``LMW_KV_COPY_BATCH``).

The per-block path (``LmwKVConnector._copy_in`` and ``_copy_out``) issues one ``copy_`` per
block per layer view: a step that saves 32 blocks of a 48 layer model makes about 1500
``cudaMemcpyAsync`` calls of one page each, and the CPU and the launch queue, not the bus,
set the speed. The functions here move the same bytes with a few operations per layer for
the whole batch of blocks:

- ``gather_rows`` (save): per layer one ``index_select`` of the batch's pages into a GPU
  temporary laid out the way a stored block is (the layers' pages side by side, one row
  per block), then one device-to-host copy of the temporary.
- ``scatter_rows`` (load): one host-to-device copy per block into a GPU temporary, then per
  layer one ``index_copy_`` of its columns into the layer's pages.

Rows are ``total`` bytes: the sum of the layers' page sizes, in the order the per-block
path writes them. Every tensor is ``int8``. The GPU temporary is at most ``max_bytes``,
so a big batch goes in chunks and the extra GPU memory stays small. No custom kernels:
only torch ops, so the result is byte-identical to the per-block path (a test checks
that, and ``tools/kv_copy_bench.py`` compares the speed).

``torch`` is imported when the module is, so importing it needs torch (the connector has
it; the store daemon never imports this module).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

#: Default most bytes of GPU temporary one chunk may take (``LMW_KV_COPY_BATCH_MB``).
DEFAULT_MAX_BYTES = 32 << 20


def row_bytes(views: Sequence[torch.Tensor]) -> int:
    """Bytes of one row: the layers' pages of one block."""
    return sum(int(v.shape[1]) for v in views)


def _chunk_rows(total: int, max_bytes: int) -> int:
    return max(1, max_bytes // max(total, 1))


def gather_rows(
    views: Sequence[torch.Tensor],
    bids: Sequence[int | None],
    out: torch.Tensor,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> None:
    """Copy block ``bids[i]`` of every layer view into row ``i`` of ``out`` (``(n, total)``).

    A ``None`` id leaves its row zero (the per-block path leaves it as it was; nothing
    reads it). ``out`` is the destination, typically a pinned host region; it is written
    in the order of the calling stream.
    """
    n = len(bids)
    total = row_bytes(views)
    if n == 0:
        return
    if tuple(out.shape) != (n, total):
        raise ValueError(f"out is {tuple(out.shape)}, need {(n, total)}")
    dev = views[0].device
    step = _chunk_rows(total, max_bytes)
    tmp = torch.empty((min(step, n), total), dtype=torch.int8, device=dev)
    for r0 in range(0, n, step):
        chunk = bids[r0 : r0 + step]
        m = len(chunk)
        valid = [i for i, b in enumerate(chunk) if b is not None]
        if not valid:
            out[r0 : r0 + m].zero_()
            continue
        whole = len(valid) == m
        t = tmp[:m]
        if not whole:
            t.zero_()
        ids = torch.tensor([chunk[i] for i in valid], dtype=torch.int64, device=dev)
        rows = None if whole else torch.tensor(valid, dtype=torch.int64, device=dev)
        col = 0
        for v in views:
            page = int(v.shape[1])
            picked = v.index_select(0, ids)
            if rows is None:
                t[:, col : col + page].copy_(picked)
            else:
                t[:, col : col + page].index_copy_(0, rows, picked)
            col += page
        out[r0 : r0 + m].copy_(t, non_blocking=True)


def scatter_rows(
    views: Sequence[torch.Tensor],
    items: Sequence[tuple[int, torch.Tensor]],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> None:
    """Copy each ``(block id, row)`` into block ``id`` of every layer view.

    ``row`` is a ``total`` byte host tensor (a slot's bytes in the mapped RAM file); the
    rows may lie anywhere. A block id may appear once only. Ordered on the calling stream.
    """
    n = len(items)
    total = row_bytes(views)
    if n == 0:
        return
    dev = views[0].device
    step = _chunk_rows(total, max_bytes)
    tmp = torch.empty((min(step, n), total), dtype=torch.int8, device=dev)
    for r0 in range(0, n, step):
        chunk = items[r0 : r0 + step]
        m = len(chunk)
        t = tmp[:m]
        for i, (_bid, row) in enumerate(chunk):
            t[i].copy_(row, non_blocking=True)
        ids = torch.tensor([b for b, _ in chunk], dtype=torch.int64, device=dev)
        col = 0
        for v in views:
            page = int(v.shape[1])
            v.index_copy_(0, ids, t[:, col : col + page])
            col += page


def copy_block_to_host(
    views: Sequence[torch.Tensor], block_id: Any, host: torch.Tensor, off: int
) -> None:
    """One store block, layer by layer, straight into ``host`` at ``off``: the per-block path.
    A block id is an int or, for packed small blocks, a tuple of ids (``None``: a null one,
    its bytes are skipped). Asynchronous when ``host`` is pinned and the views are on a GPU."""
    for bid in block_id if isinstance(block_id, tuple) else (block_id,):
        for v in views:
            n = int(v.shape[1])
            if bid is not None:
                host[off : off + n].copy_(v[bid], non_blocking=True)
            off += n


def gather_to_slots(
    views: Sequence[torch.Tensor],
    items: Sequence[tuple[Any, int]],
    host: torch.Tensor,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> None:
    """Copy each ``(block id, host offset)`` into ``host`` at its offset, with a few torch ops
    per layer for the whole batch and one device-to-host copy per block (not per layer).

    The direct-save counterpart of ``gather_rows``: the destination rows are the daemon's
    scattered slots, so the gather goes through a GPU temporary and each row is copied to
    its slot. A block id may be a tuple (packed small blocks, ``None`` for a null one): its
    sub-blocks sit side by side at the offset, as ``copy_block_to_host`` writes them. Same
    bytes as ``copy_block_to_host`` for every non-null sub-block.
    """
    total = row_bytes(views)
    rows: list[tuple[int | None, int]] = []
    for block_id, off in items:
        for k, bid in enumerate(block_id if isinstance(block_id, tuple) else (block_id,)):
            rows.append((bid, off + k * total))
    if not rows:
        return
    step = _chunk_rows(total, max_bytes)
    dev = views[0].device
    tmp = torch.empty((min(step, len(rows)), total), dtype=torch.int8, device=dev)
    for r0 in range(0, len(rows), step):
        chunk = rows[r0 : r0 + step]
        valid = [i for i, (b, _) in enumerate(chunk) if b is not None]
        if not valid:
            continue
        ids = torch.tensor([chunk[i][0] for i in valid], dtype=torch.int64, device=dev)
        col = 0
        t = tmp[: len(valid)]
        for v in views:
            page = int(v.shape[1])
            t[:, col : col + page].copy_(v.index_select(0, ids))
            col += page
        for j, i in enumerate(valid):
            o = chunk[i][1]
            host[o : o + total].copy_(t[j], non_blocking=True)


def stage_saves(
    views_by_gid: Mapping[int, Sequence[torch.Tensor]],
    saves: Sequence[tuple[int, Any]],
    buf: torch.Tensor,
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[tuple[int, Any], int]:
    """Gather a step's blocks into the staging buffer ``buf``; returns ``(gid, block id) ->``
    the offset of the block's bytes, which are one run of ``len(block) * row`` bytes.

    ``saves`` lists ``(gid, block id)``, where a block id is an int or, for a group of
    small blocks packed into one store block, a tuple of ids (``None`` for a null one).
    A block listed twice is staged once. A group's blocks sit side by side, groups one
    after the other in the order they first appear, so a group costs a few torch ops per
    layer whatever the number of its blocks. Same bytes as the per-block loop, a different
    layout of ``buf``, which only ``offsets`` describes.
    """
    per: dict[int, list[Any]] = {}
    seen: set[tuple[int, Any]] = set()
    for gid, block_id in saves:
        if (gid, block_id) in seen:
            continue
        seen.add((gid, block_id))
        per.setdefault(gid, []).append(block_id)
    offsets: dict[tuple[int, Any], int] = {}
    off = 0
    for gid, blocks in per.items():
        views = views_by_gid[gid]
        total = row_bytes(views)
        bids: list[int | None] = []
        for block_id in blocks:
            offsets[(gid, block_id)] = off + len(bids) * total
            bids.extend(block_id if isinstance(block_id, tuple) else (block_id,))
        region = buf[off : off + len(bids) * total].view(len(bids), total)
        gather_rows(views, bids, region, max_bytes=max_bytes)
        off += len(bids) * total
    return offsets
