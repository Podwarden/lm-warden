"""One-launch GPU <-> host block copies (opt-in, ``LMW_KV_COPY_KERNEL=1``).

``lmw_kv.gather`` batches the copies of one KV group with a few torch operations per layer.
This module goes one step further: the whole step, every layer of every group, is one
kernel launch. Triton is used so the same source builds for NVIDIA, AMD and Intel GPUs.

How it works
------------
The host builds a *work table* with one entry per (block, layer): the GPU address of that
layer's page for that block, the host address it moves to or from, and its size in bytes.
The table goes to the device in one small copy and the kernel's grid is
``(entries, chunks of the biggest page)``: each program copies one chunk of one page, with
64-bit words when every address and size allows it, bytes otherwise. Addresses are plain
64-bit integers cast to pointers in the kernel, so the layers need not be one tensor, may have
any row stride, and the host side can be a pinned staging buffer or the mapped shared-memory
file itself (the host range must be registered with ``cudaHostRegisterMapped``: see the
connector). Every tensor is moved as bytes, so ``bf16``, ``fp16`` and ``fp8`` caches are
all the same to it; a group of small blocks packed into one store block (a tuple of ids,
``None`` for a null one) is expanded into consecutive rows like ``gather`` does.

Design reference: the planning idea (block ids in, one fused copy per step) follows the
description of LMCache's multiprocess transfer (``object_group_transfer/planning.py`` and
``csrc/cuda/mp_mem_kernels.cu``, Apache-2.0). No code was copied from it.

The table builders (``plan_save``, ``plan_load``) are plain numpy and are tested on any
machine, including by replaying a table with ``memmove``. The kernel itself needs Triton and
a GPU: it is tested by ``tests/unit/lmw_kv/test_kernel_gpu.py`` (skipped without CUDA) and
``tools/kv_copy_bench.py``, never on a Mac. ``available()`` is False without them, and the
connector then falls back to ``lmw_kv.gather`` (``LMW_KV_COPY_BATCH``), then to per-block
copies.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

log = logging.getLogger("lmw_kv.kernel")

#: Words per program: a program moves ``BLOCK * word`` bytes.
BLOCK = 1024

try:  # pragma: no cover - needs triton
    import triton
    import triton.language as tl

    _HAVE_TRITON = True
except Exception:  # not installed (macOS, a CPU image) or too old
    _HAVE_TRITON = False

if _HAVE_TRITON:  # pragma: no cover - needs a GPU

    @triton.jit  # type: ignore[untyped-decorator]
    def _copy_rows(
        tab_ptr,  # int64 [3, n]: GPU address, host address, bytes
        n,
        TO_HOST: tl.constexpr,
        WORD: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        e = tl.program_id(0)
        c = tl.program_id(1)
        gpu = tl.load(tab_ptr + e)
        host = tl.load(tab_ptr + n + e)
        size = tl.load(tab_ptr + 2 * n + e)
        words = size // WORD
        idx = c * BLOCK + tl.arange(0, BLOCK)
        mask = idx < words
        if WORD == 8:
            g = gpu.to(tl.pointer_type(tl.int64)) + idx
            h = host.to(tl.pointer_type(tl.int64)) + idx
        else:
            g = gpu.to(tl.pointer_type(tl.int8)) + idx
            h = host.to(tl.pointer_type(tl.int8)) + idx
        if TO_HOST:
            tl.store(h, tl.load(g, mask=mask), mask=mask)
        else:
            tl.store(g, tl.load(h, mask=mask), mask=mask)


def available() -> bool:
    """Is a kernel launch possible here: Triton importable and a GPU torch can use."""
    if not _HAVE_TRITON:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


# ---- work tables (numpy only) -------------------------------------------------------------


class Table:
    """``addrs`` is an ``int64 (3, n)`` array: GPU address, host address, bytes per entry."""

    def __init__(self, addrs: np.ndarray) -> None:
        self.addrs = addrs
        self.n = int(addrs.shape[1])
        self.max_bytes = int(addrs[2].max()) if self.n else 0

    @property
    def word(self) -> int:
        """8 when every address and size is a multiple of 8, else 1 (byte copies)."""
        if not self.n:
            return 8
        bits = int(np.bitwise_or.reduce(self.addrs.reshape(-1)))
        return 8 if bits % 8 == 0 else 1


def _layer_arrays(views: Sequence[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per layer: the address of block 0, the bytes between blocks, the page bytes, and the
    byte column of the page inside a stored block. ``views`` are ``(blocks, page)`` int8."""
    base = np.array([int(v.data_ptr()) for v in views], dtype=np.int64)
    stride = np.array([int(v.stride(0)) * int(v.element_size()) for v in views], dtype=np.int64)
    page = np.array([int(v.shape[1]) for v in views], dtype=np.int64)
    col = np.concatenate(([0], np.cumsum(page)[:-1])).astype(np.int64)
    return base, stride, page, col


def _rows(block_id: Any, off: int, total: int) -> list[tuple[int, int]]:
    """``(GPU block id, host offset)`` rows of one store block; ``-1`` marks a null one."""
    ids = block_id if isinstance(block_id, tuple) else (block_id,)
    return [(-1 if b is None else int(b), off + k * total) for k, b in enumerate(ids)]


def plan_load(
    views_by_gid: Mapping[int, Sequence[Any]],
    items: Sequence[tuple[int, Any, int]],
    host_base: int,
) -> Table:
    """The table for loading ``items`` (``(gid, block id, host offset)``): host -> GPU. The host
    offsets are relative to ``host_base``, the address of the mapped shared-memory file."""
    return _plan(views_by_gid, items, host_base)


def plan_save(
    views_by_gid: Mapping[int, Sequence[Any]],
    items: Sequence[tuple[int, Any, int]],
    host_base: int,
) -> Table:
    """The table for saving ``items`` (``(gid, block id, host offset)``): GPU -> host. The same
    table shape as ``plan_load``; the direction is the kernel's argument."""
    return _plan(views_by_gid, items, host_base)


def _plan(
    views_by_gid: Mapping[int, Sequence[Any]],
    items: Sequence[tuple[int, Any, int]],
    host_base: int,
) -> Table:
    per_gid: dict[int, list[tuple[int, int]]] = {}
    totals: dict[int, int] = {}  # a group's row bytes, summed over its layers once per call
    for gid, block_id, off in items:
        if gid not in totals:
            totals[gid] = int(sum(int(v.shape[1]) for v in views_by_gid[gid]))
        per_gid.setdefault(gid, []).extend(_rows(block_id, off, totals[gid]))
    parts = []
    for gid, rows in per_gid.items():
        rows = [r for r in rows if r[0] >= 0]
        if not rows:
            continue
        base, stride, page, col = _layer_arrays(views_by_gid[gid])
        bids = np.array([r[0] for r in rows], dtype=np.int64)
        offs = np.array([r[1] for r in rows], dtype=np.int64)
        gpu = base[None, :] + bids[:, None] * stride[None, :]
        host = host_base + offs[:, None] + col[None, :]
        size = np.broadcast_to(page[None, :], gpu.shape)
        parts.append(np.stack([gpu.reshape(-1), host.reshape(-1), size.reshape(-1)]))
    if not parts:
        return Table(np.zeros((3, 0), dtype=np.int64))
    return Table(np.ascontiguousarray(np.concatenate(parts, axis=1)))


def stage_layout(
    views_by_gid: Mapping[int, Sequence[Any]], saves: Sequence[tuple[int, Any]]
) -> tuple[list[tuple[int, Any, int]], dict[tuple[int, Any], int], int]:
    """The staging buffer layout of ``gather.stage_saves`` (a block listed twice once, a group's
    blocks side by side, groups in order of first appearance): the ``(gid, block id, offset)``
    items, the ``(gid, block id) -> offset`` map and the bytes needed."""
    per: dict[int, list[Any]] = {}
    seen: set[tuple[int, Any]] = set()
    for gid, block_id in saves:
        if (gid, block_id) in seen:
            continue
        seen.add((gid, block_id))
        per.setdefault(gid, []).append(block_id)
    items: list[tuple[int, Any, int]] = []
    offsets: dict[tuple[int, Any], int] = {}
    off = 0
    for gid, blocks in per.items():
        total = int(sum(int(v.shape[1]) for v in views_by_gid[gid]))
        for block_id in blocks:
            offsets[(gid, block_id)] = off
            items.append((gid, block_id, off))
            off += (len(block_id) if isinstance(block_id, tuple) else 1) * total
    return items, offsets, off


# ---- launching --------------------------------------------------------------------------------


def launch(table: Table, *, to_host: bool, device: Any) -> None:  # pragma: no cover - needs a GPU
    """Run the copy on the current stream: ``to_host`` GPU -> host, else host -> GPU. One launch
    for the whole table. The table goes to ``device`` in one small copy."""
    import torch

    if not table.n:
        return
    dev_tab = torch.from_numpy(table.addrs).to(device, non_blocking=True)
    word = table.word
    chunks = max(1, -(-table.max_bytes // (word * BLOCK)))
    _copy_rows[(table.n, chunks)](dev_tab, table.n, TO_HOST=to_host, WORD=word, BLOCK=BLOCK)


class KernelCopier:
    """The connector's handle on the kernel: ``save`` and ``load`` of ``(gid, block id, offset)``
    items against the mapped host range. ``views_by_gid`` are the per-layer int8 views."""

    def __init__(self, views_by_gid: Mapping[int, Sequence[Any]], host: Any) -> None:
        self.views = views_by_gid
        self.host = host
        self.base = int(host.data_ptr())
        self.device = next(iter(views_by_gid.values()))[0].device

    def save(self, items: Sequence[tuple[int, Any, int]]) -> None:
        launch(plan_save(self.views, items, self.base), to_host=True, device=self.device)

    def load(self, items: Sequence[tuple[int, Any, int]]) -> None:
        launch(plan_load(self.views, items, self.base), to_host=False, device=self.device)

    def stage(self, saves: Sequence[tuple[int, Any]], buf: Any) -> dict[tuple[int, Any], int]:
        """``gather.stage_saves`` with one launch: gather into the staging buffer ``buf``."""
        items, offsets, need = stage_layout(self.views, saves)
        if need > int(buf.numel()):
            raise ValueError("the staging buffer is too small")
        launch(plan_save(self.views, items, int(buf.data_ptr())), to_host=True, device=self.device)
        return offsets


def selftest(device: Any) -> bool:  # pragma: no cover - needs a GPU
    """Copy a few blocks both ways through the kernel and compare with plain torch copies.
    False on any mismatch or error: the connector then does not use the kernel. It uses its own
    small pinned buffer, never the store's shared memory."""
    import torch

    try:
        need = 6 * 216
        host = torch.zeros(need, dtype=torch.int8, pin_memory=True)
        g = torch.Generator().manual_seed(7)
        pages = [64, 128, 24]
        views = []
        for p in pages:
            v = torch.randint(-128, 128, (16, p + 32), dtype=torch.int8, generator=g)
            v = v.to(device)[:, :p]
            views.append(v)
        total = sum(pages)
        kc = KernelCopier({0: views}, host)
        items = [(0, 3, 0), (0, 11, total), (0, (5, None, 7), 3 * total + 5 * 0)]
        kc.save(items)
        torch.cuda.synchronize(device)
        ok = True
        for _g, b, off in items:
            for k, sub in enumerate(b if isinstance(b, tuple) else (b,)):
                if sub is None:
                    continue
                want = torch.cat([v[sub].cpu() for v in views])
                got = host[off + k * total : off + (k + 1) * total].cpu()
                ok = ok and bool(torch.equal(want, got))
        # and back: load them into other blocks of a copy of the cache
        dst = [v.clone() for v in views]
        kc2 = KernelCopier({0: dst}, host)
        kc2.load([(0, 14, 0)])
        torch.cuda.synchronize(device)
        ok = ok and all(
            bool(torch.equal(d[14].cpu(), v[3].cpu())) for d, v in zip(dst, views, strict=True)
        )
        return ok
    except Exception as exc:
        log.warning("the copy kernel self-test failed: %r", exc)
        return False
