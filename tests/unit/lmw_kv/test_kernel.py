"""The copy kernel's work tables (``lmw_kv.kernel``), replayed on the CPU.

The Triton kernel needs a GPU (``test_kernel_gpu.py``). What decides whether the bytes are right
is the table the host builds: which address moves to which, how many bytes. Here a table is
replayed with ``memmove`` exactly as the kernel would (word by word or byte by byte), and the
result is compared with the per-block path, for bf16, fp16 and fp8 caches, strided pages and
packed small blocks.
"""

from __future__ import annotations

import ctypes
from typing import Any

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from lmw_kv import gather, kernel  # noqa: E402

NB = 24


def _cache(dtype: Any, pages: list[int], pad: int, seed: int) -> list[Any]:
    """Per-layer ``(NB, page)`` int8 views over a cache of ``dtype``, with a row stride wider than
    the page (as the connector's views are). ``pages`` are in bytes."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for page in pages:
        stride = page + pad
        raw = torch.randint(0, 256, (NB * stride,), dtype=torch.uint8, generator=g)
        store = raw.view(torch.int8)
        if dtype is not torch.int8:  # the cache is bf16 / fp16 / fp8: the bytes are what they are
            width = torch.empty(0, dtype=dtype).element_size()
            typed = store[: (NB * stride) // width * width].view(dtype)
            store = typed.view(torch.int8)
        out.append(
            torch.tensor([], dtype=torch.int8).set_(
                store.untyped_storage(), 0, (NB, page), (stride, 1)
            )
        )
    return out


def _replay(table: kernel.Table, to_host: bool) -> None:
    """What ``_copy_rows`` does: per entry, ``size`` bytes, in words of ``table.word``."""
    for e in range(table.n):
        gpu, host, size = (int(table.addrs[r][e]) for r in range(3))
        assert size % table.word == 0 or table.word == 1
        src, dst = (gpu, host) if to_host else (host, gpu)
        ctypes.memmove(dst, src, size)


DTYPES = [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.int8]
PAGES = [[64], [64, 128, 24], [16] * 6]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("pages", PAGES, ids=["1", "3", "6"])
@pytest.mark.parametrize("pad", [0, 32, 7])
def test_a_replayed_save_table_equals_the_per_block_copies(
    dtype: Any, pages: list[int], pad: int
) -> None:
    views = {0: _cache(dtype, pages, pad, 1), 1: _cache(dtype, pages[:1] * 2, pad, 2)}
    total = {g: gather.row_bytes(v) for g, v in views.items()}
    items: list[tuple[int, Any, int]] = []
    off = 0
    for gid, bid in [(0, 3), (1, 17), (0, 0), (0, (5, None, 7)), (1, (9, 10)), (0, 23)]:
        items.append((gid, bid, off))
        off += (len(bid) if isinstance(bid, tuple) else 1) * total[gid] + 8
    want = torch.full((off + 64,), 0x55, dtype=torch.int8)
    for gid, bid, o in items:
        gather.copy_block_to_host(views[gid], bid, want, o)
    got = torch.full((off + 64,), 0x55, dtype=torch.int8)
    table = kernel.plan_save(views, items, int(got.data_ptr()))
    _replay(table, to_host=True)
    # a null sub-block's bytes are never written by either path
    assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_a_replayed_load_table_equals_the_per_block_scatter(dtype: Any) -> None:
    pages = [64, 128, 24]
    total = sum(pages)
    host = torch.randint(-128, 128, (40 * total,), dtype=torch.int8)
    items = [(0, 4, 7 * total), (0, 19, 0), (0, (1, None, 2), 21 * total)]
    a, b = _cache(dtype, pages, 32, 5), _cache(dtype, pages, 32, 5)
    for _gid, bid, o in items:
        for k, sub in enumerate(bid if isinstance(bid, tuple) else (bid,)):
            if sub is None:
                continue
            col = 0
            for v in a:
                n = int(v.shape[1])
                v[sub].copy_(host[o + k * total + col : o + k * total + col + n])
                col += n
    table = kernel.plan_load({0: b}, items, int(host.data_ptr()))
    _replay(table, to_host=False)
    for va, vb in zip(a, b, strict=True):
        assert bytes(va.untyped_storage()) == bytes(vb.untyped_storage())  # the padding too


def test_word_size_is_eight_only_when_everything_is_aligned() -> None:
    views = {0: _cache(torch.int8, [64, 24], 32, 1)}
    t = kernel.plan_save(views, [(0, 3, 0)], 1 << 20)
    assert t.word == 8
    t = kernel.plan_save(views, [(0, 3, 4)], 1 << 20)  # a slot not 8-byte aligned
    assert t.word == 1
    views = {0: _cache(torch.int8, [64, 21], 32, 1)}  # a page that is not a multiple of 8
    assert kernel.plan_save(views, [(0, 3, 0)], 1 << 20).word == 1
    assert kernel.Table(np.zeros((3, 0), dtype=np.int64)).word == 8


def test_a_step_is_one_table_of_blocks_times_layers_and_null_blocks_make_none() -> None:
    views = {0: _cache(torch.int8, [64] * 5, 0, 1)}
    t = kernel.plan_save(views, [(0, 1, 0), (0, 2, 320), (0, (3, None), 640)], 0)
    assert t.n == 5 * 3 and t.max_bytes == 64
    empty = kernel.plan_save(views, [(0, None, 0), (0, (None, None), 8)], 0)
    assert empty.n == 0


def test_the_staging_layout_is_the_one_stage_saves_makes() -> None:
    views = {0: _cache(torch.int8, [48, 80], 16, 4), 1: _cache(torch.int8, [128] * 2, 0, 5)}
    saves: list[tuple[int, Any]] = [(0, 4), (1, 9), (0, 20), (1, (5, 6)), (0, 4), (1, 9)]
    size = 1 << 14
    ref = torch.zeros(size, dtype=torch.int8)
    want = gather.stage_saves(views, saves, ref)
    items, offsets, need = kernel.stage_layout(views, saves)
    assert offsets == want
    got = torch.zeros(size, dtype=torch.int8)
    _replay(kernel.plan_save(views, items, int(got.data_ptr())), to_host=True)
    for (gid, bid), o in want.items():
        n = (len(bid) if isinstance(bid, tuple) else 1) * gather.row_bytes(views[gid])
        assert torch.equal(got[o : o + n], ref[o : o + n])
    assert need == max(o + (len(b) if isinstance(b, tuple) else 1) * gather.row_bytes(views[g])
                       for (g, b), o in want.items())  # fmt: skip


def test_the_kernel_is_not_available_without_triton_or_a_gpu_and_the_module_still_imports() -> None:
    if not torch.cuda.is_available():
        assert kernel.available() is False
