"""The Triton copy kernel against the per-block copies, on a real GPU. Skipped without CUDA and
Triton (always on a Mac). Run on the engine host:

    python -m pytest tests/unit/lmw_kv/test_kernel_gpu.py -q -n0
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from lmw_kv import gather, kernel  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

NB = 64
DTYPES = [torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.int8]


def _cache(dtype: Any, pages: list[int], pad: int, seed: int) -> list[Any]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for page in pages:
        stride = page + pad
        raw = torch.randint(0, 256, (NB * stride,), dtype=torch.uint8, generator=g).cuda()
        store = raw.view(torch.int8)
        out.append(
            torch.tensor([], dtype=torch.int8, device="cuda").set_(
                store.untyped_storage(), 0, (NB, page), (stride, 1)
            )
        )
    return out


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("pages", [[64], [4096, 8192, 1536], [96] * 12, [100, 36]])
def test_one_launch_saves_the_same_bytes_as_the_per_block_path(
    dtype: Any, pages: list[int]
) -> None:
    views = {0: _cache(dtype, pages, 32, 1), 1: _cache(dtype, pages[:1], 16, 2)}
    total = {g: gather.row_bytes(v) for g, v in views.items()}
    items: list[tuple[int, Any, int]] = []
    off = 0
    for gid, bid in [(0, 3), (1, 17), (0, 0), (0, (5, None, 7)), (1, (9, 10)), (0, 63)]:
        items.append((gid, bid, off))
        off += (len(bid) if isinstance(bid, tuple) else 1) * total[gid] + 16
    want = torch.full((off,), 0x55, dtype=torch.int8, pin_memory=True)
    for gid, bid, o in items:
        gather.copy_block_to_host(views[gid], bid, want, o)
    torch.cuda.synchronize()
    got = torch.full((off,), 0x55, dtype=torch.int8, pin_memory=True)
    kernel.KernelCopier(views, got).save(items)
    torch.cuda.synchronize()
    assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
def test_one_launch_loads_the_same_bytes_as_the_per_block_path(dtype: Any) -> None:
    pages = [4096, 8192, 1536]
    total = sum(pages)
    host = torch.randint(-128, 128, (30 * total,), dtype=torch.int8).pin_memory()
    items = [(0, 4, 7 * total), (0, 19, 0), (0, (1, None, 2), 21 * total)]
    a, b = _cache(dtype, pages, 32, 5), _cache(dtype, pages, 32, 5)
    for _g, bid, o in items:
        for k, sub in enumerate(bid if isinstance(bid, tuple) else (bid,)):
            if sub is None:
                continue
            col = 0
            for v in a:
                n = int(v.shape[1])
                v[sub].copy_(host[o + k * total + col : o + k * total + col + n])
                col += n
    kernel.KernelCopier({0: b}, host).load(items)
    torch.cuda.synchronize()
    for va, vb in zip(a, b, strict=True):
        assert torch.equal(va, vb)


def test_the_self_test_passes_here() -> None:
    assert kernel.selftest(torch.device("cuda")) is True


def test_stage_matches_gather_stage_saves() -> None:
    views = {0: _cache(torch.bfloat16, [4096, 2048], 32, 3)}
    saves: list[tuple[int, Any]] = [(0, 4), (0, 30), (0, 4), (0, 11)]
    size = 1 << 20
    ref = torch.zeros(size, dtype=torch.int8, device="cuda")
    want = gather.stage_saves(views, saves, ref)
    got = torch.zeros(size, dtype=torch.int8, device="cuda")
    offs = kernel.KernelCopier(views, torch.zeros(8, dtype=torch.int8, pin_memory=True)).stage(
        saves, got
    )
    torch.cuda.synchronize()
    assert offs == want and torch.equal(got, ref)
