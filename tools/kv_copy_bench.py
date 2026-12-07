#!/usr/bin/env python3
"""Compare the connector's three copy paths: per block (the original), batched
(``lmw_kv.gather``, ``LMW_KV_COPY_BATCH=1``) and the one-launch Triton kernel
(``lmw_kv.kernel``, ``LMW_KV_COPY_KERNEL=1``).

Builds a fake KV cache (``--layers`` layers of ``--blocks`` pages of ``--page-kib``), then
times saving ``--step`` blocks (GPU -> pinned buffer) and loading them back (pinned buffer
-> GPU) with each path, and checks the bytes are identical to the original's. Use the GPU
of the engine host:

    python tools/kv_copy_bench.py --device cuda:0 --layers 48 --page-kib 64 --step 32

The cache bytes are random, so ``bf16``, ``fp16`` and ``fp8`` caches move the same way: the
copies are of bytes. With ``--device cpu`` (the default without CUDA) it checks the bytes of the
original and batched paths and, for the kernel, the work table (the Triton kernel itself is
skipped); the times say little there. The exit code is 1 when any path that ran differs.

Prints one JSON object. Nothing here touches the store daemon.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lmw_kv"))

import torch  # noqa: E402

from lmw_kv import gather, kernel  # noqa: E402


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _time(fn, dev: torch.device, reps: int) -> list[float]:
    out = []
    for _ in range(reps):
        _sync(dev)
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        out.append(time.perf_counter() - t0)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--page-kib", type=int, default=64, help="bytes of one block in one layer")
    ap.add_argument("--blocks", type=int, default=2048, help="blocks in the cache")
    ap.add_argument("--step", type=int, default=32, help="blocks moved per step")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-mb", type=int, default=32, help="LMW_KV_COPY_BATCH_MB")
    a = ap.parse_args()
    dev = torch.device(a.device)
    page = a.page_kib << 10
    views = [
        torch.randint(-128, 128, (a.blocks, page), dtype=torch.int8, device=dev)
        for _ in range(a.layers)
    ]
    total = page * a.layers
    ids = sorted(torch.randperm(a.blocks)[: a.step].tolist())
    pin = dev.type == "cuda"
    host = torch.zeros(a.step * total, dtype=torch.int8, pin_memory=pin)
    host2 = torch.zeros(a.step * total, dtype=torch.int8, pin_memory=pin)

    def save_old() -> None:
        off = 0
        for b in ids:
            for v in views:
                host[off : off + page].copy_(v[b], non_blocking=True)
                off += page

    def save_new() -> None:
        gather.gather_rows(views, ids, host2.view(a.step, total), max_bytes=a.max_mb << 20)

    def load_old() -> None:
        off = 0
        for b in ids:
            for v in views:
                v[b].copy_(host[off : off + page], non_blocking=True)
                off += page

    def load_new() -> None:
        gather.scatter_rows(
            views,
            [(b, host2[i * total : (i + 1) * total]) for i, b in enumerate(ids)],
            max_bytes=a.max_mb << 20,
        )

    use_kernel = kernel.available()
    host3 = torch.zeros(a.step * total, dtype=torch.int8, pin_memory=pin)
    items = [(0, b, i * total) for i, b in enumerate(ids)]
    kc = kernel.KernelCopier({0: views}, host3) if use_kernel else None

    def save_kernel() -> None:
        assert kc is not None
        kc.save(items)

    def load_kernel() -> None:
        assert kernel_dst is not None
        kernel_dst.load(items)

    save_old()
    save_new()
    if kc is not None:
        save_kernel()
    _sync(dev)
    same = bool(torch.equal(host, host2))
    same_kernel = bool(torch.equal(host, host3)) if kc is not None else None
    res: dict[str, object] = {
        "device": str(dev),
        "bytes_per_step": a.step * total,
        "kernel_available": use_kernel,
        "identical_save": same,
        "identical_save_kernel": same_kernel,
    }
    save_paths = [("save_old", save_old), ("save_new", save_new)]
    if kc is not None:
        save_paths.append(("save_kernel", save_kernel))
    for name, fn in save_paths:
        t = _time(fn, dev, a.reps)
        res[name + "_ms_median"] = round(statistics.median(t) * 1e3, 3)
    if kc is None:  # no GPU or no Triton: the table the kernel would run, checked on the host
        t_host = torch.zeros(a.step * total, dtype=torch.int8)
        tab = kernel.plan_save({0: [v.cpu() for v in views]}, items, int(t_host.data_ptr()))
        res["kernel_table_entries"] = tab.n
        res["kernel_table_word_bytes"] = tab.word
    # load: the same host bytes into two caches, compare them
    before = [v.clone() for v in views]
    load_old()
    _sync(dev)
    after_old = [v.clone() for v in views]
    for v, b in zip(views, before, strict=True):
        v.copy_(b)
    load_new()
    _sync(dev)
    res["identical_load"] = all(torch.equal(v, o) for v, o in zip(views, after_old, strict=True))
    load_paths = [("load_old", load_old), ("load_new", load_new)]
    kernel_dst = None
    if use_kernel:
        for v, b in zip(views, before, strict=True):
            v.copy_(b)
        kernel_dst = kernel.KernelCopier({0: views}, host2)
        load_kernel()
        _sync(dev)
        res["identical_load_kernel"] = all(
            torch.equal(v, o) for v, o in zip(views, after_old, strict=True)
        )
        load_paths.append(("load_kernel", load_kernel))
    for name, fn in load_paths:
        t = _time(fn, dev, a.reps)
        res[name + "_ms_median"] = round(statistics.median(t) * 1e3, 3)
    res["copy_calls_old"] = a.step * a.layers
    res["torch_calls_new"] = {
        "save": a.layers * 2 + 1 + 2,
        "load": a.step + a.layers,
    }
    res["kernel_launches"] = 1 if use_kernel else None
    print(json.dumps(res, indent=2))
    ok = res["identical_save"] and res["identical_load"]
    ok = ok and res["identical_save_kernel"] is not False
    ok = ok and res.get("identical_load_kernel", True) is not False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
