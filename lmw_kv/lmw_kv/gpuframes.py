"""Compress a step's KV blocks on the GPU before they cross to host memory, and expand them
after they come back (the engine side of ``slotframe``; the codec is a ``devcodec`` plug-in).

Save, per step (``FrameEngine.stage`` then ``FrameEngine.compress``):

1. ``stage`` (the engine's thread, on the save stream): the Triton copy kernel gathers the
   step's blocks into a preallocated *device* scratch tensor, each block at an aligned
   offset, with the same work table the host path uses (the kernel only sees addresses).
2. ``compress`` (the save thread): the codec compresses every block of the step in one batch
   on its own stream, waiting on an event recorded after the gather; only the compressed
   bytes are copied to host. The device scratch is returned to its pool afterwards.
3. ``write`` (called per block once the daemon has given it a slot): header, then the stored
   bytes, into the mapped RAM file. A block the codec did not shrink, or any block after a
   device failure, is copied raw from the scratch under a raw header.

Load (``FrameEngine.expand``): the stored bytes of every compressed block of a window are
copied to the device, decoded in one batch, and scattered into the GPU pages with the
kernel, or with torch ops when the kernel is off. Any failure raises, which fails the load
job (vLLM recomputes the request): never a wrong block.

Everything here fails open towards raw slots on the save side and towards recompute on the
load side. Three device failures in a row switch compression off for the life of the engine.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from lmw_kv import devcodec, slotframe
from lmw_kv import gather as _gather

log = logging.getLogger("lmw_kv.gpuframes")

HDR = slotframe.HEADER_LEN
BREAKER_FAILURES = 3


_ROWB: dict[int, tuple[Sequence[torch.Tensor], int]] = {}


def row_bytes(views: Sequence[torch.Tensor]) -> int:
    """``gather.row_bytes`` remembered per list of views (a step asks for it per block, and a
    model has up to a hundred layers per list)."""
    hit = _ROWB.get(id(views))
    if hit is not None and hit[0] is views:
        return hit[1]
    n = _gather.row_bytes(views)
    _ROWB[id(views)] = (views, n)
    return n


def _up(n: int, a: int) -> int:
    return (n + a - 1) // a * a


@dataclass
class Layout:
    """Where a step's blocks sit in one scratch tensor."""

    items: list[tuple[int, Any, int]]  # (gid, block id, offset): the kernel's work items
    where: dict[tuple[int, Any], int]  # (gid, block id) -> index in ``offsets``/``sizes``
    offsets: list[int]
    sizes: list[int]
    need: int


def layout(
    views_by_gid: Mapping[int, Sequence[torch.Tensor]],
    saves: Sequence[tuple[int, Any]],
    align: int,
) -> Layout:
    """Each distinct ``(gid, block id)`` once, in order of first appearance, at an offset
    that is a multiple of ``align``; a block's size is its sub-blocks' rows together."""
    items: list[tuple[int, Any, int]] = []
    where: dict[tuple[int, Any], int] = {}
    offsets: list[int] = []
    sizes: list[int] = []
    pos = 0
    for gid, block_id in saves:
        key = (gid, block_id)
        if key in where:
            continue
        total = row_bytes(views_by_gid[gid])
        n = (len(block_id) if isinstance(block_id, tuple) else 1) * total
        where[key] = len(offsets)
        items.append((gid, block_id, pos))
        offsets.append(pos)
        sizes.append(n)
        pos += _up(n, align)
    return Layout(items, where, offsets, sizes, pos)


def fit_prefix(
    views_by_gid: Mapping[int, Sequence[torch.Tensor]],
    saves: Sequence[tuple[int, Any]],
    align: int,
    cap: int,
    max_items: int,
) -> int:
    """How many of the first ``saves`` fit one scratch tensor of ``cap`` bytes holding at most
    ``max_items`` blocks (a block listed twice counts once). 0 when the first does not."""
    seen: set[tuple[int, Any]] = set()
    pos = 0
    for k, (gid, block_id) in enumerate(saves):
        if (gid, block_id) in seen:
            continue
        n = (len(block_id) if isinstance(block_id, tuple) else 1) * row_bytes(views_by_gid[gid])
        if pos + _up(n, align) > cap or len(seen) >= max_items:
            return k
        seen.add((gid, block_id))
        pos += _up(n, align)
    return len(saves)


class FrameEngine:
    """The connector's handle on the device codec for one engine process."""

    def __init__(
        self,
        codec: devcodec.DeviceCodec,
        transform: int,
        device: Any,
        *,
        scratch_bytes: int,
        scratch_count: int = 2,
        on_scratch: Any = None,
    ) -> None:
        self.codec = codec
        self.transform = transform
        self.device = device
        self.scratch_bytes = scratch_bytes
        self.pool: queue.Queue[torch.Tensor] = queue.Queue()
        for _ in range(scratch_count):
            self.pool.put(torch.empty(scratch_bytes, dtype=torch.uint8, device=device))
        self._lock = threading.Lock()
        self._fail_run = 0
        self.enabled = True
        #: why the blocks of the last ``compress`` that came back None are raw
        self.last_reason = slotframe.REASON_BY_NAME["not_shrunk"]
        #: raw blocks by the reason, as the engine saw it; groups by id (what stayed raw)
        self.raw_reasons: dict[str, int] = {}
        self.by_group: dict[int, dict[str, int]] = {}
        self._leased = False
        self._d2h = False
        #: group id -> registered slot bytes, set when RAM packing is on: a frame longer than
        #: its slot must never be written (it would overwrite the next slot)
        self.slot_cap: dict[int, int] = {}
        self.counts = {
            "saved_compressed": 0,
            "saved_raw": 0,
            "raw_bytes": 0,
            "stored_bytes": 0,
            "encode_failures": 0,
            "partial_steps": 0,
            "pack_skipped": 0,
            "loaded_compressed": 0,
            "loaded_raw": 0,
            "decode_failures": 0,
        }

    # ---- save ------------------------------------------------------------------------

    def fits(self, lay: Layout) -> bool:
        return (
            self.enabled
            and 0 < lay.need <= self.scratch_bytes
            and len(lay.offsets) <= int(getattr(self.codec, "max_items", 1 << 30))
        )

    def take(self, timeout: float) -> torch.Tensor | None:
        try:
            return self.pool.get(timeout=timeout)
        except queue.Empty:
            return None

    def give(self, scratch: torch.Tensor) -> None:
        self.pool.put(scratch)

    def compress(
        self, scratch: torch.Tensor, lay: Layout, after: Any
    ) -> list[tuple[bytes, ...] | None]:
        """Stored parts of every block of ``lay`` (None: keep it raw). Never raises: a device
        failure is counted and every block stays raw. Blocks until the device work is done."""
        none: list[tuple[bytes, ...] | None] = [None] * len(lay.offsets)
        if not self.enabled:
            self.last_reason = slotframe.REASON_BY_NAME["codec_off"]
            return none
        try:
            parts = self.codec.encode(scratch, lay.offsets, lay.sizes, after)
            if len(parts) != len(lay.offsets):
                raise ValueError("the codec answered for a different number of blocks")
        except Exception as exc:  # noqa: BLE001 -- raw slots, never a lost step
            with self._lock:
                self.counts["encode_failures"] += 1
                self._fail_run += 1
                if self._fail_run >= BREAKER_FAILURES and self.enabled:
                    self.enabled = False
                    log.warning(
                        "LM Warden KV: GPU compression failed %d times in a row (%r); "
                        "storing raw blocks from now on",
                        BREAKER_FAILURES,
                        exc,
                    )
                else:
                    log.warning("LM Warden KV: GPU compression failed (%r); this step is raw", exc)
            self.last_reason = slotframe.REASON_BY_NAME["encode_error"]
            try:
                rel = getattr(self.codec, "release", None)
                if callable(rel):
                    rel()  # a failure after the device call must not keep the buffers
            except Exception:  # noqa: BLE001
                pass
            # the device may still be working on the scratch: wait before it is reused
            try:
                torch.cuda.synchronize(self.device)
            except Exception:  # noqa: BLE001
                pass
            return none
        with self._lock:
            self._fail_run = 0
            self._leased = callable(getattr(self.codec, "release", None))
        out: list[tuple[bytes, ...] | None] = []
        for p, n in zip(parts, lay.sizes, strict=True):
            out.append(p if p is not None and sum(len(x) for x in p) < n else None)
        self.last_reason = slotframe.REASON_BY_NAME[
            "ineligible" if getattr(self.codec, "last_ineligible", False) else "not_shrunk"
        ]
        return out

    def sync(self) -> None:
        """Wait for the device-to-host copies ``write`` started (the connector calls it after the
        last write of a step, before the commit). A no-op when there are none."""
        if self._d2h:
            self._d2h = False
            _wait(torch.cuda.current_stream())

    def finish(self) -> None:
        """Let the codec go of the buffers ``compress``'s parts point into: call it once every
        block of the step is written (or the step is given up), whatever happened."""
        with self._lock:
            leased, self._leased = self._leased, False
        if leased:
            self.codec.release()  # type: ignore[attr-defined]

    def write(
        self,
        host: torch.Tensor,
        slot_off: int,
        block: int,
        lay: Layout,
        scratch: torch.Tensor,
        parts: Sequence[tuple[bytes, ...] | None],
        gid: int = -1,
    ) -> None:
        """Put block ``block`` of the step into its slot: compressed when the codec shrank it,
        else raw from the device scratch (a blocking copy; the codec is idle by now)."""
        n = lay.sizes[block]
        p = parts[block]
        cap = self.slot_cap.get(gid)
        if cap is not None and HDR + (n if p is None else sum(len(x) for x in p)) > cap:
            raise ValueError("a frame does not fit its packed slot")
        if p is None:
            put_header(host, slot_off, slotframe.raw_header(n, self.last_reason))
            o = lay.offsets[block]
            host[slot_off + HDR : slot_off + HDR + n].copy_(scratch[o : o + n].view(torch.int8))
            with self._lock:
                self.counts["saved_raw"] += 1
                why = slotframe.REASONS.get(self.last_reason, "unknown")
                self.raw_reasons[why] = self.raw_reasons.get(why, 0) + 1
                self._group(gid, n, n, False)
            return
        stored = sum(len(x) for x in p)
        head = slotframe.pack(self.codec.codec_id, self.transform, n, stored, len(p[0]))
        at = slot_off
        put_header(host, at, head)
        at += HDR
        hn = host.numpy()
        for x in p:
            if isinstance(x, torch.Tensor) and x.is_cuda:
                # straight from the codec's device buffer into the mapped slot (a DMA into
                # registered memory; ``sync`` waits for them all before the step is committed)
                host[at : at + len(x)].copy_(x.view(torch.int8), non_blocking=True)
                self._d2h = True
            elif isinstance(x, torch.Tensor):
                host[at : at + len(x)].copy_(x.view(torch.int8))
            else:
                hn[at : at + len(x)] = np.frombuffer(x, dtype=np.int8)
            at += len(x)
        with self._lock:
            self.counts["saved_compressed"] += 1
            self.counts["raw_bytes"] += n
            self.counts["stored_bytes"] += stored
            self._group(gid, n, stored, True)

    def fitting(
        self, saves: Sequence[Any], lay: Layout, parts: Sequence[tuple[Any, ...] | None]
    ) -> list[Any]:
        """The ``saves`` whose compressed frame fits its slot (RAM packing); the rest are
        counted and left out."""
        keep = []
        for sv in saves:
            idx = lay.where.get((sv.gid, sv.block_id))
            p = parts[idx] if idx is not None else None
            cap = self.slot_cap.get(sv.gid)
            if p is not None and (cap is None or HDR + sum(len(x) for x in p) <= cap):
                keep.append(sv)
        with self._lock:
            self.counts["pack_skipped"] += len(saves) - len(keep)
        return keep

    def _group(self, gid: int, raw: int, stored: int, compressed: bool) -> None:
        row = self.by_group.setdefault(
            gid, {"blocks": 0, "compressed": 0, "raw_bytes": 0, "stored_bytes": 0}
        )
        row["blocks"] += 1
        row["compressed"] += compressed
        row["raw_bytes"] += raw
        row["stored_bytes"] += stored

    # ---- load ------------------------------------------------------------------------

    def expand(
        self,
        pending: Sequence[tuple[int, Any, int, slotframe.SlotFrame]],
        views_by_gid: Mapping[int, Sequence[torch.Tensor]],
        host: torch.Tensor,
        kernel_copier: Any,
        stream: Any,
        max_bytes: int,
    ) -> None:
        """Decode ``(gid, block id, slot offset, header)`` of compressed blocks and scatter
        them into the GPU pages, in batches no bigger than the codec's scratch. Raises."""
        i = 0
        cap = min(max_bytes, self.codec.batch_bytes)
        al = self.codec.align
        while i < len(pending):
            j, used = i, 0
            while j < len(pending):
                need = _up(pending[j][3].raw_len, al)
                if j > i and used + need > cap:
                    break
                used += need
                j += 1
            chunk = pending[i:j]
            i = j
            bodies = [host[off + HDR : off + HDR + fr.stored_len] for _g, _b, off, fr in chunk]
            try:
                out, offs = self.codec.decode(
                    bodies, [fr.aux for *_x, fr in chunk], [fr.raw_len for *_x, fr in chunk]
                )
            except Exception:
                with self._lock:
                    self.counts["decode_failures"] += 1
                raise
            self._scatter(chunk, offs, out, views_by_gid, kernel_copier)
            _wait(stream)  # the next batch reuses ``out``
            with self._lock:
                self.counts["loaded_compressed"] += len(chunk)

    @staticmethod
    def _scatter(
        chunk: Sequence[tuple[int, Any, int, slotframe.SlotFrame]],
        offs: Sequence[int],
        out: torch.Tensor,
        views_by_gid: Mapping[int, Sequence[torch.Tensor]],
        kc: Any,
    ) -> None:
        for gid, block_id, _off, fr in chunk:
            total = row_bytes(views_by_gid[gid])
            want = (len(block_id) if isinstance(block_id, tuple) else 1) * total
            if fr.raw_len != want:
                raise ValueError("a frame's raw length is not the block's size")
        if kc is not None:
            from lmw_kv import kernel

            table = kernel.plan_load(
                views_by_gid,
                [(g, b, o) for (g, b, _off, _fr), o in zip(chunk, offs, strict=True)],
                int(out.data_ptr()),
            )
            kernel.launch(table, to_host=False, device=out.device)
            return
        by_gid: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for (gid, block_id, _off, _fr), o in zip(chunk, offs, strict=True):
            total = row_bytes(views_by_gid[gid])
            for k, bid in enumerate(block_id if isinstance(block_id, tuple) else (block_id,)):
                if bid is not None:
                    row = out[o + k * total : o + (k + 1) * total].view(torch.int8)
                    by_gid.setdefault(gid, []).append((bid, row))
        for gid, rows in by_gid.items():
            _gather.scatter_rows(views_by_gid[gid], rows)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self.counts,
                "enabled": self.enabled,
                "raw_reasons": dict(self.raw_reasons),
                "by_group": {g: dict(v) for g, v in self.by_group.items()},
                "codec": self.codec.stats(),
            }


def put_header(host: torch.Tensor, off: int, head: bytes) -> None:
    host.numpy()[off : off + HDR] = np.frombuffer(head, dtype=np.int8)


def frame_of(
    host: torch.Tensor,
    off: int,
    slot_len: int,
    raw_len: int,
    codec: devcodec.DeviceCodec | None,
    transform: int,
) -> slotframe.SlotFrame:
    """The header of the slot at ``off`` of the mapped file, checked against what this
    process can read; raises ValueError otherwise (the load fails and vLLM recomputes).

    A raw frame must hold exactly ``raw_len`` bytes; a compressed one must be of this
    process's codec and transform (a process without the codec cannot read it)."""
    fr = slotframe.parse(host[off : off + HDR].numpy().tobytes(), slot_len)
    if fr is None:
        raise ValueError("the slot has no valid frame header")
    if fr.raw_len != raw_len:
        raise ValueError(f"the frame holds {fr.raw_len} bytes, the block is {raw_len}")
    if fr.codec != slotframe.CODEC_RAW and (
        codec is None or fr.codec != codec.codec_id or fr.transform != transform
    ):
        raise ValueError(f"the slot holds codec {fr.codec}/{fr.transform}, not readable here")
    return fr


def _wait(stream: Any) -> None:
    """``stream.synchronize()`` that sleeps instead of spinning (see ``connector.wait_stream``)."""
    ev = torch.cuda.Event(blocking=True)
    ev.record(stream)
    ev.synchronize()
