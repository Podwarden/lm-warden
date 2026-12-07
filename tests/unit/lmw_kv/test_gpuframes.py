"""The engine side of GPU compression (``lmw_kv.gpuframes``) with a stand-in codec on CPU tensors:
the layout, the slot writes, the raw fallbacks, the breaker, and a byte-identical round trip into
the cache pages. The real codec is tested by the paid package, where a GPU is."""

from __future__ import annotations

import zlib
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from lmw_kv import gpuframes, slotframe  # noqa: E402

H = slotframe.HEADER_LEN
ALIGN = 64
CODEC_ID = 77


class Zlib:
    """High bytes through zlib, low bytes as they are: the shape of the real codec."""

    name = "fake"
    codec_id = CODEC_ID
    align = ALIGN
    batch_bytes = 1 << 20

    def __init__(self) -> None:
        self.fail = False
        self.calls = 0
        self.out = torch.zeros(1 << 20, dtype=torch.uint8)

    def encode(self, scratch: Any, offsets: list[int], sizes: list[int], after: Any) -> list[Any]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("device on fire")
        res = []
        for o, n in zip(offsets, sizes, strict=True):
            raw = scratch[o : o + n].numpy().tobytes()
            res.append((zlib.compress(raw[1::2], 1), raw[0::2]))
        return res

    def decode(self, bodies: list[Any], auxs: list[int], sizes: list[int]) -> tuple[Any, list[int]]:
        offs, pos = [], 0
        for b, a, n in zip(bodies, auxs, sizes, strict=True):
            raw = b.numpy().tobytes()
            hi = zlib.decompress(raw[:a])
            assert len(hi) == n // 2
            block = bytearray(n)
            block[0::2], block[1::2] = raw[a:], hi
            self.out[pos : pos + n] = torch.frombuffer(block, dtype=torch.uint8)
            offs.append(pos)
            pos += gpuframes._up(n, ALIGN)
        return self.out, offs

    def transform_for(self, kv_dtype: str) -> int | None:
        return 1

    def stats(self) -> dict[str, Any]:
        return {"calls": self.calls}


class Stream:
    def synchronize(self) -> None:
        pass


def _views(n_blocks: int = 8, pages: tuple[int, ...] = (512, 256), seed: int = 1) -> list[Any]:
    g = torch.Generator().manual_seed(seed)
    views = []
    for p in pages:
        v = torch.randint(-128, 128, (n_blocks, p), dtype=torch.int8, generator=g)
        v[:, 1::2] = 60  # bf16-like: the high bytes barely vary, so they compress
        views.append(v)
    return views


def _engine(codec: Zlib | None = None, scratch: int = 1 << 18) -> gpuframes.FrameEngine:
    return gpuframes.FrameEngine(codec or Zlib(), 1, "cpu", scratch_bytes=scratch)


def _stage(views: dict[int, list[Any]], lay: gpuframes.Layout, scratch: Any) -> None:
    scratch.zero_()
    for gid, block_id, off in lay.items:
        total = gpuframes._gather.row_bytes(views[gid])
        for k, b in enumerate(block_id if isinstance(block_id, tuple) else (block_id,)):
            if b is None:
                continue
            row = torch.cat([v[b] for v in views[gid]])
            scratch[off + k * total : off + (k + 1) * total] = row.view(torch.uint8)


def _slot_size(lay: gpuframes.Layout, i: int) -> int:
    return H + lay.sizes[i]


def test_layout_aligns_blocks_dedups_and_sizes_packed_blocks() -> None:
    v = {0: _views(), 1: _views(pages=(128,))}
    saves = [(0, 1), (0, (2, None)), (1, 3), (0, 1), (1, (4, 5))]
    lay = gpuframes.layout(v, saves, ALIGN)
    assert len(lay.offsets) == 4  # block (0, 1) once
    assert lay.sizes == [768, 1536, 128, 256]
    assert all(o % ALIGN == 0 for o in lay.offsets)
    assert lay.offsets == [0, 768, 2304, 2432] and lay.need == 2432 + 256
    assert lay.where[(0, (2, None))] == 1


def test_compressed_blocks_round_trip_byte_for_byte_through_a_slot() -> None:
    views = {0: _views(), 1: _views(pages=(128,), seed=2)}
    eng = _engine()
    saves = [(0, 1), (0, (2, None)), (1, 3), (1, (4, 5))]
    lay = gpuframes.layout(views, saves, ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    parts = eng.compress(scratch, lay, None)
    assert all(p is not None for p in parts)  # the high bytes are constant: it shrank
    host = torch.zeros(8 * 4096, dtype=torch.int8)
    slots = {}
    for i, (gid, block_id, _o) in enumerate(lay.items):
        slots[(gid, block_id)] = i * 4096
        eng.write(host, i * 4096, i, lay, scratch, parts)
    eng.give(scratch)
    st = eng.stats()
    assert st["saved_compressed"] == 4 and st["stored_bytes"] < st["raw_bytes"]
    # load into fresh pages, as the loader does
    dst = {0: [torch.zeros_like(v) for v in views[0]], 1: [torch.zeros_like(v) for v in views[1]]}
    pending = []
    for i, (gid, block_id, _o) in enumerate(lay.items):
        fr = gpuframes.frame_of(host, i * 4096, 4096, lay.sizes[i], eng.codec, 1)
        assert fr.codec == CODEC_ID
        pending.append((gid, block_id, i * 4096, fr))
    # the destination blocks are the same ids: scatter into zeroed copies of the cache
    eng.expand(pending, dst, host, None, Stream(), 1 << 20)
    for gid, block_id in ((0, 1), (0, 2), (1, 3), (1, 4), (1, 5)):
        for v, d in zip(views[gid], dst[gid], strict=True):
            assert torch.equal(v[block_id], d[block_id])
    assert not dst[0][0][0].any()  # a block that was not saved stays untouched
    assert eng.stats()["loaded_compressed"] == 4


def test_an_incompressible_block_is_stored_raw_and_loads_as_a_raw_frame() -> None:
    views = {0: _views()}
    views[0][0].copy_(torch.randint(-128, 128, views[0][0].shape, dtype=torch.int8))
    eng = _engine()
    lay = gpuframes.layout(views, [(0, 0)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    parts = [None]  # as if the codec had not shrunk it
    host = torch.zeros(4096, dtype=torch.int8)
    eng.write(host, 0, 0, lay, scratch, parts)
    fr = gpuframes.frame_of(host, 0, 4096, lay.sizes[0], eng.codec, 1)
    assert fr.codec == slotframe.CODEC_RAW and fr.raw_len == lay.sizes[0]
    want = torch.cat([v[0] for v in views[0]])
    assert torch.equal(host[H : H + lay.sizes[0]], want)
    assert eng.stats()["saved_raw"] == 1


def test_a_codec_failure_stores_the_step_raw_and_three_in_a_row_stop_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    codec = Zlib()
    eng = _engine(codec)
    views = {0: _views()}
    lay = gpuframes.layout(views, [(0, 0), (0, 1)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    codec.fail = True
    for n in range(3):
        parts = eng.compress(scratch, lay, None)
        assert parts == [None, None]  # raw, never a lost step
        assert eng.enabled is (n < 2)
    assert "storing raw blocks from now on" in caplog.text
    calls = codec.calls
    assert eng.compress(scratch, lay, None) == [None, None] and codec.calls == calls  # not asked
    assert not eng.fits(lay)  # and the connector stops gathering into scratch
    assert eng.stats()["encode_failures"] == 3


def test_a_success_resets_the_failure_run() -> None:
    codec = Zlib()
    eng = _engine(codec)
    views = {0: _views()}
    lay = gpuframes.layout(views, [(0, 0)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    for _ in range(2):
        codec.fail = True
        eng.compress(scratch, lay, None)
        codec.fail = False
        assert eng.compress(scratch, lay, None)[0] is not None
    assert eng.enabled


def test_a_step_that_does_not_fit_or_has_no_scratch_is_not_taken() -> None:
    eng = _engine(scratch=1024)
    views = {0: _views()}
    assert not eng.fits(gpuframes.layout(views, [(0, 0), (0, 1)], ALIGN))
    eng = _engine()
    a, b = eng.take(0.0), eng.take(0.0)
    assert a is not None and b is not None and eng.take(0.0) is None  # pool of two
    eng.give(a)
    assert eng.take(0.0) is not None


def test_a_frame_this_process_cannot_read_is_an_error_not_garbage() -> None:
    codec = Zlib()
    host = torch.zeros(4096, dtype=torch.int8)

    def put(head: bytes) -> None:
        gpuframes.put_header(host, 0, head)

    put(slotframe.pack(CODEC_ID, 1, 768, 100, 40))
    assert gpuframes.frame_of(host, 0, 4096, 768, codec, 1).aux == 40
    with pytest.raises(ValueError, match="not readable here"):
        gpuframes.frame_of(host, 0, 4096, 768, None, 1)  # no codec in this process
    with pytest.raises(ValueError, match="not readable here"):
        put(slotframe.pack(CODEC_ID + 1, 1, 768, 100, 40))  # another codec
        gpuframes.frame_of(host, 0, 4096, 768, codec, 1)
    with pytest.raises(ValueError, match="not readable here"):
        put(slotframe.pack(CODEC_ID, 2, 768, 100, 40))  # another transform
        gpuframes.frame_of(host, 0, 4096, 768, codec, 1)
    with pytest.raises(ValueError, match="valid frame header"):
        host.zero_()
        gpuframes.frame_of(host, 0, 4096, 768, codec, 1)
    with pytest.raises(ValueError, match="bytes, the block is"):
        put(slotframe.raw_header(512))
        gpuframes.frame_of(host, 0, 4096, 768, codec, 1)
    with pytest.raises(ValueError, match="valid frame header"):
        put(slotframe.pack(CODEC_ID, 1, 768, 9999, 40))  # does not fit the slot
        gpuframes.frame_of(host, 0, 4096, 768, codec, 1)
    put(slotframe.raw_header(768))  # a raw frame is readable by anyone
    assert gpuframes.frame_of(host, 0, 4096, 768, None, 1).codec == slotframe.CODEC_RAW


def test_a_decode_failure_raises_so_the_load_fails_and_is_counted() -> None:
    class Broken(Zlib):
        def decode(self, bodies: list[Any], auxs: list[int], sizes: list[int]) -> Any:
            raise RuntimeError("bad stream")

    eng = _engine(Broken())
    views = {0: _views()}
    fr = slotframe.SlotFrame(CODEC_ID, 1, 768, 10, 5)
    host = torch.zeros(4096, dtype=torch.int8)
    with pytest.raises(RuntimeError, match="bad stream"):
        eng.expand([(0, 0, 0, fr)], views, host, None, Stream(), 1 << 20)
    assert eng.stats()["decode_failures"] == 1


def test_a_frame_for_another_block_size_is_refused_before_anything_is_written() -> None:
    eng = _engine()
    views = {0: _views()}
    dst = [torch.zeros_like(v) for v in views[0]]
    scratch = eng.take(0.0)
    lay = gpuframes.layout(views, [(0, 0)], ALIGN)
    _stage(views, lay, scratch)
    parts = eng.compress(scratch, lay, None)
    host = torch.zeros(4096, dtype=torch.int8)
    eng.write(host, 0, 0, lay, scratch, parts)
    fr = gpuframes.frame_of(host, 0, 4096, lay.sizes[0], eng.codec, 1)
    wrong = {0: [torch.zeros(8, 64, dtype=torch.int8)]}  # a different layout: 64 byte blocks
    with pytest.raises(ValueError, match="raw length"):
        eng.expand([(0, 0, 0, fr)], wrong, host, None, Stream(), 1 << 20)
    assert not any(d.any() for d in dst)


def test_batches_are_split_to_the_codec_scratch() -> None:
    codec = Zlib()
    codec.batch_bytes = 2048  # room for two blocks of 768 (aligned to 768) per call
    eng = _engine(codec)
    views = {0: _views(n_blocks=8)}
    lay = gpuframes.layout(views, [(0, i) for i in range(5)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    parts = eng.compress(scratch, lay, None)
    host = torch.zeros(5 * 4096, dtype=torch.int8)
    for i in range(5):
        eng.write(host, i * 4096, i, lay, scratch, parts)
    dst = {0: [torch.zeros_like(v) for v in views[0]]}
    pending = [
        (0, i, i * 4096, gpuframes.frame_of(host, i * 4096, 4096, 768, codec, 1)) for i in range(5)
    ]
    calls = []
    real = codec.decode

    def spy(bodies: list[Any], auxs: list[int], sizes: list[int]) -> Any:
        calls.append(len(bodies))
        return real(bodies, auxs, sizes)

    codec.decode = spy  # type: ignore[method-assign]
    eng.expand(pending, dst, host, None, Stream(), 1 << 20)
    assert calls == [2, 2, 1]
    for v, d in zip(views[0], dst[0], strict=True):
        assert torch.equal(v[:5], d[:5])


def test_fit_prefix_cuts_a_step_at_the_scratch_and_counts_a_block_once() -> None:
    views = {0: _views()}
    saves = [(0, i) for i in range(6)]
    assert gpuframes.fit_prefix(views, saves, ALIGN, 3 * 768, 100) == 3
    assert gpuframes.fit_prefix(views, saves, ALIGN, 1 << 20, 4) == 4  # item limit
    assert gpuframes.fit_prefix(views, saves, ALIGN, 100, 100) == 0  # not even one
    assert gpuframes.fit_prefix(views, [(0, 1), (0, 1), (0, 2)], ALIGN, 2 * 768, 100) == 3
    assert gpuframes.fit_prefix(views, saves, ALIGN, 1 << 20, 100) == 6


def test_a_raw_block_says_why_and_the_slot_header_carries_it() -> None:
    codec = Zlib()
    eng = _engine(codec)
    views = {0: _views()}
    lay = gpuframes.layout(views, [(0, 0)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    host = torch.zeros(4096, dtype=torch.int8)
    codec.fail = True
    parts = eng.compress(scratch, lay, None)
    eng.write(host, 0, 0, lay, scratch, parts, gid=0)
    fr = slotframe.parse(host[:H].numpy().tobytes())
    assert fr is not None and slotframe.REASONS[fr.aux] == "encode_error"
    codec.fail = False
    parts = eng.compress(scratch, lay, None)
    parts = [None]  # the codec ran, the block did not shrink
    eng.last_reason = slotframe.REASON_BY_NAME["not_shrunk"]
    eng.write(host, 0, 0, lay, scratch, parts, gid=0)
    st = eng.stats()
    assert st["raw_reasons"] == {"encode_error": 1, "not_shrunk": 1}
    assert st["by_group"][0]["blocks"] == 2 and st["by_group"][0]["compressed"] == 0


def test_a_group_that_compresses_is_counted_apart_from_one_that_does_not() -> None:
    eng = _engine()
    views = {0: _views(), 1: _views(pages=(128,))}
    lay = gpuframes.layout(views, [(0, 0), (1, 0)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    parts = eng.compress(scratch, lay, None)
    host = torch.zeros(2 * 4096, dtype=torch.int8)
    eng.write(host, 0, 0, lay, scratch, [parts[0], None], gid=0)
    eng.write(host, 4096, 1, lay, scratch, [parts[0], None], gid=1)
    by = eng.stats()["by_group"]
    assert by[0]["compressed"] == 1 and by[1]["compressed"] == 0


class Leasing(Zlib):
    """A codec whose parts live in a buffer it needs back before the next call."""

    def __init__(self) -> None:
        super().__init__()
        self.held = 0
        self.released = 0

    def encode(self, scratch: Any, offsets: list[int], sizes: list[int], after: Any) -> list[Any]:
        assert self.held == self.released, "encoded again before the parts were released"
        out = super().encode(scratch, offsets, sizes, after)
        self.held += 1
        return out

    def release(self) -> None:
        self.released += 1


def test_the_codec_gets_its_buffers_back_after_the_step_and_after_a_failure() -> None:
    codec = Leasing()
    eng = _engine(codec)
    views = {0: _views()}
    lay = gpuframes.layout(views, [(0, 0)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    eng.compress(scratch, lay, None)
    eng.finish()
    eng.finish()  # idempotent: one release per compress
    assert codec.released == 1
    eng.compress(scratch, lay, None)  # would assert if the first had not been released
    eng.finish()
    assert codec.released == 2
    codec.fail = True
    eng.compress(scratch, lay, None)  # failed: released at once (a no-op when nothing is held)
    eng.finish()
    assert codec.released == 3 and codec.held == 2


def test_parts_that_are_tensors_are_copied_into_the_slot_like_bytes() -> None:
    """The fast device flow hands back tensor slices of its buffers: same slot, same bytes."""
    codec = Zlib()
    eng = _engine(codec)
    views = {0: _views()}
    lay = gpuframes.layout(views, [(0, 0)], ALIGN)
    scratch = eng.take(0.0)
    _stage(views, lay, scratch)
    by_bytes = eng.compress(scratch, lay, None)
    as_tensors = [tuple(torch.frombuffer(bytearray(x), dtype=torch.uint8) for x in by_bytes[0])]
    a = torch.zeros(4096, dtype=torch.int8)
    b = torch.zeros(4096, dtype=torch.int8)
    eng.write(a, 0, 0, lay, scratch, by_bytes, gid=0)
    eng.write(b, 0, 0, lay, scratch, as_tensors, gid=0)
    eng.sync()  # nothing was queued on a device: a no-op, not an error
    assert torch.equal(a, b)
    fr = gpuframes.frame_of(b, 0, 4096, lay.sizes[0], codec, 1)
    assert fr.codec == CODEC_ID


def test_row_bytes_is_remembered_per_list_of_views() -> None:
    v1, v2 = _views(), _views(pages=(64,))
    assert gpuframes.row_bytes(v1) == 768 and gpuframes.row_bytes(v1) == 768
    assert gpuframes.row_bytes(v2) == 64
    v1[0] = torch.zeros(8, 100, dtype=torch.int8)  # the same list, changed in place
    assert gpuframes.row_bytes(v1) == 768  # remembered: views of one cache never change shape
