"""LmwKVConnector: LM Warden's KV-cache tiers (RAM + NVMe store daemon) for vLLM.

Written against vLLM 0.32.0 (V2 model runner), the API the October spike connector
proved on a hybrid Qwen3.5 model. Loaded only by argv:

  --kv-transfer-config '{"kv_connector":"LmwKVConnector","kv_role":"kv_both",
     "kv_connector_module_path":"lmw_kv.connector",
     "kv_connector_extra_config":{"socket":"<path>","tiers":"ram","min_tokens":2048,
       "revision":"<40 hex>","tokenizer_revision":"<40 hex>","owner":"<model row id>"}}'

and the env var ``LMW_KV_KEY_FILE`` (the block-key secret, ``v1:<64 hex>``).

How it works (decisions live in ``connector_logic``, which needs no vLLM):

- Scheduler side: ``get_num_new_matched_tokens`` asks the daemon (``lookup`` only, a
  short deadline) for the longest stored prefix and returns ``(n, True)``: hybrid
  restores are async only (a sync restore gave silently wrong tokens on the V2
  runner). ``update_state_after_alloc`` plans the load into the allocated blocks;
  ``build_connector_meta`` ships loads and the new whole prompt blocks to save.
- Worker side: ``register_kv_caches`` builds per-group byte views of every group's
  tensors (all hybrid groups; MTP sits in the full-attention group), maps the
  daemon's whole RAM file once and pins it once with ``cudaHostRegister``.
  ``start_load_kv`` hands loads to a background thread (``begin_load`` may wait on an
  NVMe promotion), which copies RAM -> GPU on its own stream and reports through
  ``get_transfer_results``. ``wait_for_save`` copies the step's new blocks and GDN states
  (only where vLLM materialised them, in this same step) GPU -> RAM, then commits.
  Per-layer hooks are no-ops: they never fire for GDN layers.
- Fail open everywhere: a missing key file, a bad config, a revision not resolved to a
  commit (``revision`` / ``tokenizer_revision`` in the extra config, set by LM Warden), a
  daemon that is down, slow or restarted means no loads and no saves, never an
  exception into vLLM. A daemon that goes away or restarts while the engine runs costs
  only the requests meanwhile: the worker notices (its RAM file is gone or a new one),
  backs off and attaches again (``_reattach``: new handshake, new mapping, new pin), with
  no engine restart. A load that cannot be completed exactly reports its request
  in ``failed_recving`` (request level: vLLM refuses block-level errors on hybrid
  models) so vLLM recomputes the whole request.
"""

from __future__ import annotations

import mmap
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch
import vllm
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    group_kernel_blocks,
)

try:  # vLLM <= 0.33: one spec per group, per-layer specs inside a uniform wrapper
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
except ImportError:  # 0.34 nightlies (extensible KV cache): KVCacheGroup.kv_cache_specs per layer
    UniformTypeKVCacheSpecs = None  # type: ignore[assignment,misc]
try:
    from vllm.v1.metrics.cache_hit_source import CacheHitSource
except ImportError:
    CacheHitSource = None  # type: ignore[assignment,misc]

from lmw_kv import connector_logic as cl
from lmw_kv import devcodec, gather, gpuframes, slotframe
from lmw_kv.client import Client
from lmw_kv.keys import Namespace, namespace_id
from lmw_kv.scopes import model_tag

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

# Under "vllm": vLLM's logging config gives a handler only to that logger tree, so an
# INFO line from "lmw_kv.connector" (the "store on" and "worker ready" lines operators
# check after a load) never reached the engine log.
logger = init_logger("vllm.lmw_kv.connector")
cl.OUTCOMES.logger = logger  # the match and load outcome counts, once a minute


def wait_stream(stream: Any) -> None:
    """Wait for ``stream`` without spinning a CPU core.

    ``stream.synchronize()`` and a default event's ``synchronize()`` busy-wait in the
    driver whenever the host has no more cores than CUDA contexts (CUDA's automatic
    choice). On a 4-GPU, 8-vCPU node (VM 109) perf showed the engine workers' extra
    threads spinning in libcuda while the host ran at ~90% CPU and the KV daemon's
    reads waited for it. A blocking-sync event sleeps instead; the background threads
    lose a few microseconds of wake-up, the forward pass is not touched.
    """
    ev = torch.cuda.Event(blocking=True)
    ev.record(stream)
    ev.synchronize()


# Async saves: pinned staging buffers per worker; a step whose saves do not fit one is
# dropped (fail open: only a future cache miss). LMW_KV_SAVE_SYNC=1 restores the old
# synchronous path.
_STAGING_BUFS = int(os.environ.get("LMW_KV_STAGING_BUFS", "4"))
# How long a step waits for a free staging buffer before dropping its saves. A dropped
# step breaks the prefix chain (the daemon refuses a block whose parent is missing), so
# every later block of that prompt is lost too: wait rather than drop.
_STAGING_WAIT_S = float(os.environ.get("LMW_KV_STAGING_WAIT_S", "5"))
_STAGING_MB = int(os.environ.get("LMW_KV_STAGING_MB", "256"))
_SAVE_SYNC = os.environ.get("LMW_KV_SAVE_SYNC", "") == "1"
# Lookups run inline on the scheduler thread with this deadline (was the client's 50 ms:
# under load on d5, 7% of lookups took longer while the daemon was busy with saves, and
# each was a silent miss; p99 was 323 ms). LMW_KV_LOOKUP_ASYNC=1 runs them on a thread
# instead (answer "ask again" until done); it loaded nothing on the vLLM 0.34 nightly
# in the d5 test, so it stays off by default.
_LOOKUP_TIMEOUT_S = float(os.environ.get("LMW_KV_LOOKUP_TIMEOUT_S", "0.3"))
_LOOKUP_ASYNC_S = float(os.environ.get("LMW_KV_LOOKUP_ASYNC_S", "1.0"))
_LOOKUP_INLINE = os.environ.get("LMW_KV_LOOKUP_ASYNC", "") != "1"

# LMW_KV_COPY_BATCH=1 moves a step's blocks with a few torch ops per layer instead of one
# copy per block per layer (``lmw_kv.gather``; byte-identical, see tools/kv_copy_bench.py).
# Off by default: the per-block path is the one proven in the benchmark runs.
_COPY_BATCH = os.environ.get("LMW_KV_COPY_BATCH", "") == "1"
_COPY_BATCH_MB = int(os.environ.get("LMW_KV_COPY_BATCH_MB", "32"))
# An idle worker checks every this many seconds that the daemon's RAM file is the one it
# mapped, so a restart is noticed (and the old mapping let go) without waiting for traffic.
_WATCH_S = float(os.environ.get("LMW_KV_WATCH_S", "5"))

# LMW_KV_COPY_KERNEL=1 moves a step's blocks with one Triton kernel launch for every layer of
# every group (``lmw_kv.kernel``), for the saves, direct saves and loads. Off by default. It
# needs Triton and a GPU, checks itself on first use (a mismatch turns it off), and falls back
# to the LMW_KV_COPY_BATCH path if set, then to per-block copies. The shared-memory file is
# then pinned with cudaHostRegisterMapped so the kernel may address it.
_COPY_KERNEL = os.environ.get("LMW_KV_COPY_KERNEL", "") == "1"

# LMW_KV_SAVE_DIRECT=1 writes a step's blocks from the GPU straight into the daemon's shared
# memory slots, from the save thread, instead of GPU -> a staging buffer -> the slot (one fewer
# host copy of every saved byte). The next step waits until the copies are enqueued
# (``connector_logic.DirectSaves.settle``). Off by default; unset or 0 is the staged path.
_SAVE_DIRECT = os.environ.get("LMW_KV_SAVE_DIRECT", "") == "1"

# GPU compression (the daemon's compression setting names an engine-side codec, ``nvcomp``):
# the most bytes of one device batch, and so of each of the two device scratch buffers a save
# step is gathered into. A step that needs more is stored raw (in a raw slot frame).
_GPU_CODEC_MB = int(os.environ.get("LMW_KV_GPU_CODEC_MB", "32"))
# How many such buffers: a big step is split across the free ones, a step finds none free when
# the save thread is behind (``no_scratch``, a raw block), so a few more than two.
_GPU_CODEC_BUFS = max(2, int(os.environ.get("LMW_KV_GPU_CODEC_BUFS", "4")))

# RAM packing (needs GPU compression): LMW_KV_RAM_PACK=<ratio>, for example 0.73, makes this
# engine's RAM slots (and so the daemon's whole RAM tier) ratio x the raw block size; a block
# whose compressed frame does not fit is not cached. Unset, 0 or 1: off (the default).
_RAM_PACK_RAW = os.environ.get("LMW_KV_RAM_PACK", "").strip()

# Env vars that change the bytes of a KV block without changing the config we read.
_LAYOUT_ENV = ("VLLM_KV_CACHE_LAYOUT", "VLLM_ATTENTION_BACKEND")


@dataclass
class _FrameJob:
    """A step whose blocks wait in a device scratch tensor to be compressed and saved."""

    saves: list[Any]
    scratch: torch.Tensor
    lay: gpuframes.Layout
    done: torch.cuda.Event


class _Off(Exception):
    """The connector stays off (fail open); the message says why."""


@dataclass
class LmwKVMeta(KVConnectorMetadata):
    plan: cl.StepPlan = field(default_factory=cl.StepPlan)


def _block_lists(
    blocks: KVCacheBlocks, ratios: list[int] | None = None, keep: list[int] | None = None
) -> list[list[Any]]:
    """vLLM ``KVCacheBlocks`` -> per group, per position: block id, None for null.

    A group whose own block is ``r`` times smaller than the connector's block (Inkling on
    vLLM 0.34: 4-token sliding-window groups next to 64-token ones) gets one entry per
    connector block: a tuple of its ``r`` physical ids (None where null), or None when
    all ``r`` are null."""
    out: list[list[Any]] = []
    for gid, gb in enumerate(blocks.blocks):
        ids = [None if b.is_null else b.block_id for b in gb]
        r = ratios[gid] if ratios and gid < len(ratios) else 1
        if r == 1:
            out.append(ids)
            continue
        chunks = []
        for i in range(0, len(ids), r):
            c = tuple(ids[i : i + r]) + (None,) * max(0, i + r - len(ids))
            k = keep[gid] if keep and gid < len(keep) else r
            c = c[-k:]  # a windowed group needs only the last sub-blocks of each chunk
            chunks.append(None if all(x is None for x in c) else c)
        out.append(chunks)
    return out


def _boundary_states(scheduler_output: Any) -> dict[str, list[tuple[int, int, int]]] | None:
    """vLLM's exact Mamba / GDN boundary-state hand-off for this step, or None when the
    engine has none (then state groups are read by position, as before).

    Builds that keep hybrid states sparsely put it on
    ``SchedulerOutput.kv_connector_block_state.boundary_state_offloads``:
    ``{request id: [(group id, block id, boundary tokens), ...]}``."""
    state = getattr(scheduler_output, "kv_connector_block_state", None)
    offers = getattr(state, "boundary_state_offloads", None) if state is not None else None
    if not isinstance(offers, dict):
        return None
    return {str(rid): list(v) for rid, v in offers.items()}


def _is_ring(g: Any) -> bool:
    """A group vLLM manages as a ring buffer (``CircularBufferManager``): it keeps only the
    last few tokens' entries, e.g. Qwen4's QSA indexer holding its open compression group."""
    mgr = getattr(g, "manager_cls", None) or getattr(
        getattr(g, "manager_config", None), "manager_cls", None
    )
    name = getattr(mgr, "__name__", "") or str(getattr(g, "manager_config", ""))
    return "CircularBuffer" in name


def _group_specs(g: Any) -> dict[str, Any]:
    """Layer name -> spec of one KV cache group, on either vLLM API."""
    per = getattr(g, "kv_cache_specs", None)
    if isinstance(per, dict):  # 0.34 nightly
        return per
    spec = g.kv_cache_spec
    if UniformTypeKVCacheSpecs is not None and isinstance(spec, UniformTypeKVCacheSpecs):
        return dict(spec.kv_cache_specs)
    return {ln: spec for ln in g.layer_names}


def _group_block_size(g: Any) -> int | None:
    bs = getattr(g, "block_size", None)  # 0.34 nightly: the group's block table granularity
    if bs is None:
        bs = getattr(getattr(g, "kv_cache_spec", None), "block_size", None)
    return None if bs is None else int(bs)


def _page_round(n: int) -> int:
    """A group's bytes as the daemon lays them out in a slot: rounded up to a page."""
    return -(-n // mmap.PAGESIZE) * mmap.PAGESIZE


def _cuda_ok(rc: Any) -> bool:
    return rc == 0 or getattr(rc, "value", None) == 0 or str(rc).endswith("success")


class LmwKVConnector(KVConnectorBase_V1, SupportsHMA):
    if CacheHitSource is not None:
        _cache_hit_source = getattr(CacheHitSource, "HOST", CacheHitSource.EXTERNAL_UNSPECIFIED)

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._off_logged = False
        self._cfg: cl.ConnectorConfig | None = None
        self._client: Client | None = None
        self._model_ns: Namespace | None = None
        self._model = b""  # model tag: owner and resolved revision
        self._groups: list[cl.GroupDesc] = []
        self._ratios: list[int] = []
        self._keep: list[int] = []
        self._block_size = 0
        self._sched: cl.SchedulerLogic | None = None
        # worker side
        self._ready = False
        self._rank = 0
        self._views: dict[int, list[torch.Tensor]] = {}
        self._sizes: dict[int, int] = {}
        self._names: dict[int, str] = {}
        self._ns_ids: dict[int, bytes] = {}
        self._mm: mmap.mmap | None = None
        self._host: torch.Tensor | None = None
        self._pinned_addr: int | None = None
        self._ram_path = ""
        self._ram_id: tuple[int, int] | None = None
        self._ram_fd = -1  # an open handle on the mapped file: its link count says "deleted"
        self._limit = 0
        self._hello: dict[str, Any] = {}
        self._ns_list: list[tuple[int, Namespace, dict[str, int]]] = []
        # Threads use the mapping only inside ``_gate.use()``; a reattach drains them first.
        self._gate = cl.UseGate()
        self._reattacher: cl.Reattacher | None = None
        self._watch: cl.Ticker | None = None
        self._lost_logged = False
        self._window = 1  # blocks per load window (connector_logic.window_blocks)
        self._device: torch.device | None = None
        self._pending_in: list[tuple[int, Any, int]] = []  # batched loads, loader thread only
        self._tracker = cl.LoadTracker()
        self._jobs: queue.Queue[cl.LoadJob | None] = queue.Queue()
        self._loader: threading.Thread | None = None
        # The next load window's begin_load runs here, on its own daemon connection,
        # while the loader thread copies the current one.
        self._prefetch: ThreadPoolExecutor | None = None
        # async saves (worker side)
        self._save_stream: torch.cuda.Stream | None = None
        self._save_done: torch.cuda.Event | None = (
            None  # the last staged copy; the next step waits on it
        )
        self._staging_free: queue.Queue[torch.Tensor] = queue.Queue()
        self._save_jobs: queue.Queue[Any] = queue.Queue()
        self._saver: threading.Thread | None = None
        self._kcopier: Any = None  # lmw_kv.kernel.KernelCopier for the current mapping
        # GPU compression (set by ``_pick_frames`` in setup): the codec the daemon asked for, its
        # transform, the 16 byte slot header it implies, and the engine that runs on a GPU
        self._frame_codec: devcodec.DeviceCodec | None = None
        self._frame_transform = 0
        self._hdr = 0
        self._raw: dict[int, int] = {}  # group id -> raw bytes of a block (a slot minus header)
        self._frames: gpuframes.FrameEngine | None = None
        self._pending_frames: list[Any] = []
        self._pack = 0.0  # RAM packing ratio in force (0: off); decided in ``_pick_frames``
        self._save_direct = _SAVE_DIRECT
        self._copy_kernel = _COPY_KERNEL
        self._kernel_off = not _COPY_KERNEL  # True: do not use the kernel (off, or it failed)
        self._kernel_lock = threading.Lock()
        self._direct = cl.DirectSaves(_STAGING_WAIT_S)
        self._direct_queue: dict[int, list[tuple[int, Any, int]]] = {}
        try:
            self._setup(vllm_config, kv_cache_config)
        except _Off as exc:
            self._off(str(exc))
        except Exception as exc:  # fail open
            self._off(f"setup failed: {exc!r}")

    # ------------------------------------------------------------------ setup
    def _off(self, why: str) -> None:
        self._sched = None
        self._ready = False
        if not self._off_logged:
            self._off_logged = True
            logger.warning("LM Warden KV store off (%s): %s", self._role.name, why)

    def _setup(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> None:
        cfg = cl.parse_config(self._kv_transfer_config.kv_connector_extra_config)
        if cfg is None:
            raise _Off(
                "kv_connector_extra_config needs socket, tiers ram|ram+nvme|nvme, min_tokens"
            )
        secret = cl.read_secret(os.environ.get(cl.KEY_ENV))
        if secret is None:
            raise _Off(f"{cl.KEY_ENV} missing, unreadable or not v1:<64 hex>")
        self._block_size, self._groups, self._model_ns = self._namespace(
            vllm_config, kv_cache_config, cfg
        )
        self._ratios = [
            max(1, self._block_size // (_group_block_size(g) or self._block_size))
            for g in kv_cache_config.kv_cache_groups
        ]
        # Sub-blocks kept per connector block: all of them, except for a windowed group,
        # which needs only enough trailing ones to cover its window (plus one).
        self._keep = []
        for g, d, r in zip(
            kv_cache_config.kv_cache_groups, self._groups, self._ratios, strict=True
        ):
            gbs = _group_block_size(g) or self._block_size
            k = r if d.window_tokens <= 0 else min(r, -(-d.window_tokens // gbs) + 1)
            self._keep.append(k)
        try:
            self._model = model_tag(cfg.owner, self._model_ns.revision_sha)
        except ValueError as exc:
            raise _Off(f"bad owner: {exc}") from None
        self._cfg = cfg
        self._client = Client(cfg.socket)
        self._pick_frames()
        if self._role == KVConnectorRole.SCHEDULER:
            store_ids = {
                g.gid: namespace_id(cl.store_namespace(self._model_ns, g, 0)) for g in self._groups
            }
            # Lookups run off the scheduler thread with a generous deadline (1 s): a
            # daemon busy with saves answered 7% of lookups past the inline 50 ms
            # deadline on d5, and each of those was a silent miss.
            slow = Client(cfg.socket, timeout_s=_LOOKUP_ASYNC_S) if not _LOOKUP_INLINE else None
            self._sched = cl.SchedulerLogic(
                Client(cfg.socket, timeout_s=_LOOKUP_TIMEOUT_S),
                secret,
                cfg,
                namespace_id(self._model_ns),
                self._groups,
                store_ids,
                self._block_size,
                async_lookup=None if slow is None else slow.lookup,
                async_max_s=_LOOKUP_ASYNC_S,
            )
            logger.info(
                "LM Warden KV store on: block size %d, %d groups, tiers %s, windows %s",
                self._block_size,
                len(self._groups),
                cfg.tiers,
                [(g.gid, g.window_tokens) for g in self._groups if g.window_tokens],
            )

    def _pick_frames(self) -> None:
        """Does the daemon ask for engine-side compression (its ``compress`` setting names a
        device codec), and is that codec installed? Then this engine's blocks live in slot-frame
        namespaces (a different namespace id, so nothing mixes with plain blocks). The scheduler
        and every worker decide the same way, from the daemon's hello and the installed plug-ins
        alone; whether a GPU can run the codec is the worker's business (``_init_frames``), and a
        worker that cannot still writes raw frames in the same namespace."""
        assert self._client is not None and self._model_ns is not None
        hello = None
        for attempt in range(3):
            hello = self._client.hello()
            if hello:
                break
            if attempt < 2:
                time.sleep(1.0)
        if not hello:
            logger.warning("LM Warden KV: the daemon did not answer hello; GPU compression is off")
            return
        codec, transform, why = devcodec.decide(hello, self._model_ns.kv_dtype)
        if why:
            logger.warning("LM Warden KV: GPU compression is set but not used (%s)", why)
        if codec is None or transform is None:
            if _RAM_PACK_RAW not in ("", "0", "1", "off"):
                logger.warning("LM Warden KV: LMW_KV_RAM_PACK needs GPU compression: ignored")
            return
        self._frame_codec, self._frame_transform, self._hdr = codec, transform, slotframe.HEADER_LEN
        tag = devcodec.LAYOUT_TAG
        self._pack, bad = devcodec.parse_pack(_RAM_PACK_RAW)
        if bad:
            logger.warning("LM Warden KV: %s; RAM packing is off", bad)
        if self._pack:
            tag += f"p{round(self._pack * 1000)}"  # another slot size is another namespace
        self._model_ns = replace(
            self._model_ns, attention_layout=f"{self._model_ns.attention_layout};{tag}"
        )
        # the codec's gather and scatter are the kernel's work: it is implied, and it is the
        # direct save path's competitor, which has nowhere to put a header
        self._copy_kernel = True
        self._kernel_off = False
        if self._save_direct:
            logger.warning("LM Warden KV: LMW_KV_SAVE_DIRECT is ignored with GPU compression")
            self._save_direct = False

    def _init_frames(self) -> None:
        """Worker: prove the codec on this GPU and make its scratch. On any problem the engine
        stays raw (a raw header on every slot): never a failed start, never a silent no-op."""
        assert self._frame_codec is not None and self._device is not None
        codec = self._frame_codec
        why: str | None = None
        try:
            idx = self._device.index if self._device.index is not None else 0
            why = codec.probe(int(idx))
            need = max(gpuframes._up(n, codec.align) for n in self._raw.values())
            scratch = min(int(codec.batch_bytes), _GPU_CODEC_MB << 20)
            if why is None and need > scratch:
                why = f"a block needs {need} bytes of scratch, LMW_KV_GPU_CODEC_MB gives {scratch}"
            if why is None:
                self._frames = gpuframes.FrameEngine(
                    codec,
                    self._frame_transform,
                    self._device,
                    scratch_bytes=scratch,
                    scratch_count=_GPU_CODEC_BUFS,
                )
                if self._pack:
                    self._frames.slot_cap = dict(self._sizes)
        except Exception as exc:  # noqa: BLE001
            why = repr(exc)
        if self._frames is None:
            logger.warning(
                "LM Warden KV: GPU compression is UNAVAILABLE on this worker (%s); "
                "blocks are stored raw",
                why,
            )
        else:
            logger.info(
                "LM Warden KV: GPU compression is on (%s, batches of %d MiB)",
                codec.name,
                self._frames.scratch_bytes >> 20,
            )

    @staticmethod
    def _namespace(
        vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, cfg: cl.ConnectorConfig
    ) -> tuple[int, list[cl.GroupDesc], Namespace]:
        mc = vllm_config.model_config
        cc = vllm_config.cache_config
        pc = vllm_config.parallel_config
        # The block size requests are allocated in: every group's own block size on
        # 0.34 nightlies (cache_config.block_size can be a smaller kernel block, e.g.
        # Inkling: 4 against 64), else cache_config.block_size.
        sizes = {_group_block_size(g) for g in kv_cache_config.kv_cache_groups} - {None}
        if sizes and all(max(sizes) % s == 0 for s in sizes):
            sizes = {max(sizes)}  # smaller groups are packed: see _block_lists
        if len(sizes) > 1:
            raise _Off(f"KV cache groups have different block sizes {sorted(sizes)}")
        bs = sizes.pop() if sizes else int(cc.block_size)
        groups = []
        for gid, g in enumerate(kv_cache_config.kv_cache_groups):
            specs = list(_group_specs(g).values())
            if not specs:
                raise _Off(f"group {gid} has no layers")
            kinds = sorted({type(sp).__name__ for sp in specs})
            is_win = "SlidingWindow" in str(getattr(g, "manager_config", ""))
            wtok = int(getattr(g, "sliding_window_reach", 0) or 0) + 1 if is_win else 0
            gbs = _group_block_size(g) or bs
            r = max(1, bs // gbs)
            keep = r if not is_win else min(r, -(-wtok // gbs) + 1)
            is_ring = _is_ring(g) and bs % gbs == 0
            groups.append(
                cl.GroupDesc(
                    gid=gid,
                    kind="+".join(kinds)
                    + (f"/w{wtok}k{keep}of{r}" if is_win else "")
                    + (f"/ring{gbs}" if is_ring else ""),
                    n_layers=len(g.layer_names),
                    page_bytes=sum(int(getattr(sp, "page_size_bytes", 0) or 0) for sp in specs),
                    is_state=all(isinstance(sp, MambaSpec) for sp in specs),
                    eagle=bool(getattr(g, "is_eagle_group", False)),
                    window="SlidingWindow" in str(getattr(g, "manager_config", "")),
                    window_tokens=(
                        int(getattr(g, "sliding_window_reach", 0) or 0) + 1
                        if "SlidingWindow" in str(getattr(g, "manager_config", ""))
                        else 0
                    ),
                    ring=is_ring,
                )
            )
        if not groups:
            raise _Off("no KV cache groups")
        pp = int(pc.pipeline_parallel_size)
        if pp != 1:
            raise _Off(f"pipeline parallel {pp} is not supported")
        dcp = int(getattr(pc, "decode_context_parallel_size", 1) or 1)
        if dcp != 1:
            raise _Off(f"decode context parallel {dcp} is not supported")
        try:  # commits LM Warden resolved, never a branch name that can move
            revision, tok_revision = cl.namespace_revisions(
                cfg, mc.revision, getattr(mc, "tokenizer_revision", None)
            )
        except ValueError as exc:
            raise _Off(str(exc)) from None
        extra = [f"{k}={os.environ.get(k, '')}" for k in _LAYOUT_ENV]
        extra.append(f"mamba_cache_mode={getattr(cc, 'mamba_cache_mode', None)}")
        if any(g.is_state for g in groups):
            # state layers copied at their real stride and size (2026-12): blocks saved by the
            # page-per-block copy hold the wrong bytes on block-major engines, never match them
            extra.append(f"state_layout={cl.STATE_LAYOUT}")
        ns = cl.model_namespace(
            model_repo=str(mc.model),
            revision=revision,
            tokenizer=f"{mc.tokenizer}@{tok_revision}",
            kv_dtype=f"{cc.cache_dtype}/{mc.dtype}",
            block_size=bs,
            groups=groups,
            tp=int(pc.tensor_parallel_size),
            pp=pp,
            engine_family=f"vllm-{vllm.__version__}",
            layout_extra=",".join(extra),
        )
        return bs, groups, ns

    # ------------------------------------------------------- scheduler side
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if self._sched is None:
            return 0, False
        try:
            token_ids = request.prompt_token_ids
            if token_ids is None:
                return 0, False
            return self._sched.match(
                request.request_id,
                token_ids,
                request.kv_transfer_params,
                num_computed_tokens,
                getattr(request, "cache_salt", None),
            )
        except Exception as exc:  # fail open
            logger.warning("LM Warden KV lookup failed: %r", exc)
            return 0, False

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        if self._sched is None or num_external_tokens == 0:
            return
        try:
            lists = _block_lists(blocks, self._ratios, self._keep)
        except Exception as exc:
            logger.error("LM Warden KV: cannot read allocated blocks: %r", exc)
            lists = []  # the job is doomed: every planned block is missing
        self._sched.after_alloc(request.request_id, lists, num_external_tokens)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = LmwKVMeta()
        if self._sched is None:
            return meta
        try:
            nst = scheduler_output.num_scheduled_tokens
            sched = [
                (nr.req_id, nr.num_computed_tokens, nst.get(nr.req_id, 0))
                for nr in scheduler_output.scheduled_new_reqs
            ]
            cr = scheduler_output.scheduled_cached_reqs
            sched += [
                (rid, nct, nst.get(rid, 0))
                for rid, nct in zip(cr.req_ids, cr.num_computed_tokens, strict=False)
            ]
        except Exception as exc:  # fail open: no saves this step
            logger.warning("LM Warden KV: cannot read the scheduler output: %r", exc)
            sched = []
        meta.plan = self._sched.build(sched, self._blocks_of, _boundary_states(scheduler_output))
        return meta

    def _blocks_of(self, req_id: str) -> list[list[int | None]] | None:
        mgr = getattr(self, "_kv_cache_manager", None)
        if mgr is None:
            return None
        return _block_lists(mgr.get_blocks(req_id), self._ratios, self._keep)

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        # A load restores every group the store saved (attention and state), not only
        # the prefix-cacheable ones vLLM 0.34 assumes by default.
        cfg = self._kv_cache_config
        ids = getattr(cfg, "transfer_group_ids", None)
        return tuple(ids) if ids is not None else tuple(range(len(cfg.kv_cache_groups)))

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        # Never delay: vLLM itself holds the blocks of a request aborted while waiting for
        # its load and frees them when the load is reported in finished_recving.
        if self._sched is not None:
            self._sched.finished(request.request_id)
        return False, None

    # ---------------------------------------------------------- worker side
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self._model_ns is None or self._client is None:
            return
        try:
            self._setup_worker(kv_caches)
        except _Off as exc:
            self._off(str(exc))
        except Exception as exc:  # fail open
            self._off(f"worker setup failed: {exc!r}")

    def _setup_worker(self, kv_caches: dict[str, torch.Tensor]) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank

        assert self._model_ns is not None and self._client is not None
        try:
            self._rank = get_tensor_model_parallel_rank()
        except Exception:
            self._rank = 0
        nb = self._kv_cache_config.num_blocks
        for g, vg in zip(self._groups, self._kv_cache_config.kv_cache_groups, strict=True):
            per_layer = _group_specs(vg)
            views = []
            for ln in vg.layer_names:
                parts = kv_caches[ln]
                parts = list(parts) if isinstance(parts, list | tuple) else [parts]
                t = parts[0]
                lspec = per_layer[ln]
                page = lspec.page_size_bytes
                ref = group_kernel_blocks(t, nb)
                es = ref.element_size()
                if isinstance(lspec, AttentionSpec):
                    stride, size = ref.stride(0) * es, page
                else:  # a state layer: its real block stride and bytes (block-major layouts)
                    stride, size = cl.state_page_geometry(
                        ref.stride(0) * es,
                        [x[0].numel() * x.element_size() for x in parts],
                        page,
                    )
                v = torch.tensor([], dtype=torch.int8, device=ref.device).set_(
                    ref.untyped_storage(), ref.storage_offset() * es, (nb, size), (stride, 1)
                )
                views.append(v)
            if not views:
                raise _Off(f"group {g.gid} has no layers")
            self._views[g.gid] = views
            k = self._keep[g.gid] if g.gid < len(self._keep) else 1
            self._sizes[g.gid] = k * sum(int(v.shape[1]) for v in views)
            self._raw[g.gid] = self._sizes[g.gid]
            if self._pack:  # a slot that holds a frame of the ratio's size, not the raw block
                self._sizes[g.gid] = self._hdr + int(self._raw[g.gid] * self._pack) + 1
            else:
                self._sizes[g.gid] += self._hdr
            self._names[g.gid] = cl.store_group_name(g, self._rank)
            self._device = views[0].device
        if self._frame_codec is not None:
            self._init_frames()
        self._ns_list = [
            (
                g.gid,
                cl.store_namespace(self._model_ns, g, self._rank),
                {self._names[g.gid]: self._sizes[g.gid]},
            )
            for g in self._groups
        ]
        self._attach()
        self._prefetch = ThreadPoolExecutor(1, thread_name_prefix="lmw-kv-prefetch")
        if not _SAVE_SYNC:
            try:
                self._save_stream = torch.cuda.Stream(device=self._device)
                for _ in range(0 if self._save_direct else max(1, _STAGING_BUFS)):
                    self._staging_free.put(
                        torch.empty(_STAGING_MB << 20, dtype=torch.int8, pin_memory=True)
                    )
                self._saver = threading.Thread(
                    target=self._save_loop, name="lmw-kv-save", daemon=True
                )
                self._saver.start()
            except Exception as exc:  # fall back to synchronous saves
                logger.warning(
                    "LM Warden KV: async saves unavailable (%r); saving synchronously", exc
                )
                self._save_stream = None
        self._loader = threading.Thread(target=self._load_loop, name="lmw-kv-load", daemon=True)
        self._loader.start()
        self._reattacher = cl.Reattacher(self._reattach, first_s=0.1)
        self._ready = True
        if _WATCH_S > 0:
            self._watch = cl.Ticker(self._watch_once, _WATCH_S)
            self._watch.start()
        logger.info(
            "LM Warden KV worker rank %d ready: %d groups, %d bytes/block, RAM file %d bytes, "
            "loads in windows of %d blocks",
            self._rank,
            len(self._groups),
            sum(self._sizes.values()),
            self._limit,
            self._window,
        )

    def _attach(self) -> None:
        """Register the namespaces, map and pin the daemon's RAM file, size the load windows.

        Raises ``_Off``. Runs at setup and again from ``_reattach`` after a daemon restart."""
        assert self._cfg is not None and self._model_ns is not None
        assert self._client is not None
        # Nothing is registered before the daemon says it has a pool: the api reads
        # "registered" as "attached", and a daemon that has not got its RAM yet (the old
        # pool still held) has nothing to attach to.
        h = self._client.hello()
        if not h or h.get("protocol") != 1:
            raise _Off("daemon unreachable or wrong protocol")
        if not isinstance(h.get("ram_bytes"), int) or h["ram_bytes"] <= 0:
            raise _Off(f"the daemon has no RAM pool yet: {h.get('pool_error') or 'unknown'}")
        try:  # register, map, register again (attach_store: survives a daemon restart)
            self._ns_ids = cl.attach_store(
                self._client,
                self._ns_list,
                self._map_ram,
                self._same_file,
                nvme=cl.uses_nvme(self._cfg.tiers),
                staging=cl.uses_staging(self._cfg.tiers),
                owner=self._cfg.owner,
                model=self._model,
                rank=self._rank,
                groups=self._groups,
                payload=slotframe.PAYLOAD_FORMAT if self._frame_codec is not None else "",
                raw={g: n + self._hdr for g, n in self._raw.items()} if self._pack else None,
            )
        except cl.SetupError as exc:
            raise _Off(str(exc)) from None
        if not cl.store_speaks(self._hello):
            raise _Off(
                "the KV store daemon is older than this connector (it needs protocol 1 "
                f"minor {cl.BATCH_MIN_MINOR}, the daemon has minor {self._hello.get('minor', 0)})"
            )
        if not cl.store_supports(self._cfg.tiers, self._hello):
            raise _Off("the daemon is too old for disk-only")
        block_bytes = max(_page_round(s) for s in self._sizes.values())
        self._window = cl.window_blocks(
            self._limit, block_bytes, self._model_ns.tp * self._model_ns.pp
        )

    def _release_map(self) -> None:
        """Unpin and unmap the RAM file (nobody may be using it: drain ``_gate`` first)."""
        if self._pinned_addr is not None:
            try:
                torch.cuda.cudart().cudaHostUnregister(self._pinned_addr)
            except Exception:
                pass
            self._pinned_addr = None
        self._host = None
        if self._ram_fd >= 0:
            try:
                os.close(self._ram_fd)
            except OSError:
                pass
            self._ram_fd = -1
        if self._mm is not None:
            try:
                self._mm.close()
            except (BufferError, ValueError):
                pass  # a view is still alive; the pages go when it does
            self._mm = None

    def _lost(self, why: str) -> None:
        """The daemon went away or restarted: stop using the mapping (every load is a miss,
        every save is skipped) and attach again in the background, with back-off."""
        was_ready = self._ready
        self._ready = False
        if self._off_logged or self._reattacher is None:
            return
        if was_ready or not self._lost_logged:
            self._lost_logged = True
            logger.warning("LM Warden KV store lost (%s); reattaching in the background", why)
        self._reattacher.lost()

    def _reattach(self) -> bool:
        """One attempt to attach to the daemon again; True when done (or when there is
        nothing more to try), False to be tried again after a longer pause.

        The old mapping is let go first (``cl.reattach_step``): a restarted daemon may be
        waiting for the room it holds."""
        if self._off_logged:
            return True  # off for good (a setup error); nothing to reattach
        if self._ready and self._same_file():
            return True
        self._ready = False
        if not cl.reattach_step(self._gate, self._release_map, self._attach):
            return False
        self._ready = True
        self._lost_logged = False
        logger.info(
            "LM Warden KV store reattached (rank %d): RAM file %d bytes, windows of %d blocks",
            self._rank,
            self._limit,
            self._window,
        )
        return True

    def _watch_once(self) -> None:
        """Ticker body: the daemon's RAM file is still the one mapped, or the loss starts."""
        if self._ready and not self._same_file():
            self._lost("the daemon's RAM file is gone or new")

    def _map_ram(self) -> None:
        """Map the daemon's whole RAM file once and pin it once."""
        assert self._client is not None
        h = self._client.hello()
        if not h or h.get("protocol") != 1:
            raise _Off("daemon unreachable or wrong protocol")
        self._hello = h
        path, ram_bytes = h.get("ram_path"), h.get("ram_bytes")
        if not isinstance(path, str) or not isinstance(ram_bytes, int) or ram_bytes <= 0:
            raise _Off("daemon has no RAM tier")
        fd = os.open(path, os.O_RDWR)
        try:
            st = os.fstat(fd)
            if st.st_size < ram_bytes:
                raise _Off("RAM file smaller than the daemon reports")
            mm = mmap.mmap(fd, st.st_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            keep = os.dup(fd)
        finally:
            os.close(fd)
        host = torch.frombuffer(mm, dtype=torch.int8)
        addr = host.data_ptr()
        # 0 is cudaHostRegisterDefault, 2 cudaHostRegisterMapped (the copy kernel addresses it)
        rc = torch.cuda.cudart().cudaHostRegister(addr, st.st_size, 2 if self._copy_kernel else 0)
        if not _cuda_ok(rc):
            del host
            os.close(keep)
            mm.close()
            raise _Off(f"cudaHostRegister failed: {rc}")
        self._mm, self._host, self._pinned_addr = mm, host, addr
        self._kcopier = None  # built again for the new mapping, on first use
        self._ram_fd = keep
        self._ram_path, self._ram_id = path, (st.st_dev, st.st_ino)
        self._limit = min(st.st_size, ram_bytes)

    def _same_file(self) -> bool:
        """Is the daemon's RAM file still the one we mapped? A restarted daemon has a new one."""
        try:
            st = os.stat(self._ram_path)
            # A file that was unlinked is not ours any more even if a new one has the same
            # inode number (ext4 reuses them): the handle we kept says so by its link count.
            if self._ram_fd >= 0 and os.fstat(self._ram_fd).st_nlink == 0:
                return False
        except OSError:
            return False
        return (st.st_dev, st.st_ino) == self._ram_id

    # ---- the copy kernel (LMW_KV_COPY_KERNEL=1) ----------------------------------------

    def _kernel(self) -> Any:
        """The kernel copier for the current mapping, or None (off, unavailable, or failed its
        self-test: logged once, and the batched or per-block path is used)."""
        if self._kernel_off:
            return None
        with self._kernel_lock:
            if self._kernel_off:
                return None
            if self._kcopier is None:
                try:
                    from lmw_kv import kernel

                    if self._host is None or not kernel.available():
                        raise RuntimeError("Triton or a GPU is not available")
                    if not kernel.selftest(self._device):
                        raise RuntimeError("the self-test found different bytes")
                    self._kcopier = kernel.KernelCopier(self._views, self._host)
                    logger.info("LM Warden KV: the copy kernel is on")
                except Exception as exc:
                    self._kernel_off = True
                    logger.warning(
                        "LM Warden KV: the copy kernel is off (%r); using the other copy path", exc
                    )
                    return None
            return self._kcopier

    def _kernel_failed(self, exc: BaseException) -> None:
        self._kernel_off = True
        logger.warning("LM Warden KV: the copy kernel failed (%r); using the other copy path", exc)

    def _copy_in(self, gid: int, block_id: Any, off: int) -> None:
        assert self._host is not None
        for bid in block_id if isinstance(block_id, tuple) else (block_id,):
            for v in self._views[gid]:
                n = v.shape[1]
                if bid is not None:
                    v[bid].copy_(self._host[off : off + n], non_blocking=True)
                off += n

    # ---- batched copies (LMW_KV_COPY_BATCH=1) ------------------------------------------

    def _copy_in_queued(self, gid: int, block_id: Any, off: int) -> None:
        """``_copy_in`` that only notes the copy; ``_flush_in`` does them all (loader thread).
        A slot frame is read here: a raw one is copied from after its header, a compressed one
        is noted for the codec, anything this process cannot read raises (the load fails)."""
        if self._hdr:
            assert self._host is not None
            fr = gpuframes.frame_of(
                self._host, off, self._sizes[gid], self._raw[gid], self._frame_codec,
                self._frame_transform,
            )  # fmt: skip
            if fr.codec != slotframe.CODEC_RAW:
                if self._frames is None:
                    raise ValueError("a compressed block, and GPU compression is not running")
                self._pending_frames.append((gid, block_id, off, fr))
                return
            off += self._hdr
        self._pending_in.append((gid, block_id, off))

    def _flush_in(self) -> None:
        """Copy every noted block RAM -> GPU, one batch per group. Always clears the notes."""
        from lmw_kv import gather

        pending, self._pending_in = self._pending_in, []
        frames, self._pending_frames = self._pending_frames, []
        if frames:
            assert self._frames is not None and self._host is not None
            self._frames.expand(
                frames, self._views, self._host, self._kernel(),
                torch.cuda.current_stream(), _GPU_CODEC_MB << 20,
            )  # fmt: skip
        if not pending:
            return
        assert self._host is not None
        kc = self._kernel()
        if kc is not None:
            try:
                kc.load(pending)
                return
            except Exception as exc:  # the same bytes by the next path
                self._kernel_failed(exc)
        by_gid: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for gid, block_id, off in pending:
            total = gather.row_bytes(self._views[gid])
            for bid in block_id if isinstance(block_id, tuple) else (block_id,):
                if bid is not None:
                    by_gid.setdefault(gid, []).append((bid, self._host[off : off + total]))
                off += total
        for gid, items in by_gid.items():
            gather.scatter_rows(self._views[gid], items, max_bytes=_COPY_BATCH_MB << 20)

    def _sync_in(self, stream: torch.cuda.Stream) -> None:
        """The loader's ``sync``: issue the noted copies, then wait for the stream."""
        try:
            self._flush_in()
        finally:
            wait_stream(stream)

    def _copy_out(self, gid: int, block_id: Any, off: int) -> None:
        assert self._host is not None
        if self._hdr:  # a raw slot frame: header, then the bytes
            gpuframes.put_header(
                self._host,
                off,
                slotframe.raw_header(self._raw[gid], slotframe.REASON_BY_NAME["sync_path"]),
            )
            off += self._hdr
        gather.copy_block_to_host(self._views[gid], block_id, self._host, off)

    # ---- direct saves (LMW_KV_SAVE_DIRECT=1) -------------------------------------------

    def _record_save_event(self) -> torch.cuda.Event:
        ev = torch.cuda.Event(blocking=True)  # the save thread sleeps on it
        ev.record(self._save_stream)
        return ev

    def _direct_copy(self, job: cl.DirectSave, gid: int, block_id: Any, off: int) -> None:
        """Enqueue one block's GPU -> slot copy on the save stream (job lock held). The stream
        first waits for the step's forward pass; with ``LMW_KV_COPY_BATCH=1`` the block is
        only noted and ``_direct_flush`` copies them all."""
        assert self._save_stream is not None
        if not job.fwd_waited:
            self._save_stream.wait_event(job.fwd)
            job.fwd_waited = True
        if _COPY_BATCH or self._copy_kernel:
            self._direct_queue.setdefault(id(job), []).append((gid, block_id, off))
            return
        with torch.cuda.stream(self._save_stream):
            self._copy_out(gid, block_id, off)

    def _direct_flush(self, job: cl.DirectSave) -> None:
        pending = self._direct_queue.pop(id(job), [])
        if not pending or self._host is None:
            return
        kc = self._kernel()
        if kc is not None:
            try:
                with torch.cuda.stream(self._save_stream):
                    kc.save(pending)
                return
            except Exception as exc:  # the same bytes by the next path
                self._kernel_failed(exc)
        by_gid: dict[int, list[tuple[Any, int]]] = {}
        for gid, block_id, off in pending:
            by_gid.setdefault(gid, []).append((block_id, off))
        with torch.cuda.stream(self._save_stream):
            if not _COPY_BATCH:  # kernel was asked for, failed, and no batching: per block
                for gid, block_id, off in pending:
                    self._copy_out(gid, block_id, off)
                return
            for gid, items in by_gid.items():
                gather.gather_to_slots(
                    self._views[gid], items, self._host, max_bytes=_COPY_BATCH_MB << 20
                )

    def _submit_direct(self, saves: list[Any]) -> bool:
        if self._save_stream is None or self._saver is None or not self._saver.is_alive():
            return False
        fwd = torch.cuda.Event()
        fwd.record()  # after this step's forward on the compute stream
        job = cl.DirectSave(saves, fwd)
        self._direct.submit(job)
        self._save_jobs.put(job)
        return True

    def _run_direct(self, job: cl.DirectSave) -> None:
        try:
            assert self._client is not None
            with self._gate.use() as ok:
                if ok and self._ready:
                    cl.run_direct_save(
                        self._client,
                        job,
                        self._ns_ids,
                        self._names,
                        self._sizes,
                        self._limit,
                        self._direct_copy,
                        self._direct_flush,
                        self._record_save_event,
                        lambda ev: ev.synchronize(),
                        self._same_file,
                    )
        except Exception as exc:  # fail open
            logger.warning("LM Warden KV direct save failed: %r", exc)
        finally:
            self._direct_queue.pop(id(job), None)
            with job.lock:
                if job.copied and job.done is None:
                    job.done = self._record_save_event()  # copies went out; the step must wait
            self._direct.finish(job)
        if self._ready and not self._same_file():
            self._lost("the daemon restarted")

    def _load_loop(self) -> None:
        cl.serve_loads(
            self._jobs,
            self._tracker,
            self._loader_setup,
            self._run_load,
            self._record_hits,
            lambda exc: self._off(f"the loader thread cannot start: {exc!r}"),
            self._record_failed,
        )

    def _loader_setup(self) -> torch.cuda.Stream:
        assert self._device is not None
        torch.cuda.set_device(self._device)
        return torch.cuda.Stream(device=self._device)

    def _run_load(self, job: cl.LoadJob, stream: torch.cuda.Stream) -> list[int] | None:
        assert self._client is not None
        nvme: list[int] | None = None
        queued = _COPY_BATCH or self._copy_kernel  # a slot frame is read in the queued copy
        with self._gate.use() as ok:
            if ok and self._ready:
                with torch.cuda.stream(stream):
                    self._pending_in = []
                    self._pending_frames = []
                    nvme = cl.run_load_job(
                        self._client,
                        job,
                        self._ns_ids,
                        self._names,
                        self._sizes,
                        self._limit,
                        self._copy_in_queued if queued else self._copy_in,
                        (lambda: self._sync_in(stream))
                        if queued
                        else (lambda: wait_stream(stream)),
                        self._same_file,
                        window=self._window,
                        prefetch=None if self._prefetch is None else self._prefetch.submit,
                    )
        if nvme is None and self._ready and not self._same_file():
            self._lost("the daemon restarted")
        return nvme

    def _record_hits(self, job: cl.LoadJob, nvme: list[int], elapsed: float) -> None:
        """Rank 0 records the turn's hits; before the load is reported finished (M1)."""
        if self._client is not None:
            cl.record_load_hits(
                self._client, job, nvme, elapsed, self._block_size, self._rank, self._cfg.owner
            )

    def _record_failed(self, job: cl.LoadJob, elapsed: float) -> None:
        """Rank 0 records a failed load, so the turn's tiers are known (nothing loaded)."""
        if self._client is not None:
            cl.record_failed_load(self._client, job, elapsed, self._rank, self._cfg.owner)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        self._wait_staged()
        if not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, LmwKVMeta):
            return
        alive = self._loader is not None and self._loader.is_alive()
        for job in meta.plan.loads:
            # never leave a request waiting for a load nobody will do
            cl.submit_load(self._tracker, job, self._ready, alive, self._jobs.put)

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        # Request-level results only: with more than one KV cache group, vLLM 0.32 refuses
        # block-level errors (get_block_ids_with_load_errors stays the base's empty set).
        # A failed load is in both finished_recving and failed_recving, so vLLM resets the
        # request to num_computed_tokens = 0 and recomputes it. get_finished is not
        # overridden: it would lose the failure flag (base returns nothing).
        recving, failed = self._tracker.poll()
        return KVConnectorTransferResults(
            finished_sending=set(), finished_recving=recving, failed_recving=failed
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: Any, **kwargs: Any
    ) -> None:
        return

    def _wait_staged(self) -> None:
        """GPU-side wait: this step's kernels run after the last staged save copy, so a
        block freed and reused by vLLM is never overwritten while it is being copied."""
        if self._save_direct:
            try:
                ev = self._direct.settle(self._record_save_event)
                if ev is not None:
                    torch.cuda.current_stream().wait_event(ev)
            except Exception:
                pass
            return
        ev = self._save_done
        if ev is not None:
            try:
                torch.cuda.current_stream().wait_event(ev)
            except Exception:
                pass

    def _stage_saves(self, saves: list[Any]) -> bool:
        """Copy this step's blocks GPU -> a pinned staging buffer on the save stream
        (after this step's forward, without stopping the CPU) and hand the commit to the
        save thread. False when the async path is off or has no room; True when handled."""
        if self._save_direct:
            return self._submit_direct(saves)
        raw_reason = 0
        if self._hdr:  # slot-frame namespace: the codec takes what it can, the rest is raw
            saves, raw_reason = self._stage_frames(saves)
            if self._pack and saves:  # a raw block does not fit a packed slot: not cached
                cl.OUTCOMES.note("ram_pack_dropped_raw")
                if self._frames is not None:
                    self._frames.counts["pack_skipped"] += len(saves)
                return True
            if not saves:
                return True
        if self._save_stream is None or self._saver is None or not self._saver.is_alive():
            return False
        need = sum(self._raw[sv.gid] for sv in saves)
        if need > (_STAGING_MB << 20):
            return False  # too big for a staging buffer: the synchronous path takes it
        try:
            buf = self._staging_free.get(timeout=_STAGING_WAIT_S)
        except queue.Empty:
            # Never drop a step (it breaks the prompt's chain for good): take the
            # synchronous path, which blocks this step until the blocks are saved.
            cl.OUTCOMES.note("save_sync_fallback")
            return False
        fwd = torch.cuda.Event()
        fwd.record()  # after this step's forward on the compute stream
        offsets: dict[tuple[int, Any], int] = {}
        with torch.cuda.stream(self._save_stream):
            self._save_stream.wait_event(fwd)
            kc = self._kernel()
            if kc is not None:
                try:
                    offsets.update(kc.stage([(sv.gid, sv.block_id) for sv in saves], buf))
                except Exception as exc:  # fall through to the next path, same bytes
                    self._kernel_failed(exc)
                    offsets.clear()
            if offsets:
                pass
            elif _COPY_BATCH:
                from lmw_kv import gather

                offsets.update(
                    gather.stage_saves(
                        self._views,
                        [(sv.gid, sv.block_id) for sv in saves],
                        buf,
                        max_bytes=_COPY_BATCH_MB << 20,
                    )
                )
            else:
                off = 0
                for sv in saves:
                    key = (sv.gid, sv.block_id)
                    if key in offsets:
                        continue
                    offsets[key] = off
                    for bid in sv.block_id if isinstance(sv.block_id, tuple) else (sv.block_id,):
                        for v in self._views[sv.gid]:
                            n = v.shape[1]
                            if bid is not None:
                                buf[off : off + n].copy_(v[bid], non_blocking=True)
                            off += n
            done = torch.cuda.Event(blocking=True)  # the save thread sleeps on it
            done.record(self._save_stream)
        self._save_done = done
        self._save_jobs.put((saves, buf, offsets, done, raw_reason))
        return True

    def _stage_frames(self, saves: list[Any]) -> tuple[list[Any], int]:
        """GPU compression of a step: gather its blocks into device scratch tensors with the
        copy kernel on the save stream and hand each tensor's compression and copy to the save
        thread (``_run_frames``). A step bigger than one scratch tensor goes in several, as many
        as are free. Returns the saves it did not take (the raw staged path takes those) and
        why (``slotframe.REASONS``). Engine thread: launches only."""
        fr = self._frames
        names = slotframe.REASON_BY_NAME
        if fr is None:
            return saves, names["codec_unavailable"]
        if self._save_stream is None or self._saver is None:
            return saves, names["sync_path"]
        if not fr.enabled:
            return saves, names["codec_off"]
        if self._kernel() is None:
            return saves, names["no_kernel"]
        from lmw_kv import kernel

        rest = list(saves)
        taken = 0
        why = 0
        while rest:
            k = gpuframes.fit_prefix(
                self._views, [(sv.gid, sv.block_id) for sv in rest], fr.codec.align,
                fr.scratch_bytes, int(getattr(fr.codec, "max_items", 1 << 30)),
            )  # fmt: skip
            if k == 0:
                cl.OUTCOMES.note("gpu_codec_step_too_big")
                why = names["step_too_big"]
                break
            scratch = fr.take(_STAGING_WAIT_S if self._pack else 0.0)  # packed: raw has no slot
            if scratch is None:
                cl.OUTCOMES.note("gpu_codec_no_scratch")
                why = names["no_scratch"]
                break
            chunk = rest[:k]
            lay = gpuframes.layout(
                self._views, [(sv.gid, sv.block_id) for sv in chunk], fr.codec.align
            )
            try:
                fwd = torch.cuda.Event()
                fwd.record()  # after this step's forward on the compute stream
                with torch.cuda.stream(self._save_stream):
                    self._save_stream.wait_event(fwd)
                    scratch[: lay.need].zero_()  # padding between blocks must be zero
                    kernel.launch(
                        kernel.plan_save(self._views, lay.items, int(scratch.data_ptr())),
                        to_host=True,  # "out of the cache"; the target is device memory
                        device=self._device,
                    )
                    done = torch.cuda.Event(blocking=True)  # the save thread sleeps on it
                    done.record(self._save_stream)
            except Exception as exc:  # noqa: BLE001 -- the raw path takes the rest
                fr.give(scratch)
                self._kernel_failed(exc)
                why = names["gather_error"]
                break
            self._save_done = done
            self._save_jobs.put(_FrameJob(chunk, scratch, lay, done))
            rest = rest[k:]
            taken += 1
        if taken and rest:
            fr.counts["partial_steps"] += 1
        return rest, why

    def _run_frames(self, job: _FrameJob) -> None:
        """Save thread: compress the step's blocks on the GPU, copy only what came out into the
        daemon's slots, commit. A block the codec could not shrink is copied raw."""
        fr = self._frames
        assert fr is not None
        try:
            job.done.synchronize()  # the gather is finished: scratch holds the step's blocks
            parts = fr.compress(job.scratch, job.lay, job.done)
            assert self._client is not None
            saves = job.saves
            if self._pack:  # only the frames that fit their slot are saved
                saves = fr.fitting(job.saves, job.lay, parts)

            def copy(gid: int, block_id: Any, off: int) -> None:
                idx = job.lay.where.get((gid, block_id))
                assert self._host is not None
                if idx is not None:
                    fr.write(self._host, off, idx, job.lay, job.scratch, parts, gid)

            with self._gate.use() as ok:
                if ok and self._ready:
                    cl.run_saves(
                        self._client, saves, self._ns_ids, self._names, self._sizes,
                        self._limit, copy, fr.sync, self._same_file,
                    )  # fmt: skip
        except Exception as exc:  # fail open
            logger.warning("LM Warden KV GPU save failed: %r", exc)
        finally:
            fr.finish()  # the codec's buffers, which the parts pointed into
            fr.give(job.scratch)
        if self._ready and not self._same_file():
            self._lost("the daemon restarted")

    def _save_loop(self) -> None:
        while True:
            job = self._save_jobs.get()
            if job is None:
                return
            if isinstance(job, cl.DirectSave):
                self._run_direct(job)
                continue
            if isinstance(job, _FrameJob):
                self._run_frames(job)
                continue
            saves, buf, offsets, done, why = job
            try:
                done.synchronize()  # the staged bytes are in host memory
                assert self._client is not None

                def copy(
                    gid: int,
                    block_id: Any,
                    off: int,
                    _b: torch.Tensor = buf,
                    _o: dict = offsets,
                    _why: int = why,
                ) -> None:
                    src = _o.get((gid, block_id))
                    if src is None:
                        return
                    n = self._raw[gid]
                    assert self._host is not None
                    if self._hdr:
                        gpuframes.put_header(self._host, off, slotframe.raw_header(n, _why))
                    self._host[off + self._hdr : off + self._hdr + n].copy_(_b[src : src + n])

                with self._gate.use() as ok:
                    if ok and self._ready:
                        cl.run_saves(
                            self._client,
                            saves,
                            self._ns_ids,
                            self._names,
                            self._sizes,
                            self._limit,
                            copy,
                            lambda: None,
                            self._same_file,
                        )
            except Exception as exc:  # fail open
                logger.warning("LM Warden KV async save failed: %r", exc)
            finally:
                self._staging_free.put(buf)
            if self._ready and not self._same_file():
                self._lost("the daemon restarted")

    def wait_for_save(self) -> None:
        if not self._ready or not self.has_connector_metadata():
            return
        meta = self._get_connector_metadata()
        if not isinstance(meta, LmwKVMeta) or not meta.plan.saves:
            return
        assert self._client is not None
        try:
            if self._stage_saves(list(meta.plan.saves)):
                return
        except Exception as exc:  # fail open: try the synchronous path
            logger.warning("LM Warden KV: staging failed (%r); saving synchronously", exc)
        if self._pack:
            return  # the synchronous path writes raw blocks, which do not fit a packed slot
        try:
            torch.cuda.synchronize()  # this step's forward has written the blocks
            with self._gate.use() as ok:
                if ok and self._ready:
                    cl.run_saves(
                        self._client,
                        meta.plan.saves,
                        self._ns_ids,
                        self._names,
                        self._sizes,
                        self._limit,
                        self._copy_out,  # the synchronous fallback: scattered slots, no batch
                        torch.cuda.current_stream().synchronize,
                        self._same_file,
                    )
        except Exception as exc:  # fail open
            logger.warning("LM Warden KV save failed: %r", exc)
        if self._ready and not self._same_file():
            self._lost("the daemon restarted")

    def shutdown(self) -> None:
        self._ready = False
        if self._watch is not None:
            self._watch.close()
            self._watch = None
        if self._reattacher is not None:
            self._reattacher.close()
            self._reattacher = None
        if self._saver is not None:
            self._save_jobs.put(None)
            self._saver.join(timeout=5)
            self._saver = None
        if self._loader is not None:
            self._jobs.put(None)
            self._loader.join(timeout=5)
            self._loader = None
        if self._prefetch is not None:
            self._prefetch.shutdown(wait=False, cancel_futures=True)
            self._prefetch = None
        self._release_map()
        if self._client is not None:
            self._client.close()
