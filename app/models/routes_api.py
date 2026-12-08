from __future__ import annotations

import asyncio
import fnmatch
import functools
import json
import logging
import secrets
import time
from collections.abc import Awaitable, Callable, Coroutine
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from app.auth.deps import (
    TRUST_REMOTE_CODE_LOAD_MESSAGE,
    refuse_session_only,
    require_jwt,
    stream_key,
)
from app.auth.principal import principal_of
from app.auth.stream_guard import guard_stream
from app.cache.routes_api import _delete_repo_dirs, _safe_dirname
from app.config import Settings
from app.db.constants import ACTIVE_STATUSES
from app.db.database import open_db
from app.db.repos.load_history import LoadHistoryRepo, load_fingerprint, median
from app.db.repos.model_aliases import ModelAliasRepo
from app.db.repos.models import ModelRepo, ModelRow
from app.db.repos.runtime import RuntimeRepo
from app.db.repos.setup import SetupRepo
from app.db.repos.stack_attempts import StackAttemptRepo, StackAttemptRow
from app.kv import policy_sync
from app.models.discovery import (
    DiscoveryAuthRequired,
    DiscoveryNotFound,
    discover_repo_files,
    load_hf_token,
)
from app.models.fit import (
    classify_fit,
    dtype_bytes_from_torch_dtype,
    kv_reserve_bytes,
    recommend_max_model_len,
    weights_budget_bytes,
)
from app.models.gpu_capability import capability_warnings
from app.models.load_preflight import decide_preflight
from app.models.parallelism import PARALLEL_FLAGS_REFUSAL, parallel_flag_values
from app.models.pull_task import _snapshot_dir_size, pull_is_running, run_pull
from app.models.schemas import (
    LoadProgressOut,
    ModelCreate,
    ModelList,
    ModelOut,
    TemplateCreate,
    TryStackRequest,
    TryStackResult,
)
from app.models.serialisation import model_detail, model_summary
from app.models.sharding import shard_glob_for
from app.models.stack_classifier import classify
from app.models.suggest import suggest_config
from app.models.writer import apply_model_change, refuse_session_to_set
from app.runtime.backends import registry
from app.runtime.backends.paths import ModelFileNotFound, resolve_model_paths
from app.runtime.backends.registry import DEFAULT_BACKEND
from app.runtime.backends.vllm.images import UnsupportedChannelError, resolve_image
from app.runtime.engine.run_marker import tail_since_last_run
from app.runtime.kv_store import (
    KvRevisionUnresolved,
    KvTierUnsupported,
    kv_enabled,
    kv_launch_kwargs,
    without_kv,
)
from app.runtime.lmw_supervisor import LmwSupervisor, LoadOutcome, behind_lmw
from app.runtime.load_progress.follow import LogFollower
from app.runtime.load_progress.parse import Step
from app.runtime.load_progress.policy import StallPolicy, Verdict
from app.runtime.load_progress.registry import LoadProgressRegistry
from app.runtime.load_progress.snapshot import build_snapshot
from app.runtime.load_progress.tracker import LoadTracker, VitalsSample
from app.runtime.load_progress.vitals import default_compute_apps, sample_vitals
from app.runtime.load_progress.watcher import watch_load
from app.runtime.port_alloc import PortAllocator
from app.runtime.supervisor import Supervisor, UnloadRefused, wait_for_health
from app.runtime.variants import ModelVariantRepo, Variant, mark_recorded
from app.runtime.warmup_probe import warmup_probe
from app.system import lmw_internal
from app.templates import store as template_store
from app.templates.registry import EngineSpec, template_to_dict
from app.utils.sse import sse_headers

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/models")


def _spawn_background(request: Request, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    """``create_task`` for the pull / start_engine / unload runners, with the
    strong reference and the shutdown hook a bare ``create_task`` cannot give.

    CPython keeps only a weak reference to a task (bpo-88831): a bare
    ``create_task`` of a long runner can be collected mid-flight, and nothing
    else tracks it, so the lifespan's finally cannot cancel it. That is how a
    shutdown mid-unload used to abandon the runner — in tests it kept polling
    (or holding an ``open_db`` connection) after the loop closed ("Event loop
    is closed"), in production it skipped the terminal row write and the port
    release (CI audit A1, #270).

    The set on ``app.state`` (initialised in ``app.main.lifespan``) is the
    strong reference; a finished task discards itself through the done
    callback, and the lifespan's finally cancels + gathers whatever is still
    running before the DB-using loops stop.
    """
    tasks: set[asyncio.Task[None]] = request.app.state.model_bg_tasks
    task = asyncio.create_task(coro)
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return task


# #256 (final-review finding, v2026.09.19.3): trust_remote_code is a persisted
# declaration that the target Hugging Face repo's Python may be executed by the
# warden, with the warden's own privileges -- able to read VW_JWT_SECRET, mint
# a session, or edit api_tokens / admin_audit directly.
#
# #264: the column never reached an engine (no --trust-remote-code is built for
# either backend), so the earlier framing here -- "nothing runs at REGISTER
# time, the code runs at LOAD time" -- named a mechanism that did not exist.
# Loading has never acted on this column. What did act on it was the warden's
# own proxy tokenizer, on /v1 traffic, for accounting; #264 stopped that too.
# The refusals below stay because the column is a stored grant an admin token
# must not be able to write, not because a load executes anything.
#
# That would make the session-only fence around admin-token management
# (docs/superpowers/specs/2026-09-19-admin-tokens-design.md) an API-level
# guardrail only, not real containment. Every refusal in this module is
# session-only -- an admin token is refused, a signed-in session is not -- and
# reuses app/auth/deps.py::refuse_session_only for the "is this a session?"
# check and the 403 shape; the two messages live there because the settings
# PATCH refuses with the same words.
#
# Three refusals here, not one: the body key, the merged template value, and a
# template create. The first pass at #256 guarded only the literal body key,
# which a template_id walked straight past -- and a builtin template already
# carries the flag (app/templates/registry.py).
#
# extra_env has exactly the same three doors, and #261's first pass made the
# same mistake in the other direction (it guarded the body key and the settings
# PATCH, but not the template prefill). All three now go through
# app/models/schemas.py::validate_extra_env_for_backend.

# In-process cache for discovery results. 60 s TTL mirrors the rationale in
# ``app.system.routes_gpus._ProbeCache``: short enough that an operator
# re-running Discover after fixing a token sees fresh data, long enough that
# the Add Model modal can refetch on selection changes without thrashing HF.
DISCOVERY_CACHE_TTL_SECONDS = 60.0


class _DiscoveryCache:
    """``(repo_id, revision)``-keyed in-process cache for discovery results.

    Same shape as ``_ProbeCache`` in ``app/system/routes_gpus.py`` — single
    asyncio.Lock guards both the cache read and the underlying fetch, so
    concurrent requests inside the TTL window collapse to one HfApi
    invocation per ``(repo_id, revision)`` pair. Errors are not cached so a
    transient HF outage doesn't poison the cache for 60 s.
    """

    def __init__(
        self,
        *,
        ttl: float = DISCOVERY_CACHE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl = ttl
        self._clock = clock
        self._lock = asyncio.Lock()
        self._cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self.invocations = 0  # exposed for tests

    async def get_or_fetch(
        self,
        key: tuple[str, str],
        fetch: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        async with self._lock:
            now = self._clock()
            # Self-bounding: prune entries older than 5*TTL on every access
            # so a long-lived process polling many distinct repo_ids doesn't
            # accumulate stale tuples forever. No separate sweeper task
            # needed — fresh accesses are the only thing that grows the dict.
            stale_cutoff = 5 * self._ttl
            self._cache = {k: v for k, v in self._cache.items() if (now - v[0]) <= stale_cutoff}
            entry = self._cache.get(key)
            if entry is not None and (now - entry[0]) < self._ttl:
                return entry[1]
            self.invocations += 1
            value = await fetch()
            self._cache[key] = (now, value)
            return value


def _get_discovery_cache(request: Request) -> _DiscoveryCache:
    cache = getattr(request.app.state, "discovery_cache", None)
    if cache is None:
        cache = _DiscoveryCache()
        request.app.state.discovery_cache = cache
    return cache


def _gen_id() -> str:
    return secrets.token_hex(8)


@router.get("/templates")
async def list_model_templates(request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        return [template_to_dict(t) for t in await template_store.list_templates(db)]


@router.post("/templates", status_code=201)
async def create_template(
    body: TemplateCreate, request: Request, _user: str = Depends(require_jwt)
):
    from app.templates.registry import ModelTemplate

    # #256 / I1 -- refuse before any write. A template is a register-time
    # prefill, so a saved trust_remote_code template is a stored instruction to
    # persist the flag on every model made from it; ``create_model`` refuses
    # the merged value as well, but a token must not be able to leave the
    # instruction lying around for a session to trip over either.
    #
    # The same function register and the settings PATCH call, driven by the
    # policy table's SESSION_TO_SET columns rather than by a hand-written `if`
    # per route -- which is how this door was left open in #256's first pass.
    # A template is not a row, so it does not go through `apply_model_change`;
    # the rules its model-shaped fields must satisfy come from sharing
    # ModelSpec's constrained types (app/models/schemas.py::TemplateCreate).
    refuse_session_to_set(principal_of(request), {"trust_remote_code": body.trust_remote_code})

    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        # #170: the try-stack "save working combo" flow sends a minimal body
        # (id/label/hf_repo/engine) plus the live ``model_id`` whose combo was
        # just validated. Source the model's ACTUAL tuning from that row so the
        # saved template reproduces what worked — an AWQ single-GPU combo keeps
        # its --enforce-eager + gpu_memory_utilization=0.92 instead of silently
        # falling back to the schema defaults (extra_args=[], gpu_mem=0.9) and
        # OOMing on re-instantiation. Explicit body fields still win over the
        # live row (mirrors create_model's body>row precedence).
        live = await ModelRepo(db).get(body.model_id) if body.model_id else None
        extra_args = (
            list(body.extra_args) if body.extra_args else (list(live.extra_args) if live else [])
        )
        # #286: the layout lives in the columns; a template that restated it in
        # extra_args would 422 on every register made from it.
        if parallel_flag_values(extra_args):
            raise HTTPException(422, detail=PARALLEL_FLAGS_REFUSAL)
        gpu_mem = (
            body.gpu_memory_utilization
            if "gpu_memory_utilization" in body.model_fields_set
            else (live.gpu_memory_utilization if live else body.gpu_memory_utilization)
        )

        dp = (
            body.data_parallel_size
            if "data_parallel_size" in body.model_fields_set
            else (live.data_parallel_size if live else body.data_parallel_size)
        )

        t = ModelTemplate(
            id=body.id,
            label=body.label,
            hf_repo=body.hf_repo,
            hf_revision=body.hf_revision,
            dtype=body.dtype,
            max_model_len=body.max_model_len,
            tensor_parallel_size=body.tensor_parallel_size,
            gpu_memory_utilization=gpu_mem,
            trust_remote_code=body.trust_remote_code,
            extra_args=extra_args,
            extra_env=dict(body.extra_env),
            engine=None
            if body.engine is None
            else EngineSpec(
                channel=body.engine.channel,
                vllm_version=body.engine.vllm_version,
                image=body.engine.image,
            ),
            source="user",
            data_parallel_size=dp,
        )
        await template_store.save_user_template(db, t)
    return {"id": body.id, "source": "user"}


@router.delete("/templates/{template_id}", status_code=204)
async def delete_template(template_id: str, request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        try:
            await template_store.delete_user_template(db, template_id)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
    return None


@router.get("/discover")
async def discover_model_repo(
    request: Request,
    repo_id: str,
    revision: str = "main",
    _user: str = Depends(require_jwt),
):
    """List files + config.json summary for an HF Hub model repo (#84).

    Stage 1 of the two-stage Add Model wizard. Returns a stable wire shape
    that ``app.models.discovery.DiscoveryResult`` defines; the FE selects a
    file from ``files`` and posts a normal ``POST /api/models`` after.

    ``config`` is a fixed projection of ``config.json`` — ``hidden_size``,
    ``num_hidden_layers``, ``num_attention_heads``, ``num_key_value_heads``,
    ``max_position_embeddings``, ``torch_dtype`` (the set #82 commits to),
    ``quantization_config`` (#176), and the KV-shape keys ``head_dim``,
    ``sliding_window`` and ``layer_types``. Anything else from ``config.json``
    stays opaque so the VRAM-fit math has a stable contract.

    Gated repos silently reuse ``data_dir/hf-token`` (CTO decision in #84) —
    we do not prompt the user for a second confirmation. Failures map to
    typed envelopes:

    - HF 401/403 → HTTP 401 ``{error_code: "auth_required", ...}``
    - HF 404    → HTTP 404 ``{error_code: "repo_not_found", ...}``
    - other     → HTTP 502 with a sanitized message
    """
    settings = request.app.state.settings
    cache = _get_discovery_cache(request)

    async def _fetch() -> dict[str, Any]:
        token = await load_hf_token(settings)
        result = await discover_repo_files(repo_id, revision, token)
        return result.to_dict()

    try:
        return await cache.get_or_fetch((repo_id, revision), _fetch)
    except DiscoveryAuthRequired as e:
        # Gated/private repo and the operator's stored token (if any) isn't
        # sufficient. The FE will surface "auth required" UI; the operator
        # then updates the token in Settings — no inline prompt.
        raise HTTPException(
            401,
            detail={
                "error_code": "auth_required",
                "message": "HuggingFace Hub requires authentication for this repo "
                "(gated or private). Update the HF token in Settings.",
                "repo_id": repo_id,
                "revision": revision,
            },
        ) from e
    except DiscoveryNotFound as e:
        raise HTTPException(
            404,
            detail={
                "error_code": "repo_not_found",
                "message": f"HuggingFace repo '{repo_id}' (revision '{revision}') not found.",
                "repo_id": repo_id,
                "revision": revision,
            },
        ) from e
    except Exception as e:  # noqa: BLE001
        logger.exception("discover_repo_files failed for %s@%s", repo_id, revision)
        # Sanitised message — never leak the raw HF stack trace to the FE.
        raise HTTPException(
            502,
            detail={
                "error_code": "discovery_failed",
                "message": "HuggingFace Hub request failed; check connectivity and try again.",
                "repo_id": repo_id,
                "revision": revision,
            },
        ) from e


def _effective_file_size(filename: str, files: list[dict[str, Any]]) -> int:
    """Return the byte count we classify against for ``filename``.

    For single-file weights (single safetensors, GGUF, pytorch_model.bin)
    that's the file's own size. For a safetensors shard we sum every shard
    that matches the shard glob — see ``shard_glob_for``. ``files`` is the
    discovery payload's file list.
    """
    glob = shard_glob_for(filename)
    if glob is None:
        for f in files:
            if f["filename"] == filename:
                return int(f["size"] or 0)
        return 0
    total = 0
    for f in files:
        if fnmatch.fnmatch(f["filename"], glob):
            total += int(f["size"] or 0)
    return total


# Weights kinds a repo can offer, in the order we would pick one when the
# caller names no file. safetensors first because that is what vLLM loads by
# default; a shard is a fine stand-in for its whole set, because
# ``_effective_file_size`` re-aggregates the glob anyway.
_WEIGHTS_KIND_PREFERENCE = ("safetensors_single", "safetensors_sharded", "pytorch_bin")


def _default_weights_filename(files: list[dict[str, Any]]) -> str | None:
    """The one file a fit verdict is obviously about, or None if ambiguous.

    A normal HF repo carries exactly one weights format, so asking the caller
    to name a file is asking them to repeat what discovery already knows --
    which is why ``POST /api/models`` makes ``filename`` optional. GGUF repos
    are the exception: they publish many INDEPENDENT quantisations side by
    side (Q4_K_M, Q8_0, ...) that fit very differently, so picking one for the
    caller would answer a question they did not ask. Those still have to name
    a file, and the 422 below says so.
    """
    for kind in _WEIGHTS_KIND_PREFERENCE:
        candidates = [f for f in files if f.get("kind") == kind]
        if candidates:
            # Deterministic: the first shard by name, not "whichever the Hub
            # listed first", so the same repo always yields the same verdict.
            return str(min(candidates, key=lambda f: f["filename"])["filename"])
    return None


class FitPreviewRequest(BaseModel):
    """Ask whether a candidate model fits on the selected GPUs.

    ``hf_repo`` and ``filename`` deliberately match ``POST /api/models``:
    these two endpoints describe the same model moments apart in the Add
    Model flow, and they used to disagree on both -- ``repo_id`` here vs
    ``hf_repo`` there, and ``filename`` required here vs optional there. A
    caller who wrote the create body and then tried the pre-check got a bare
    ``Field required`` naming a field they had never heard of.

    ``repo_id`` remains accepted for the existing frontend and any client
    written against the old shape; exactly one of the two must be given.
    """

    # The create endpoint's spelling, and the one the docs use.
    hf_repo: str | None = Field(default=None, min_length=1)
    # The original spelling. Kept working; not documented for new callers.
    repo_id: str | None = Field(default=None, min_length=1)
    revision: str = "main"
    # Optional, as on POST /api/models. Omit it and the repo's weights file is
    # resolved from discovery; a GGUF repo has no single answer, so naming one
    # is required there (see _default_weights_filename).
    filename: str | None = Field(default=None, min_length=1)
    gpu_indices: list[int] = Field(..., min_length=1)
    max_batch_size: int = Field(default=1, ge=1, le=64)
    gpu_memory_utilization: float = Field(0.9, gt=0, le=1.0)
    # Which engine the verdict is about. Defaults to vLLM so an older client
    # that omits it gets exactly the behaviour it got before. `gpu_memory_
    # utilization` is IGNORED for a backend that declares its own
    # `vram_cap_fraction`, because for that backend the operator's number
    # corresponds to no engine flag -- see BackendCapabilities.
    backend: str = DEFAULT_BACKEND
    # Allow the FE to override max_model_len for the math; when None we fall
    # back to ``config.max_position_embeddings`` (the natural ceiling).
    max_model_len: int | None = Field(default=None, gt=0)
    # N identical replicas, each on len(gpu_indices) // N GPUs (#286). The verdict
    # is for ONE replica: weights are replicated, not sharded across replicas.
    data_parallel_size: int = Field(default=1, ge=1)

    @property
    def repo(self) -> str:
        """The repo id, from whichever spelling the caller used."""
        return self.hf_repo or self.repo_id or ""

    @model_validator(mode="after")
    def _exactly_one_repo_field(self) -> FitPreviewRequest:
        if self.hf_repo and self.repo_id and self.hf_repo != self.repo_id:
            raise ValueError("give either hf_repo or repo_id, not both with different values")
        if not self.repo:
            raise ValueError("hf_repo is required")
        return self


class FitPreviewBreakdown(BaseModel):
    total_vram: int
    weights_budget: int
    kv_reserve: int
    file_size: int
    ratio: float
    dtype_bytes: int
    max_model_len_used: int
    # Data-parallel layout the verdict was computed for (#286).
    replicas: int = 1
    gpus_per_replica: int = 1


class FitPreviewResponse(BaseModel):
    verdict: Literal["green", "yellow", "orange", "red"]
    breakdown: FitPreviewBreakdown
    recommended_max_model_len: int | None = None
    warnings: list[str] = Field(default_factory=list)


_MIB = 1024 * 1024


@router.post("/fit-preview", response_model=FitPreviewResponse)
async def fit_preview(
    body: FitPreviewRequest,
    request: Request,
    _user: str = Depends(require_jwt),
) -> FitPreviewResponse:
    """Predict whether a candidate weights file will fit on the selected GPUs.

    Calls the shipped ``discover_repo_files`` to grab file sizes + ``config.json``,
    sums VRAM across the selected GPUs from the live ``/api/system/gpus``
    probe, then runs the math in ``app/models/fit.py``. The verdict +
    breakdown drive colour-coded rows in the Add Model wizard (dev-2, #86).

    The shard-aggregation rule (``_effective_file_size``) keeps multi-part
    safetensors honest: pick any shard and we classify against the whole
    shard set, not the 4 GB slice.
    """
    settings = request.app.state.settings
    if len(body.gpu_indices) % body.data_parallel_size != 0:
        raise HTTPException(
            422,
            detail={
                "error_code": "data_parallel_invalid",
                "message": (
                    f"data_parallel_size={body.data_parallel_size} must divide "
                    f"len(gpu_indices)={len(body.gpu_indices)}"
                ),
                "gpu_count": len(body.gpu_indices),
                "data_parallel_size": body.data_parallel_size,
            },
        )
    cache = _get_discovery_cache(request)
    warnings: list[str] = []
    # One name for the repo from here down, whichever spelling arrived.
    repo = body.repo

    async def _fetch() -> dict[str, Any]:
        token = await load_hf_token(settings)
        result = await discover_repo_files(repo, body.revision, token)
        return result.to_dict()

    try:
        discovery = await cache.get_or_fetch((repo, body.revision), _fetch)
    except DiscoveryAuthRequired as e:
        raise HTTPException(
            401,
            detail={
                "error_code": "auth_required",
                "message": "HuggingFace Hub requires authentication for this repo "
                "(gated or private). Update the HF token in Settings.",
                "repo_id": repo,
                "revision": body.revision,
            },
        ) from e
    except DiscoveryNotFound as e:
        raise HTTPException(
            404,
            detail={
                "error_code": "repo_not_found",
                "message": f"HuggingFace repo '{repo}' (revision '{body.revision}') not found.",
                "repo_id": repo,
                "revision": body.revision,
            },
        ) from e
    except Exception as e:  # noqa: BLE001
        logger.exception("fit-preview discovery failed for %s@%s", repo, body.revision)
        raise HTTPException(
            502,
            detail={
                "error_code": "discovery_failed",
                "message": "HuggingFace Hub request failed; check connectivity and try again.",
                "repo_id": repo,
                "revision": body.revision,
            },
        ) from e

    files = discovery["files"]
    # `filename` is optional, matching POST /api/models. Resolve it from
    # discovery when the caller left it out; a GGUF repo publishes several
    # independent quantisations, so there the caller must still choose.
    filename = body.filename or _default_weights_filename(files)
    if filename is None:
        raise HTTPException(
            422,
            detail={
                "error_code": "filename_required",
                "message": (
                    f"repo '{repo}' offers no single weights file to size — "
                    "name one in `filename`. GGUF repos publish several "
                    "independent quantisations that fit very differently, so "
                    "there is no safe default."
                ),
                "repo_id": repo,
                "revision": body.revision,
                "candidates": sorted(
                    f["filename"]
                    for f in files
                    if f.get("kind")
                    in ("gguf", "safetensors_single", "safetensors_sharded", "pytorch_bin")
                ),
            },
        )
    file_size = _effective_file_size(filename, files)
    if file_size == 0:
        # Either the filename wasn't in the repo or all matched siblings had
        # null size metadata. Either way the verdict isn't meaningful — fail
        # explicit rather than return a misleading green row.
        raise HTTPException(
            422,
            detail={
                "error_code": "filename_not_found",
                "message": f"filename '{filename}' not found in repo "
                f"'{repo}' (or had no size metadata).",
                "repo_id": repo,
                "revision": body.revision,
                "filename": filename,
            },
        )

    config = discovery.get("config") or {}
    # Best-effort defaults when config.json is missing or incomplete. We log
    # a warning so the FE can surface that the math is degraded rather than
    # silently returning a "green" verdict that hides missing inputs.
    hidden_size = int(config.get("hidden_size") or 0)
    num_hidden_layers = int(config.get("num_hidden_layers") or 0)
    num_attention_heads = int(config.get("num_attention_heads") or 0)
    num_kv_heads = int(config.get("num_key_value_heads") or num_attention_heads or 0)
    max_pos_emb = int(config.get("max_position_embeddings") or 0)
    torch_dtype = config.get("torch_dtype")
    dtype_bytes = dtype_bytes_from_torch_dtype(torch_dtype)

    # KV shape. `head_dim` is authoritative when declared; kv_reserve_bytes
    # derives it only when it is absent.
    declared_head_dim = config.get("head_dim")
    head_dim = int(declared_head_dim) if declared_head_dim else None

    # Interleaved sliding-window attention, counted from the EXPLICIT
    # per-layer declaration only. A model that implies sliding attention some
    # other way keeps the all-full-attention estimate, which over-counts --
    # the safe direction.
    layer_types = config.get("layer_types")
    sliding_layers = 0
    if isinstance(layer_types, list):
        sliding_layers = sum(1 for t in layer_types if t == "sliding_attention")
    raw_window = config.get("sliding_window")
    sliding_window = int(raw_window) if raw_window else None
    if sliding_layers and not sliding_window:
        # Layers say they slide but the window is missing: charge them the
        # full context rather than inventing a width.
        sliding_layers = 0

    config_complete = bool(
        hidden_size and num_hidden_layers and num_attention_heads and num_kv_heads
    )
    if not config_complete:
        warnings.append(
            "config_incomplete: missing one of hidden_size, num_hidden_layers, "
            "num_attention_heads, num_key_value_heads — KV math degraded to zero "
            "reserve, verdict may be optimistic"
        )

    # GPU VRAM is reported by nvidia-smi in MiB; multiply to bytes for the
    # math. Re-use the existing live probe cache (same one used by
    # ``/api/system/gpus``) so we don't double-shell nvidia-smi.
    from app.system.routes_gpus import probe_cache  # noqa: PLC0415

    cache_gpu = probe_cache(request.app.state)
    snap = await cache_gpu.get()
    vram_by_index = {g.index: g.memory_total_mib * _MIB for g in snap.gpus}
    missing = [i for i in body.gpu_indices if i not in vram_by_index]
    if missing:
        raise HTTPException(
            422,
            detail={
                "error_code": "gpu_index_missing",
                "message": f"gpu_indices {missing} not present in nvidia-smi probe",
                "available": sorted(vram_by_index.keys()),
                "probe_error": snap.probe_error,
            },
        )
    replicas = body.data_parallel_size
    gpus_per_replica = len(body.gpu_indices) // replicas
    # One replica holds a full copy of the weights on its own slice of the GPUs,
    # so the VRAM the math sees is the SMALLEST replica's, not the selection's
    # average share. The row stores gpu_indices sorted and vLLM hands rank r the
    # r-th consecutive group of the visible devices, so replicas are consecutive
    # groups of the sorted indices.
    ordered = sorted(body.gpu_indices)
    total_vram = min(
        sum(vram_by_index[i] for i in ordered[r * gpus_per_replica : (r + 1) * gpus_per_replica])
        for r in range(replicas)
    )
    if replicas > 1:
        warnings.append(
            f"data_parallel: weights are replicated on each of {replicas} replicas; "
            f"verdict is per replica ({gpus_per_replica} GPU{'s' if gpus_per_replica != 1 else ''})"
        )

    # max_model_len falls back to config.max_position_embeddings when the
    # caller didn't override it. Both can be zero in degraded scenarios; in
    # that case KV reserve is also zero and the verdict reflects only
    # weight footprint.
    max_model_len_used = body.max_model_len or max_pos_emb or 0

    kv_reserve = 0
    if config_complete and max_model_len_used > 0:
        kv_reserve = kv_reserve_bytes(
            hidden_size=hidden_size,
            num_layers=num_hidden_layers,
            num_kv_heads=num_kv_heads,
            num_attention_heads=num_attention_heads,
            max_model_len=max_model_len_used,
            dtype_bytes=dtype_bytes,
            max_batch_size=body.max_batch_size,
            head_dim=head_dim,
            sliding_layers=sliding_layers,
            sliding_window=sliding_window,
        )

    # Backend-aware VRAM cap. A backend that declares a `vram_cap_fraction`
    # has no operator-set utilisation flag, so its declared value wins;
    # otherwise the operator's `gpu_memory_utilization` is a real engine cap
    # and is honoured. `registry.get` raises UnknownBackendError rather than
    # falling back, which is the same contract Supervisor.load relies on.
    try:
        caps = registry.get(body.backend).capabilities
    except Exception:
        raise HTTPException(
            422,
            detail={
                "error_code": "unknown_backend",
                "message": f"unknown backend {body.backend!r}",
            },
        ) from None
    cap_fraction = (
        caps.vram_cap_fraction
        if caps.vram_cap_fraction is not None
        else body.gpu_memory_utilization
    )

    budget = weights_budget_bytes(total_vram, cap_fraction, kv_reserve)
    verdict = classify_fit(file_size, budget)
    # Float-zero-denominator safe: classify_fit returns "red" when budget<=0.
    ratio = (file_size / budget) if budget > 0 else float("inf")

    rec: int | None = None
    if verdict in ("orange", "red") and config_complete:
        rec = recommend_max_model_len(
            hidden_size=hidden_size,
            num_layers=num_hidden_layers,
            num_kv_heads=num_kv_heads,
            num_attention_heads=num_attention_heads,
            total_vram=total_vram,
            gpu_memory_utilization=body.gpu_memory_utilization,
            file_size=file_size,
            dtype_bytes=dtype_bytes,
            max_batch_size=body.max_batch_size,
        )
        # Cap the recommendation at the model's own max_position_embeddings —
        # there's no point recommending a context longer than the trained
        # one even if VRAM allows it. ``or None`` keeps the field absent
        # when max_pos_emb is missing.
        if rec is not None and max_pos_emb > 0:
            rec = min(rec, max_pos_emb)

    is_gguf = filename.lower().endswith(".gguf")
    if is_gguf:
        warnings.append(
            "gguf_dequant_peak: actual VRAM during weight load may spike to "
            "~2x file size briefly before settling"
        )

    # --- Capability check (#176) ------------------------------------------
    # Cross the WEAKEST selected GPU's compute capability with the candidate's
    # quant/dtype and append human-readable warnings (emulated FP8, unsupported
    # bf16/fp4, …) to the SAME warnings list. Warn, never block.
    #
    # The min across the tensor-parallel group gates what the whole group can
    # run — one Turing card in a pair of Amperes still blocks bf16. None values
    # (driver didn't report compute_cap) are skipped; if every selected GPU is
    # None the min is None and capability_warnings() returns [].
    cap_by_index = {g.index: g.compute_cap for g in snap.gpus}
    selected_caps: list[float] = [
        cap for i in body.gpu_indices if (cap := cap_by_index.get(i)) is not None
    ]
    min_compute_cap = min(selected_caps) if selected_caps else None

    quant_method: str | None = None
    quant_cfg = config.get("quantization_config")
    if isinstance(quant_cfg, dict):
        quant_method = str(quant_cfg.get("quant_method") or "").lower() or None

    # GGUF is dequantized to fp16/bf16 at load, so for capability purposes it
    # behaves like a bf16 build regardless of its on-disk INT quant suffix —
    # classify it as bf16-compute (and ignore any stray config quant_method).
    cap_torch_dtype = "bfloat16" if is_gguf else torch_dtype
    cap_quant_method = None if is_gguf else quant_method
    warnings.extend(
        capability_warnings(
            min_compute_cap,
            torch_dtype=cap_torch_dtype,
            quant_method=cap_quant_method,
        )
    )

    return FitPreviewResponse(
        verdict=verdict,
        breakdown=FitPreviewBreakdown(
            total_vram=total_vram,
            weights_budget=budget,
            kv_reserve=kv_reserve,
            file_size=file_size,
            # JSON cannot encode inf; map the budget-overflow case to a
            # large-but-finite sentinel that the FE can detect.
            ratio=(ratio if ratio != float("inf") else 1e9),
            dtype_bytes=dtype_bytes,
            max_model_len_used=max_model_len_used,
            replicas=replicas,
            gpus_per_replica=gpus_per_replica,
        ),
        recommended_max_model_len=rec,
        warnings=warnings,
    )


@router.post("", status_code=201)
async def create_model(body: ModelCreate, request: Request, _user: str = Depends(require_jwt)):
    """Register a model.

    The body is merged with ``template_id``'s template (explicit body fields
    win) and the MERGED row is written through
    ``app/models/writer.py::apply_model_change``, which is the one place an
    operator-facing path writes a ``ModelRow``. Everything this route still does
    itself is a DERIVATION, not a rule: reading the template, defaulting a field
    from it, and resolving an engine channel + version to an image.

    That split is the #262/#265 fix. This route used to carry the only complete
    copy of the ruleset, so the settings PATCH, ``try_stack`` and stress-apply
    each re-derived whatever their author remembered; and the merge point itself
    was a row producer with no ruleset at all, which is how a ``template_id``
    became a one-request way past the ``trust_remote_code`` refusal (#256/I1)
    and past the ``extra_env`` allowlist (#261).

    Answers: 400 for a GPU the host does not permit or an unsupported engine
    channel, 403 ``session_only`` for an admin token setting
    ``trust_remote_code``, 404 for an unknown ``template_id``, 409 for a taken
    ``served_model_name``, 422 for a value that breaks a rule.
    """
    principal = principal_of(request)
    # #256 -- refuse before any write, and before any DB work at all for the
    # obvious case. ModelCreate.trust_remote_code defaults to False, so a True
    # value here came from the body explicitly setting it. The EFFECTIVE value
    # after the template merge is refused by the writer (I1): that is the check
    # that actually matters, this one just answers the common case without
    # opening the database.
    refuse_session_to_set(principal, {"trust_remote_code": body.trust_remote_code})

    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        # Merge template (if any) → effective config. Explicit body fields win.
        tpl = None
        if body.template_id:
            tpl = await template_store.get_template(db, body.template_id)
            if tpl is None:
                raise HTTPException(404, f"template '{body.template_id}' not found")

        hf_repo = body.hf_repo or (tpl.hf_repo if tpl else None)
        if not hf_repo:
            raise HTTPException(400, "hf_repo is required (directly or via template_id)")
        hf_revision = (
            body.hf_revision if body.hf_repo else (tpl.hf_revision if tpl else body.hf_revision)
        )
        dtype = body.dtype if body.dtype is not None else (tpl.dtype if tpl else None)
        max_model_len = (
            body.max_model_len
            if body.max_model_len is not None
            else (tpl.max_model_len if tpl else None)
        )
        gpu_mem = (
            body.gpu_memory_utilization
            if "gpu_memory_utilization" in body.model_fields_set
            else (tpl.gpu_memory_utilization if tpl else body.gpu_memory_utilization)
        )
        trust = (
            body.trust_remote_code
            if "trust_remote_code" in body.model_fields_set
            else (tpl.trust_remote_code if tpl else body.trust_remote_code)
        )
        extra_args = (
            list(body.extra_args) if body.extra_args else (list(tpl.extra_args) if tpl else [])
        )
        # #286: replicas come from the template unless the body states them.
        data_parallel_size = (
            body.data_parallel_size
            if "data_parallel_size" in body.model_fields_set
            else (tpl.data_parallel_size if tpl else body.data_parallel_size)
        )
        # `model_fields_set`, not truthiness, so an explicit `extra_env: {}`
        # means "none, whatever the template says" -- the same precedence
        # `gpu_memory_utilization` and `trust_remote_code` use above. With the
        # truthiness test an empty dict fell through to the template's, which
        # left the merged-value refusal with no operator escape: a vLLM
        # template registered as llamacpp could only be rescued by supplying a
        # non-empty, backend-legal dict. The builtin `gpt-oss-20b` carries
        # extra_env, so that was reachable without creating a template at all.
        extra_env = (
            dict(body.extra_env)
            if "extra_env" in body.model_fields_set
            else (dict(tpl.extra_env) if tpl else {})
        )

        # Backend axis: explicit body > template > the registry default.
        # Templates have no backend field in sub-project B, so getattr keeps
        # this a pass-through until one gains it.
        backend = body.backend or getattr(tpl, "backend", None) or DEFAULT_BACKEND

        # Engine axis: explicit body > template.engine > None (legacy path).
        #
        # #215 — a pin that arrives ONLY from the template, on a driver that
        # cannot swap the engine image (the in-container subprocess driver,
        # what production runs), would persist a row that Supervisor.load then
        # refuses with EnginePinUnsupported: a model created from such a
        # template could never load. Drop the template's engine axis in that
        # case. A pin the body itself states is the operator's explicit call:
        # it keeps today's behaviour, and the load-time refusal still reports
        # it instead of silently discarding it (the #177 guard). The
        # capability is read from the RUNNING driver, not the settings string,
        # with the same defensive default Supervisor.load uses: unknown/test
        # stand-in drivers are treated as capable.
        body_states_engine_axis = bool(
            body.engine_channel or body.engine_vllm_version or body.engine_image
        )
        supervisor = getattr(request.app.state, "supervisor", None)
        driver = getattr(supervisor, "_driver", None)
        driver_swaps_image = getattr(driver, "supports_engine_image", True)
        if (
            not body_states_engine_axis
            and not driver_swaps_image
            and tpl is not None
            and tpl.engine is not None
        ):
            eng_channel = None
            eng_version = None
            eng_image = None
        else:
            eng_channel = body.engine_channel or (
                tpl.engine.channel if tpl and tpl.engine else None
            )
            eng_version = body.engine_vllm_version or (
                tpl.engine.vllm_version if tpl and tpl.engine else None
            )
            eng_image = body.engine_image or (tpl.engine.image if tpl and tpl.engine else None)
        if eng_channel and eng_version:
            try:
                eng_image = resolve_image(eng_channel, eng_version, image=eng_image)
            except UnsupportedChannelError as e:
                raise HTTPException(400, str(e)) from e

        model_id = _gen_id()
        # One call, and every rule the merged row must satisfy is applied to the
        # merged row: the session-only fence on `trust_remote_code`, the
        # per-backend `extra_env` allowlist, every bound and slug pattern,
        # `tensor_parallel_size` against `len(gpu_indices)`, the GPU allowlist,
        # and the `served_model_name` uniqueness pre-check that answers 409
        # instead of letting SQLite raise.
        await apply_model_change(
            db,
            principal=principal,
            current=None,
            model_id=model_id,
            changes={
                "served_model_name": body.served_model_name,
                "hf_repo": hf_repo,
                "hf_revision": hf_revision,
                "gpu_indices": body.gpu_indices,
                # Unstated width is re-derived against the MERGED replica count
                # (``ModelCreate`` already derived it against the body's own).
                "tensor_parallel_size": body.tensor_parallel_size
                if "tensor_parallel_size" in body.model_fields_set
                else None,
                "data_parallel_size": data_parallel_size,
                "dp_affinity_enabled": body.dp_affinity_enabled,
                "dp_spill_threshold": body.dp_spill_threshold,
                "thinking_policy": body.thinking_policy,
                "prompt_shaping": body.prompt_shaping,
                "kv_store": body.kv_store,
                "kv_store_weight": body.kv_store_weight,
                "reasoning_budget": body.reasoning_budget,
                "reasoning_budget_mode": body.reasoning_budget_mode,
                "reasoning_effort_budgets": body.reasoning_effort_budgets,
                "cache_tier": body.cache_tier,
                "cache_min_tokens": body.cache_min_tokens,
                "cache_max_gb": body.cache_max_gb,
                "dtype": dtype,
                "max_model_len": max_model_len,
                "gpu_memory_utilization": gpu_mem,
                "trust_remote_code": trust,
                "extra_args": extra_args,
                "extra_env": extra_env,
                "filename": body.filename,
                "parallelism_strategy": body.parallelism_strategy,
                "max_batch_size": body.max_batch_size,
                "hf_config_repo": body.hf_config_repo,
                "tokenizer_repo": body.tokenizer_repo,
                "engine_channel": eng_channel,
                "engine_vllm_version": eng_version,
                "engine_image": eng_image,
                # Sub-project B. Templates carry no backend field yet, so this
                # is a straight pass-through of the body's default; it is merged
                # here anyway, with the same "explicit body wins" rule as
                # hf_repo, so sub-project C does not have to find this site
                # again.
                "backend": backend,
                "engine_settings": body.engine_settings,
                # Sub-project C (migration 0028). llama.cpp only; templates have
                # no field for either, so both are straight body pass-throughs.
                "mmproj_filename": body.mmproj_filename,
                "n_gpu_layers": body.n_gpu_layers,
                # Capability flags. Tri-state and usually omitted; the wizard
                # leaves them NULL so app/chat2/catalog.py can auto-detect.
                "supports_tools": body.supports_tools,
                "supports_vision": body.supports_vision,
                "supports_reasoning": body.supports_reasoning,
            },
        )
    if body.kv_store != "off":
        policy_sync.request_sync(request.app.state)  # a new owner and its weight
    return {"id": model_id, "served_model_name": body.served_model_name, "status": "registered"}


@router.get("", response_model=ModelList)
async def list_models(request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        rows = await ModelRepo(db).list_all()
    # Both read paths serialise through app/models/serialisation.py. They used
    # to hand-build their dicts, which is how migrations 0027/0028 could persist
    # `backend`, `mmproj_filename` and `n_gpu_layers` correctly while both
    # responses dropped all three -- surfacing to the operator as
    # "Engine: vllm" on a model that was running llama-server.
    return {"models": [model_summary(r, settings.hf_cache_dir) for r in rows]}


# ---------------------------------------------------------------------------
# Load-progress (Task 6)
# ---------------------------------------------------------------------------
#
# ``GET /api/models/load-progress`` MUST be registered before the
# ``/{model_id}`` routes: FastAPI matches paths in registration order, and
# ``load-progress`` would otherwise be captured by ``/{model_id}`` and look up
# a model row with id "load-progress" (404).  The per-model endpoint
# ``GET /api/models/{model_id}/load-progress`` sits after ``/{model_id}`` and is
# matched by its longer, more specific path.


def _load_progress_layout(dp_size: int, tp: int | None) -> str | None:
    """Format the parallelism layout string for the progress snapshot.

    ``"N replicas × TPm"`` when dp_size > 1, ``"TPm"`` for a single engine with
    tp > 1, else ``None``.  ``tp`` comes from the model row's
    ``tensor_parallel_size`` (the tracker knows dp_size but not TP).
    """
    if dp_size > 1 and tp is not None and tp > 0:
        return f"{dp_size} replicas × TP{tp}"
    if tp is not None and tp > 1:
        return f"TP{tp}"
    return None


def _read_usual_sync(
    db_path: Any, model_id: str, fingerprint: str
) -> tuple[float | None, dict[Step, float]]:
    """Read usual load times from the DB using a short-lived read-only sync
    connection.

    Called from ``_run_load`` via :func:`asyncio.to_thread` so the blocking
    sqlite3 read runs off the event loop. The connection is opened read-only
    (``mode=ro``) with a 5 s ``busy_timeout`` (bounded — usual times are a
    nicety, not a reason to delay a load). Any failure returns ``(None, {})``;
    the caller's ``to_thread`` wrapper also catches so a locked or missing DB
    never fails the load.

    The sync connection is used rather than :func:`open_db` (aiosqlite) because
    aiosqlite spawns its own thread and the ``TestClient`` harness runs a
    single event loop that can deadlock when an aiosqlite connection is opened
    inside a background ``_run_load`` task before ``wait_for_health`` returns.
    A plain ``sqlite3`` read in WAL mode is lock-free for readers and does not
    need a thread of its own; ``to_thread`` keeps it off the loop anyway.
    """
    import sqlite3  # noqa: PLC0415

    uri = f"file:{db_path}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5)
    except sqlite3.Error:
        # Missing or locked DB — usual times are a nicety, never a reason
        # to fail a load.
        return None, {}
    try:
        conn.execute("PRAGMA busy_timeout = 5000")
        rows = conn.execute(
            "SELECT total_s, steps_json FROM model_load_history "
            "WHERE model_id = ? AND fingerprint = ? "
            "ORDER BY finished_at DESC, id DESC LIMIT 5",
            (model_id, fingerprint),
        ).fetchall()
    except sqlite3.Error:
        return None, {}
    finally:
        conn.close()
    if not rows:
        return None, {}
    totals = [r[0] for r in rows]
    step_values: dict[Step, list[float]] = {}
    for _, steps_json in rows:
        try:
            raw = json.loads(steps_json)
        except (json.JSONDecodeError, TypeError):
            continue
        for key, val in raw.items():
            try:
                step = Step(key)
            except ValueError:
                continue
            step_values.setdefault(step, []).append(float(val))
    usual_total = median(totals)
    usual_steps = {step: median(vals) for step, vals in step_values.items() if vals}
    return usual_total, usual_steps


async def _fill_usual(
    tracker: LoadTracker,
    db_path: Any,
    model_id: str,
    fingerprint: str,
    still_current: Callable[[], bool],
) -> None:
    """Read usual load times off the event loop and set them on ``tracker``.

    Runs as a background task beside the watcher; the load path never awaits
    it. A failed read leaves the tracker's usual values as None (no usual bars,
    no ready-by time) and never reaches the load. If a newer load has
    superseded this one by the time the read lands, the values are dropped.
    """
    try:
        total, steps = await asyncio.to_thread(_read_usual_sync, db_path, model_id, fingerprint)
    except Exception:  # noqa: BLE001 — usual times are a nicety, never fatal
        logger.warning("load-history usual lookup failed for %s", model_id, exc_info=True)
        return
    if not still_current():
        return
    tracker.usual_total_s = total
    tracker.usual = steps


def _usual_for(tracker: LoadTracker) -> dict[Step, float] | None:
    """Return the tracker's per-step usual durations, or None when empty.

    Filled from ``LoadHistoryRepo.usual`` at load start and passed into the
    tracker's ``usual``; the route reads it back here so the snapshot's
    per-step ``usual_s`` reaches the API.
    """
    usual = getattr(tracker, "usual", None)
    return usual if usual else None


async def _snapshot_for(
    request: Request,
    model_id: str,
    tracker: LoadTracker,
    verdict: Verdict | None,
) -> LoadProgressOut:
    """Build a :class:`LoadProgressOut` for one tracker, deriving the layout's
    TP size from the model row when the tracker cannot."""
    now = time.monotonic()
    now_wall = datetime.now(UTC)
    # usual_total_s: from the history lookup at load start (stored on the
    # tracker). None when no history exists yet.
    usual_total_s = getattr(tracker, "usual_total_s", None)
    usual_steps = _usual_for(tracker)
    await _gpu_mem_total_once(request, model_id, tracker)
    snap = build_snapshot(tracker, verdict, now, usual_total_s, usual_steps, now_wall)
    # The tracker knows dp_size but not TP; derive TP from the model row.
    tp = await _tensor_parallel_for(request, model_id)
    snap["layout"] = _load_progress_layout(tracker.dp_size, tp)
    return LoadProgressOut(**snap)


async def _gpu_mem_total_once(request: Request, model_id: str, tracker: LoadTracker) -> None:
    """Fill ``tracker.gpu_mem_total_mib`` on the first snapshot, then never again.

    The total is the summed ``memory_total_mib`` over the model's
    ``gpu_indices``. It is only a sum when EVERY index is present in the probe
    snapshot: a partial miss leaves it None rather than a short total. A failed
    probe also leaves it None and sets ``gpu_mem_probed``, so a failure is not
    retried on every poll. The flag is set before the first await, so two
    polls racing on a new tracker probe once.
    """
    if tracker.gpu_mem_probed:
        return
    tracker.gpu_mem_probed = True
    found, total = await _gpu_mem_total(request, model_id)
    if found:
        tracker.gpu_mem_total_mib = total


async def _gpu_mem_total(request: Request, model_id: str) -> tuple[bool, int | None]:
    """The summed ``memory_total_mib`` over the model's ``gpu_indices`` from the
    GPU probe cache: ``(True, total)`` when every index is in the probe (a zero
    sum is ``None``), ``(False, None)`` otherwise (no row, no GPUs, a partial
    miss, a probe error). Never raises."""
    settings = request.app.state.settings
    try:
        async with open_db(settings.db_path) as db:
            row = await ModelRepo(db).get(model_id)
        if row is None or not row.gpu_indices:
            return False, None
        from app.system.routes_gpus import probe_cache  # noqa: PLC0415

        cache_gpu = probe_cache(request.app.state)
        snap = await cache_gpu.get()
        vram_by_index = {g.index: g.memory_total_mib for g in snap.gpus}
        if any(i not in vram_by_index for i in row.gpu_indices):
            return False, None
        return True, sum(vram_by_index[i] for i in row.gpu_indices) or None
    except Exception:  # noqa: BLE001 — a poll must not 500 on a probe error
        logger.debug("load-progress GPU capacity probe failed for %s", model_id, exc_info=True)
        return False, None


# Behind lmw (MR4b-2) the progress registry lives in lmw: the routes read its
# raw snapshots and add what the Python routes add on top of
# ``build_snapshot``: ``layout`` from the model row, and the GPU capacity, probed
# once per load (model id, generation) as ``_gpu_mem_total_once`` does.


def _lmw_gpu_totals(request: Request) -> dict[tuple[str, Any], int | None]:
    totals = getattr(request.app.state, "lmw_load_gpu_totals", None)
    if totals is None:
        totals = {}
        request.app.state.lmw_load_gpu_totals = totals
    return totals


async def _lmw_snapshot_out(request: Request, raw: dict[str, Any]) -> LoadProgressOut | None:
    """``LoadProgressOut`` for one raw snapshot from lmw; ``None`` (logged) for
    one that does not make a snapshot, so a poll never 500s on it."""
    try:
        snap = dict(raw)
        model_id = str(snap["model_id"])
        generation = snap.pop("generation", None)
        dp_size = snap.pop("dp_size", 1)
        totals = _lmw_gpu_totals(request)
        key = (model_id, generation)
        if key not in totals:
            # The flag before the first await, so two polls of a new load probe once.
            for old in [k for k in totals if k[0] == model_id]:
                del totals[old]
            totals[key] = None
            found, total = await _gpu_mem_total(request, model_id)
            if found:
                totals[key] = total
        snap["vitals"] = {**snap["vitals"], "gpu_mem_total_mib": totals.get(key)}
        tp = await _tensor_parallel_for(request, model_id)
        snap["layout"] = _load_progress_layout(
            dp_size if isinstance(dp_size, int) and not isinstance(dp_size, bool) else 1, tp
        )
        return LoadProgressOut(**snap)
    except Exception:  # noqa: BLE001 — a poll must not 500 on a bad snapshot
        logger.warning("lmw load-progress snapshot did not parse: %r", raw, exc_info=True)
        return None


async def _tensor_parallel_for(request: Request, model_id: str) -> int | None:
    """Look up the model row's ``tensor_parallel_size`` for the layout string.

    Returns ``None`` when the model row is missing (e.g. deleted mid-load) so
    the layout degrades to ``None`` rather than 500ing the poll.
    """
    settings = request.app.state.settings
    try:
        async with open_db(settings.db_path) as db:
            row = await ModelRepo(db).get(model_id)
    except Exception:  # noqa: BLE001 — a poll must not 500 on a DB error
        return None
    return row.tensor_parallel_size if row else None


@router.get("/load-progress", response_model=list[LoadProgressOut])
async def list_load_progress(
    request: Request, _user: str = Depends(require_jwt)
) -> list[LoadProgressOut]:
    """All active model loads, for the dashboard cards.

    Returns one :class:`LoadProgressOut` per model with a live load in flight.
    Empty list when nothing is loading.  The layout's TP size is derived per
    model from its row; a deleted-mid-load model degrades to ``layout=None``.
    """
    if behind_lmw(getattr(request.app.state, "supervisor", None)):
        try:
            raws = await lmw_internal.load_progress_all()
        except lmw_internal.Unavailable:
            return []  # as with no load in flight
        lmw_out: list[LoadProgressOut] = []
        for raw in raws:
            one = await _lmw_snapshot_out(request, raw)
            if one is not None:
                lmw_out.append(one)
        return lmw_out
    reg: LoadProgressRegistry = request.app.state.load_progress
    active = reg.active()
    out: list[LoadProgressOut] = []
    for model_id in active:
        tracker = reg.get(model_id)
        if tracker is None:
            continue
        verdict = reg.verdict(model_id)
        out.append(await _snapshot_for(request, model_id, tracker, verdict))
    return out


@router.get("/{model_id}/load-progress", response_model=LoadProgressOut)
async def get_load_progress(
    model_id: str, request: Request, _user: str = Depends(require_jwt)
) -> LoadProgressOut:
    """One model's load progress, for the model detail page's loading screen.

    404 when no active load exists for ``model_id`` (the load has finished, was
    never started, or was superseded).  The snapshot is built by
    :func:`build_snapshot` and is total — it never raises mid-load.
    """
    if behind_lmw(getattr(request.app.state, "supervisor", None)):
        try:
            raw = await lmw_internal.load_progress(model_id)
        except lmw_internal.Unavailable:
            raw = None  # as with no load in flight
        one = await _lmw_snapshot_out(request, raw) if raw is not None else None
        if one is None:
            raise HTTPException(404, "no active load")
        return one
    reg: LoadProgressRegistry = request.app.state.load_progress
    tracker = reg.get(model_id)
    if tracker is None:
        raise HTTPException(404, "no active load")
    verdict = reg.verdict(model_id)
    return await _snapshot_for(request, model_id, tracker, verdict)


@router.get("/{model_id}", response_model=ModelOut)
async def get_model(model_id: str, request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        row = await ModelRepo(db).get(model_id)
    if not row:
        raise HTTPException(404, "not found")
    return model_detail(row, settings.hf_cache_dir)


@router.post("/{model_id}/try-stack", status_code=201)
async def try_stack(
    model_id: str,
    body: TryStackRequest,
    request: Request,
    _user: str = Depends(require_jwt),
):
    """Pin an engine channel + version on a model and open a try-stack attempt.

    The engine axis is written through
    ``app/models/writer.py::apply_model_change`` (#265). It used to be a raw
    ``UPDATE models``, which made this a row producer with no ruleset: it wrote
    ``engine_image`` verbatim -- ``resolve_image`` returns an explicit ``image``
    unchanged -- onto a row the supervisor then hands to ``containers.run``, and
    it would do it to a model that was currently serving. Now it is the same
    write every other operator path makes: 409 if the model is loaded (unload
    first, because a pinned image only takes effect on the next load anyway),
    422 if the resulting row breaks a rule.

    ``resolve_image`` stays here: it is a derivation, not a rule.
    """
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        repo = ModelRepo(db)
        row = await repo.get(model_id)
        if not row:
            raise HTTPException(404, "not found")
        try:
            image = resolve_image(body.channel, body.vllm_version, image=body.image)
        except UnsupportedChannelError as e:
            raise HTTPException(400, str(e)) from e
        await apply_model_change(
            db,
            principal=principal_of(request),
            current=row,
            changes={
                "engine_channel": body.channel,
                "engine_vllm_version": body.vllm_version,
                "engine_image": image,
            },
        )
        attempt_id = _gen_id()
        await StackAttemptRepo(db).insert(
            StackAttemptRow(
                id=attempt_id,
                model_id=model_id,
                channel=body.channel,
                vllm_version=body.vllm_version,
                image=image,
                result="pending",
                error=None,
                category=None,
                suggested_next=None,
            )
        )
    return {"attempt_id": attempt_id, "image": image}


@router.get("/{model_id}/try-stack")
async def list_try_stack(model_id: str, request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        rows = await StackAttemptRepo(db).list_for_model(model_id)
    return {
        "attempts": [
            {
                "id": r.id,
                "channel": r.channel,
                "vllm_version": r.vllm_version,
                "image": r.image,
                "result": r.result,
                "error": r.error,
                "category": r.category,
                "suggested_next": r.suggested_next,
                "created_at": r.created_at,
            }
            for r in rows
        ]
    }


@router.post("/{model_id}/try-stack/{attempt_id}")
async def record_try_stack_result(
    model_id: str,
    attempt_id: str,
    body: TryStackResult,
    request: Request,
    _user: str = Depends(require_jwt),
):
    settings = request.app.state.settings
    category = None
    suggestion = None
    if body.result == "failed":
        c = classify(body.error or "")
        category = c.category
        suggestion = c.suggestion
    async with open_db(settings.db_path) as db:
        repo = StackAttemptRepo(db)
        if not await repo.get(attempt_id):
            raise HTTPException(404, "attempt not found")
        suggested_next = {"suggestion": suggestion} if suggestion else None
        await repo.set_result(attempt_id, body.result, body.error, category, suggested_next)
    return {"result": body.result, "category": category, "suggestion": suggestion}


@router.get("/{model_id}/suggest-config")
async def suggest_model_config(
    model_id: str,
    request: Request,
    _user: str = Depends(require_jwt),
) -> dict[str, Any]:
    """Return a suggested starting-point configuration for ``model_id``.

    Heuristics live in :func:`app.models.suggest.suggest_config` — see
    that module for the full rationale. The endpoint deliberately reads
    from the live discovery cache (config.json + file list) and the
    live GPU probe; both are best-effort and degrade gracefully when
    nvidia-smi is unavailable or the HF Hub is offline (the heuristic
    falls back to ``None`` for any field it can't suggest).

    NEVER auto-applied. The response carries an explicit ``disclaimer``
    field so a downstream consumer that auto-applies the values ignores
    a contract red flag (#113).
    """
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        row = await ModelRepo(db).get(model_id)
    if not row:
        raise HTTPException(404, "not found")

    # Discovery — uses the same cache the fit-preview route built up so
    # repeated visits during a wizard session don't re-hit HF.
    cache = _get_discovery_cache(request)

    async def _fetch() -> dict[str, Any]:
        token = await load_hf_token(settings)
        result = await discover_repo_files(row.hf_repo, row.hf_revision, token)
        return result.to_dict()

    discovery: dict[str, Any] = {}
    try:
        discovery = await cache.get_or_fetch((row.hf_repo, row.hf_revision), _fetch)
    except (DiscoveryAuthRequired, DiscoveryNotFound):
        # Degrade gracefully — return a suggestion with whatever we know
        # (gmu only). The wizard surfaces the discovery failure
        # separately via the existing discovery endpoint.
        discovery = {"files": [], "config": None}
    except Exception:  # noqa: BLE001
        logger.warning(
            "suggest-config discovery failed for %s@%s — degrading to " "config-less suggestion",
            row.hf_repo,
            row.hf_revision,
        )
        discovery = {"files": [], "config": None}

    config = discovery.get("config")
    filenames = [f["filename"] for f in discovery.get("files") or []]

    # Live VRAM probe — same cache the fit-preview route uses so we
    # share a single nvidia-smi shell-out per probe window. When the
    # probe is unavailable we fall through with ``total_vram_bytes=0``;
    # the heuristic tolerates that (gmu is independent of total VRAM).
    from app.system.routes_gpus import probe_cache  # noqa: PLC0415

    cache_gpu = probe_cache(request.app.state)
    snap = await cache_gpu.get()
    vram_by_index = {g.index: g.memory_total_mib * _MIB for g in snap.gpus}
    total_vram_bytes = sum(vram_by_index.get(i, 0) for i in (row.gpu_indices or []))

    suggestion = suggest_config(
        hf_repo=row.hf_repo,
        config=config,
        total_vram_bytes=total_vram_bytes,
        filenames=filenames,
    )
    return suggestion.to_dict()


class EffectiveArgvResponse(BaseModel):
    """Envelope for ``GET /api/models/{id}/effective-argv``."""

    argv: list[str] = Field(
        ...,
        description=(
            "The exact argv that the supervisor would invoke for this row at "
            "next load, INCLUDING argv[0] and its subcommand (for the vLLM "
            "backend, ``vllm serve``). Includes overrides resolved from "
            "extra_args, parallelism_strategy, GGUF quant tag, etc."
        ),
    )


# Placeholder port used purely so the backend produces a stable argv for
# display. The real port comes from PortAllocator at load time; surfacing
# 10000 here is a tell to the operator that the argv is for preview only.
_EFFECTIVE_ARGV_PREVIEW_PORT = 10000


@router.get("/{model_id}/effective-argv", response_model=EffectiveArgvResponse)
async def get_effective_argv(
    model_id: str,
    request: Request,
    _user: str = Depends(require_jwt),
) -> EffectiveArgvResponse:
    """Return the argv that ``vllm serve`` would be invoked with for this model.

    Asks the row's backend for a :class:`~app.runtime.backends.LaunchPlan`
    against the persisted row exactly as the supervisor would at load time,
    so the returned argv includes argv[0] and its subcommand, using a
    fixed placeholder port (the real port comes from the supervisor's
    PortAllocator at load time and would jitter on every refresh).
    Includes ``extra_args``, parallelism flag, GGUF quant tag, tokenizer
    override, etc. — i.e. every transformation that turns the curated
    columns + opaque ``extra_args`` list into a final argv.

    This is read-only and side-effect-free; the FE shows it in a
    faux-terminal panel so the operator can verify what the next
    ``Load`` will actually run before clicking. Refreshed by the FE on
    every settings change so the diff highlight shows which args moved.
    """
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        row = await ModelRepo(db).get(model_id)
    if not row:
        raise HTTPException(404, "not found")
    # #211 — pass the configured driver so the preview keeps its promise of
    # showing "exactly as the supervisor would at load time". The bind host is
    # driver-dependent now (loopback for local, 0.0.0.0 for docker), so a
    # preview that omitted this would render --host 127.0.0.1 on a docker
    # deployment and disagree with what actually launches. Display-only.
    try:
        backend = registry.get(getattr(row, "backend", None))
    except registry.UnknownBackendError:
        why = registry.missing_engine_reason(getattr(row, "backend", None))
        status = 503 if registry.modules_unavailable() else 422
        raise HTTPException(status, why or "engine not installed") from None
    driver_name = getattr(settings, "engine_driver", "local")
    # The preview shows the argv this row would ACTUALLY launch with, which for
    # llama.cpp includes the resolved -m path. If the file is not pulled yet,
    # say so rather than 500-ing: the preview is a diagnostic and an operator
    # will reach for it precisely when a row will not load.
    # Same capability gate as Supervisor.load, and for the same reason: a vLLM
    # preview must not scan the model cache. This route is a read-only
    # diagnostic, so it would be an especially poor place to acquire a
    # filesystem failure mode.
    resolved = None
    if backend.capabilities.needs_local_model_path:
        try:
            resolved = resolve_model_paths(row, hf_cache_dir=settings.hf_cache_dir)
        except ModelFileNotFound as exc:
            raise HTTPException(409, str(exc)) from None
    plan_row = row
    try:
        kv_kwargs = await asyncio.to_thread(kv_launch_kwargs, settings, row)
    except KvTierUnsupported as exc:
        raise HTTPException(409, str(exc)) from None
    except KvRevisionUnresolved:
        # The load would run with the tier off; show that argv.
        plan_row, kv_kwargs = without_kv(row), {}
    try:
        # Off the loop: a module's plan asks lmw over HTTP.
        plan = await asyncio.to_thread(
            functools.partial(
                backend.plan,
                plan_row,
                port=_EFFECTIVE_ARGV_PREVIEW_PORT,
                bind_host=backend.bind_host(driver_name),
                resolved=resolved,
                engine_driver=driver_name,
                **kv_kwargs,
            )
        )
    except registry.ModulePlanRefused as exc:  # lmw refused it: the row's settings
        raise HTTPException(422, str(exc)) from None
    except RuntimeError as exc:  # a module's plan: lmw unreachable
        raise HTTPException(503, str(exc)) from None
    return EffectiveArgvResponse(argv=plan.argv)


@router.post("/{model_id}/pull", status_code=202)
async def trigger_pull(
    model_id: str,
    request: Request,
    force: bool = False,
    _user: str = Depends(require_jwt),
):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        row = await ModelRepo(db).get(model_id)
        if not row:
            raise HTTPException(404, "not found")
        if row.status not in ("registered", "failed", "pulled"):
            raise HTTPException(409, f"cannot pull from status '{row.status}'")
    if pull_is_running(model_id):
        # The row can still read 'registered' for a moment after a pull
        # starts (a double-click, or the boot-time resume of an interrupted
        # pull); run_pull would ignore a second run, so say so.
        raise HTTPException(409, "a pull of this model is already running")
    _spawn_background(request, run_pull(model_id, settings, force=force))
    return {"status": "pulling", "force": force}


@router.get("/{model_id}/pull/progress")
async def stream_pull_progress(model_id: str, request: Request, _user: str = Depends(require_jwt)):
    """Server-Sent Events stream of pull progress.

    Emits one JSON event per second with {status, bytes, total, last_error}.
    Terminates when the row leaves 'pulling'/'registered' (sends a final
    event so the FE can react), or when the client disconnects.
    """
    settings = request.app.state.settings
    key = stream_key(request)

    async def gen():
        # Registered for logout / revoke, and an admin token re-checked while
        # the stream is open (app/auth/stream_guard.py).
        async with guard_stream(request, key):
            while True:
                if await request.is_disconnected():
                    return
                async with open_db(settings.db_path) as db:
                    row = await ModelRepo(db).get(model_id)
                if not row:
                    yield 'data: {"status": "missing"}\n\n'
                    return
                payload = json.dumps(
                    {
                        "status": row.status,
                        "bytes": row.pulled_bytes,
                        "total": row.pulled_total,
                        "last_error": row.last_error,
                    }
                )
                yield f"data: {payload}\n\n"
                if row.status not in ("pulling", "registered"):
                    return
                await asyncio.sleep(1.0)

    # Anti-buffering headers (X-Accel-Buffering, Cache-Control) — see
    # app.utils.sse.sse_headers and #50. Highest-UX-impact SSE endpoint:
    # this drives the live progress bar during the first model setup,
    # which is the operator's first impression of the app.
    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers=sse_headers(),
    )


@router.delete("/{model_id}", status_code=204)
async def delete_model(model_id: str, request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        row = await ModelRepo(db).get(model_id)
        if not row:
            raise HTTPException(404, "not found")
        if row.status in ACTIVE_STATUSES:
            raise HTTPException(409, f"cannot delete model in status '{row.status}'")
        # #349: which aliases lose this target, read before the drop, so the
        # operator hears of an emptied alias now and not from a client's 404.
        lost = [a for a in await ModelAliasRepo(db).list() if model_id in a.targets]
        await ModelRepo(db).delete(model_id)
        # An alias whose target is this row keeps the alias (the target list is
        # a list of model ids with no foreign key); drop just this id.
        await ModelAliasRepo(db).drop_target(model_id)
        # #273: the row's HF cache dir is only reclaimable once no OTHER row
        # references the same hf_repo — blobs are content-addressed and can
        # be shared across rows and revisions. Delete commits above, so this
        # sees exactly the survivors.
        remaining = await ModelRepo(db).list_by_repo(row.hf_repo)
    if kv_enabled(row):
        # The engine is gone already (an active row cannot be deleted); this drops any
        # owner the daemon still holds for the row, and its weight.
        await policy_sync.release_owner(getattr(request.app.state, "kv_store", None), model_id)
        policy_sync.request_sync(request.app.state)
    if not remaining:
        # row.hf_repo was validated as HfRepoId (one slash, no path
        # separators) at write time, so _safe_dirname cannot build a
        # multi-segment path. Both layouts (root and root/hub) handled by
        # the helper; a failed rmtree surfaces as 500 so the orphan stays
        # loud and retryable via the cache API.
        await asyncio.to_thread(
            _delete_repo_dirs, settings.hf_cache_dir, _safe_dirname(row.hf_repo)
        )
    headers: dict[str, str] = {}
    if lost:
        headers["X-LMW-Aliases-Affected"] = ",".join(a.name for a in lost)
        emptied = [a.name for a in lost if all(t == model_id for t in a.targets)]
        if emptied:
            headers["X-LMW-Aliases-Emptied"] = ",".join(emptied)
            logger.warning(
                "model %s deleted: alias(es) %s have no target left", row.served_model_name, emptied
            )
    return Response(status_code=204, headers=headers)


def _read_local_config(hf_cache_dir, repo: str) -> dict[str, Any]:
    """Read ``config.json`` from the LOCAL HF snapshot for ``repo``.

    LOAD-PATH RULE: no network. The model is already pulled, so its
    ``config.json`` is on disk. HF stores it under
    ``{hf_cache_dir}/models--{org}--{name}/snapshots/<rev>/config.json``
    (and possibly under a ``hub/`` parent — HF layout drift, mirrored from
    ``app/cache/scanner.py``). We pick the most-recently-modified snapshot
    that has a ``config.json`` (there is normally exactly one). Returns ``{}``
    on any miss / parse error — the preflight then fails OPEN, never blocks.
    """
    from pathlib import Path  # noqa: PLC0415

    safe = "models--" + repo.replace("/", "--")
    candidates = [Path(hf_cache_dir) / safe, Path(hf_cache_dir) / "hub" / safe]
    best: tuple[float, Path] | None = None
    for repo_dir in candidates:
        snaps = repo_dir / "snapshots"
        if not snaps.exists():
            continue
        try:
            for snap in snaps.iterdir():
                cfg = snap / "config.json"
                try:
                    mtime = cfg.stat().st_mtime
                except (FileNotFoundError, OSError):
                    continue
                if best is None or mtime > best[0]:
                    best = (mtime, cfg)
        except OSError:
            continue
    if best is None:
        return {}
    try:
        return json.loads(best[1].read_text())
    except (OSError, ValueError):
        return {}


async def _gather_preflight_inputs(
    settings, model: ModelRow, request: Request
) -> tuple[dict[str, Any], int, int]:
    """Gather the LOCAL inputs the KV-budget preflight needs.

    Returns ``(config, total_vram, weights_size)``. All three come from the
    local box only (on-disk snapshot + live GPU probe) — no HF network call on
    the load path. Any probe failure degrades to a zero/empty value so
    ``decide_preflight`` fails OPEN. Factored out as a single seam so the
    endpoint tests can patch it without standing up a GPU or an HF cache.
    """
    config = await asyncio.to_thread(_read_local_config, settings.hf_cache_dir, model.hf_repo)
    weights_size = await asyncio.to_thread(_snapshot_dir_size, settings.hf_cache_dir, model.hf_repo)

    from app.system.routes_gpus import probe_cache  # noqa: PLC0415

    cache_gpu = probe_cache(request.app.state)
    try:
        snap = await cache_gpu.get()
        vram_by_index = {g.index: g.memory_total_mib * _MIB for g in snap.gpus}
        total_vram = sum(vram_by_index.get(i, 0) for i in model.gpu_indices)
    except Exception:  # noqa: BLE001 — fail open, never block on a probe error
        logger.exception("preflight GPU probe failed for %s", model.id)
        total_vram = 0
    return config, total_vram, weights_size


def _read_engine_log_tail(settings, model_id: str, *, max_lines: int = 200) -> str:
    """Read THIS RUN's engine-log tail for ``model_id`` (at most ``max_lines``).

    The log lives at ``{settings.logs_dir}/{model_id}.log``. It is appended
    across every load attempt, so a plain last-``max_lines`` read straddles run
    boundaries and lets a PREVIOUS attempt's traceback be diagnosed as this
    attempt's cause — reported to the operator as a confident, specific and
    wrong answer that replaces the accurate generic message (#234). Drivers
    therefore stamp a run sentinel into the log at spawn and we start from the
    last one; ``tail_since_last_run`` falls back to the whole-tail behaviour for
    logs written before sentinels existed.

    Defensive: returns ``""`` if the file is missing or unreadable — the
    diagnostics parser then returns None and the caller keeps its generic
    ``last_error``.
    """
    log_path = settings.logs_dir / f"{model_id}.log"
    try:
        text = log_path.read_text(errors="replace")
    except (FileNotFoundError, OSError):
        return ""
    return tail_since_last_run(text, max_lines=max_lines)


# #274 — a health timeout whose log matches no known failure pattern (a
# genuine stall, e.g. a load hung capturing CUDA graphs) used to leave the
# operator the bare generic string. The raw tail is appended to it, bounded
# to this many characters, so one last_error read tells "still capturing"
# from "deadlocked" without shelling into the pod.
_HEALTH_TIMEOUT_TAIL_CHARS = 1500


def _bounded_log_tail(tail: str, limit: int = _HEALTH_TIMEOUT_TAIL_CHARS) -> str:
    """Last ``limit`` chars of an engine-log tail (``""`` when empty).

    A truncated tail is marked with a leading ellipsis so the operator knows
    the message carries the END of the log, not a summary of it.
    """
    tail = tail.strip()
    if not tail:
        return ""
    if len(tail) <= limit:
        return tail
    return "…" + tail[-limit:]


def _diagnose_or(settings, model_id: str, fallback: str, backend_name: str | None = None) -> str:
    """Return an actionable diagnosis from the engine-log tail, else ``fallback``.

    Used by the three load-failure paths (subprocess exit, health timeout,
    warmup failure) to upgrade the generic ``last_error`` into something the
    operator can act on when the engine log reveals a recognised failure mode
    (KV overflow, OOM, trust_remote_code). Never raises.

    Sub-project C: the grammar comes from the ROW'S BACKEND, because llama.cpp's
    failures are different failures with different strings. Routing every log
    through the vLLM grammar would at best say nothing and at worst produce a
    confident vLLM-flavoured explanation for a llama.cpp fault. ``None`` resolves
    to vLLM through registry.get -- decision D6, and exactly today's behaviour
    for a call site that has no row in scope.
    """
    try:
        tail = _read_engine_log_tail(settings, model_id)
        diag = registry.get(backend_name).diagnose(tail)
    except Exception:  # noqa: BLE001 — diagnostics must never mask the real failure
        logger.exception("engine-log diagnosis failed for %s", model_id)
        return fallback
    return diag.message if diag is not None else fallback


# A ``_diagnose_or`` fallback that can never equal a real diagnosis, so
# ``_engine_failure_suffix`` can tell "no recognised pattern" (the sentinel
# came back) from "here is the diagnosis" (a message string came back) by
# identity without a second flag.
_ENGINE_DIAGNOSIS_UNSET = "⟨engine-failure-sentinel⟩"


def _engine_failure_suffix(settings: Settings, model_id: str, backend_name: str | None) -> str:
    """The diagnosis (or bounded raw tail) a load failure appends after its
    base ``last_error`` message.  Returns ``""`` (nothing to add), ``"\\n<diagnosis>"``
    (a recognised failure pattern), or ``"\\n--- engine log tail (no recognised
    failure pattern) ---\\n<tail>"``.

    Read before the DB write and never raising: the give-up and load-failure
    handlers must not mask the failure being recorded with a diagnostics
    exception (``_diagnose_or`` already swallows).  The health-timeout path
    keeps its own inline #274 form rather than calling this, so its existing
    tests stay byte-stable.
    """
    diagnosed = _diagnose_or(settings, model_id, _ENGINE_DIAGNOSIS_UNSET, backend_name=backend_name)
    if diagnosed is not _ENGINE_DIAGNOSIS_UNSET:
        return "\n" + diagnosed
    tail = _bounded_log_tail(_read_engine_log_tail(settings, model_id))
    if tail:
        return f"\n--- engine log tail (no recognised failure pattern) ---\n{tail}"
    return ""


def _fatal_load_suffix(settings: Settings, model_id: str, backend_name: str | None) -> str:
    """What a FATAL give-up (the watcher saw the engine's own fatal-load line,
    ``Verdict.fatal``) appends after its base ``last_error``: ``"\\n<diagnosis>"``
    when the row's grammar recognises the log, then ``"\\n--- engine log tail
    ---\\n<tail>"`` (same 1500-char bound as #274) whenever there is a tail.
    Unlike ``_engine_failure_suffix`` the tail is kept even when a diagnosis
    matched: a fail-fast fires within seconds of the error, so the tail IS the
    engine's traceback, and it is what proves the early kill was warranted.
    Never raises (``_diagnose_or`` swallows; the tail reader is defensive).
    """
    out = ""
    diagnosed = _diagnose_or(settings, model_id, _ENGINE_DIAGNOSIS_UNSET, backend_name=backend_name)
    if diagnosed is not _ENGINE_DIAGNOSIS_UNSET:
        out += "\n" + diagnosed
    tail = _bounded_log_tail(_read_engine_log_tail(settings, model_id))
    if tail:
        out += f"\n--- engine log tail ---\n{tail}"
    return out


def _tracker_backend(model: object) -> str:
    """The backend a load tracker reports, D6: NULL or empty means the
    profile default (vLLM on linux, MLX on apple), read at call time."""
    return getattr(model, "backend", None) or registry.DEFAULT_BACKEND


async def start_engine(
    settings: Settings,
    sup: Supervisor,
    port_alloc: PortAllocator,
    model: ModelRow,
    port: int,
    overrides: dict[str, Any] | None = None,
    on_spawn: Callable[[int], None] | None = None,
    load_progress: LoadProgressRegistry | None = None,
    on_loaded: Callable[[LoadTracker], Awaitable[None]] | None = None,
) -> None:
    """Spawn an engine and drive it to `loaded`: health wait, warmup, status.

    Extracted from the load route so the engine watchdog restarts a crashed model
    through the EXACT same path a manual load takes. A copy would drift, and the
    watchdog would silently restore a model differently from how an operator
    loads it -- the two-implementations-one-fix bug this codebase keeps hitting.

    ``on_spawn`` (optional) is called with the generation this attempt actually
    spawned as, read right after a successful ``sup.load``. The watchdog passes
    a callback so it can learn which generation its restart owns and detect when
    a newer load has since superseded it (#278).

    ``load_progress`` (optional): the in-memory load-progress registry.  When
    passed, the stall-based watcher runs alongside the health wait and replaces
    the old wall-clock load deadline.  A give-up kills the engine and releases
    the GPUs (see ``on_give_up`` below).  When ``None`` (legacy callers, tests)
    the watcher is skipped and the health wait uses the policy's absolute cap
    as its timeout — no stall detection, no give-up kill.

    ``on_loaded`` (optional): called after the load succeeds with the tracker
    that recorded the step durations.  Task 7 will record load history there;
    until then it defaults to a no-op.
    """
    model_id = model.id
    load_overrides = overrides

    # --- Load history: compute fingerprint + start the usual-times read -----
    # The fingerprint covers backend, engine image/pin (or baked engine
    # version), repo, revision, filename, dtype, extra_args, GPU/parallel
    # layout, context, and VLLM_ env vars. The usual-times read runs off the
    # event loop via to_thread; the task is started here and awaited inside
    # _run_load AFTER the watcher is scheduled, so the to_thread yield does
    # not change the timing between watcher creation and the warmup probe.
    from app.runtime.supervisor import _resolve_engine_image  # noqa: PLC0415
    from app.runtime.variants import baked_engine_version  # noqa: PLC0415

    _engine_image = _resolve_engine_image(model)
    _baked_ver = None
    if _engine_image is None:
        _baked_ver = baked_engine_version(getattr(model, "backend", None))
    _fingerprint = load_fingerprint(model, _engine_image, baked_engine_version=_baked_ver)

    async def on_exit(rc: int) -> None:
        async with open_db(settings.db_path) as db:
            row = await ModelRepo(db).get(model_id)
            if row is not None and row.status in ("loaded", "loading"):
                was = row.status
                last_error = _diagnose_or(
                    settings,
                    model_id,
                    f"vllm subprocess exited unexpectedly (rc={rc})",
                    backend_name=getattr(row, "backend", None),
                )
                # Always carry the rc so operators can correlate with the log.
                if not last_error.endswith(f"(rc={rc})"):
                    last_error = f"{last_error} (rc={rc})"
                await ModelRepo(db).update_status(
                    model_id,
                    "failed",
                    last_error=last_error,
                )
                # Hand the watchdog a machine-readable reason to restart this.
                # Only a row that was actually SERVING earns an automatic
                # restart: a 'loading' row that never came up is usually a bad
                # config, and retrying that is a crash loop with a nicer name.
                #
                # This write is what makes recovery survive a diagnosis. The
                # 2026-08-18 outage was exactly this path: the engine died
                # seconds before the warden, on_exit wrote a diagnosed
                # last_error, and boot reconciliation then skipped the
                # already-'failed' row -- so the old string sentinel was never
                # written and nothing ever restarted it.
                if was == "loaded":
                    await ModelRepo(db).set_prior_status(model_id, "loaded")
                await RuntimeRepo(db).clear(model_id)
        # The supervisor returned the port before calling on_exit (verified finding #3); releasing
        # it again here could free a port a newer engine already holds.

    async def _run_load():
        # #278 — the generation this attempt started from, read before the spawn.
        # If a newer load bumps the generation (or takes over the running handle)
        # while this spawn is in flight, this attempt is superseded and must not
        # write 'failed' over the newer load's row.
        generation_at_start = sup.get_generation(model_id)
        try:
            await sup.load(model, port=port, on_exit=on_exit, overrides=load_overrides)
        except Exception as e:
            superseded = sup.get_generation(model_id) != generation_at_start or sup.is_running(
                model_id
            )
            if superseded:
                # A newer load owns model_id now (it bumped the generation or
                # registered a running handle while we were spawning). Writing
                # 'failed' here would clobber its row with this superseded
                # attempt's stale result, so drop the write. The newer load owns
                # the port; nothing to release.
                logger.warning(
                    "load of %s failed (%s) but a newer load already owns the model; "
                    "not writing 'failed' over its row",
                    model_id,
                    e,
                )
            else:
                async with open_db(settings.db_path) as db:
                    await ModelRepo(db).update_status(model_id, "failed", last_error=str(e))
                port_alloc.release(port)
            return
        # #275 root cause — this attempt's generation, read right after
        # sup.load() returns (nothing else can bump it before the next line
        # runs). Re-checked against get_generation() before every terminal
        # status write below: a mismatch means a newer load has since started
        # for model_id, and writing 'failed'/'loaded' here would clobber its
        # row with this superseded attempt's stale result.
        generation = sup.get_generation(model_id)
        if on_spawn is not None:
            on_spawn(generation)
        # Record the variant this engine was launched as (0036), so the token
        # page can name it. Bookkeeping: a failure here must not fail a load
        # that succeeded; the proxy then records it on the first request.
        get_variant = getattr(sup, "get_variant", None)
        variant = get_variant(model_id) if get_variant is not None else None
        if isinstance(variant, Variant):
            try:
                async with open_db(settings.db_path) as db:
                    await ModelVariantRepo(db).ensure(variant)
                mark_recorded(settings.db_path, variant.id)
            except Exception:  # noqa: BLE001
                logger.warning("could not record the variant of %s", model_id, exc_info=True)
        # The driver owns where the engine actually listens — loopback for
        # the in-container subprocess, the engine container's DNS name for
        # the docker driver. ``get_host`` returns None only if the engine
        # vanished between spawn and here; loopback is the safe fallback.
        host = sup.get_host(model_id) or "127.0.0.1"

        # --- Model load-progress watcher (2026-10-18) -----------------------
        # Replaces the old wall-clock load deadline (load_timeout_s × 3) with
        # a progress-aware stall policy: the watcher feeds engine log lines
        # and vital signs into a LoadTracker every 5 s, the StallPolicy
        # decides progressing/stalled/give_up, and on give-up the engine is
        # killed and the GPUs released (today it leaves them held).
        #
        # ``stop`` is set by ``on_give_up`` so ``wait_for_health`` returns
        # promptly instead of running out the policy's max_s deadline.
        # ``stop`` is also set when the engine dies (``alive`` returning
        # False already does that via wait_for_health's own loop).
        stop_event = asyncio.Event()
        policy = StallPolicy.from_settings(settings)
        backend_name = getattr(model, "backend", None)
        try:
            backend = registry.get(backend_name)
            health_path = backend.capabilities.health_path
        except Exception:  # noqa: BLE001 — registry failure is non-fatal here
            logger.debug("could not resolve backend health path for %s; /health", model_id)
            health_path = "/health"

        log_path = settings.logs_dir / f"{model_id}.log"
        follower = LogFollower(log_path)

        tracker = LoadTracker(
            model_id=model_id,
            generation=generation,
            backend=_tracker_backend(model),
            started_at=time.monotonic(),
            started_wall=datetime.now(UTC),
        )
        # The docker driver (it exposes ``stats``) never attributes GPU
        # memory; the local driver does once the engine's processes hold it.
        tracker.gpu_mem_supported = getattr(sup.driver, "stats", None) is None

        # ``still_current`` is the generation guard the watcher uses to stop
        # when a newer load supersedes this one.  Reading it live (not a
        # snapshot) is the point: the watcher must notice a supersession
        # that lands while it is running.
        def still_current() -> bool:
            return sup.get_generation(model_id) == generation

        async def _sample_vitals() -> VitalsSample:
            return await sample_vitals(
                pid=sup.get_pid(model_id),
                handle=sup.get_handle(model_id),
                driver=sup.driver,
                compute_apps=default_compute_apps,
            )

        # The give-up handler.  HAZARD: ``sup.unload(force=True)`` cancels
        # this load runner task (``self._load_runners``), and the watcher
        # runs as part of this same runner.  Awaiting ``unload`` from
        # inside the runner would cancel the very task executing it and
        # abort the teardown at its next await.  The required order:
        #   (1) re-check the generation (the watcher already did, but the
        #       unload task below races us);
        #   (2) write ``failed`` with the stall reason (only if still
        #       current);
        #   (3) set the stop event so ``wait_for_health`` returns;
        #   (4) schedule ``unload`` as a SEPARATE task so the runner's own
        #       cancellation cannot abort it — keep a reference so it is
        #       not garbage-collected and log its exception;
        #   (5) return.
        # See ``test_give_up_unload_survives_runner_cancellation``.
        _give_up_unload_tasks: set[asyncio.Task[None]] = set()

        async def on_give_up(verdict: Verdict) -> None:
            if sup.get_generation(model_id) != generation:
                return
            # Like the health-timeout path: surface WHY the engine stalled by
            # reading the engine-log tail (recognised failure pattern, else a
            # bounded raw slice) BEFORE the DB write, so one last_error read is
            # self-diagnosing. _diagnose_or swallows diagnostics exceptions, so
            # this never masks the give-up itself.
            last_error = f"{verdict.reason} — gave up; engine stopped and GPUs released"
            if verdict.fatal:
                # MLX fail-fast: the engine logged its own fatal load line and
                # will never serve. Diagnosis AND the bounded tail, so the
                # operator sees the engine's words, not only our reading of them.
                last_error += _fatal_load_suffix(
                    settings, model_id, getattr(model, "backend", None)
                )
            else:
                last_error += _engine_failure_suffix(
                    settings, model_id, getattr(model, "backend", None)
                )
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(
                    model_id,
                    "failed",
                    last_error=last_error,
                )
            stop_event.set()
            # Schedule the unload as a SEPARATE task so the runner's own
            # cancellation (which ``unload`` does to ``self._load_runners``)
            # cannot abort the teardown.  Keep a strong reference so the GC
            # does not drop it mid-flight, and log any exception.
            unload_task = asyncio.create_task(sup.unload(model_id, force=True))
            _give_up_unload_tasks.add(unload_task)

            def _drop_when_done(t: asyncio.Task[None]) -> None:
                _give_up_unload_tasks.discard(t)
                if t.cancelled():
                    return
                exc = t.exception()
                if exc is not None:
                    logger.error(
                        "give-up unload failed for %s: %s",
                        model_id,
                        exc,
                        exc_info=exc,
                    )

            unload_task.add_done_callback(_drop_when_done)

        # Run the watcher alongside the health wait.  The watcher is a
        # background task; the health wait is what the runner awaits.  When
        # the watcher returns (done, superseded, or gave up), the stop
        # event is set (for give-up) or the tracker is done (for success),
        # and the health wait returns.
        watcher_task: asyncio.Task[None] | None = None
        usual_task: asyncio.Task[None] | None = None
        try:
            if load_progress is not None:
                load_progress.start(tracker)
            registry_for_watcher = load_progress or LoadProgressRegistry()
            watcher_task = asyncio.create_task(
                watch_load(
                    tracker=tracker,
                    follower=follower,
                    sample=_sample_vitals,
                    policy=policy,
                    still_current=still_current,
                    on_give_up=on_give_up,
                    registry=registry_for_watcher,
                    interval_s=5.0,
                )
            )
            # Usual times are filled in the background and never awaited on the
            # load path: the read runs off the loop, and the load proceeds with
            # usual=None until (and unless) it lands.
            usual_task = asyncio.create_task(
                _fill_usual(tracker, settings.db_path, model_id, _fingerprint, still_current)
            )

            ok = await wait_for_health(
                port=port,
                host=host,
                timeout_s=policy.max_s,
                alive=lambda: sup.is_running(model_id),
                stop=stop_event,
                path=health_path,
            )
            # The watcher is done one way or another — cancel it if it has not
            # already returned (e.g. the health wait returned True before the
            # watcher noticed the tracker was done).  Swallow the cancellation
            # so it never surfaces as a task exception.

            if sup.get_generation(model_id) != generation:
                # #275 root cause — this load was force-unloaded out from under
                # us (Supervisor.unload cancels this task, but a cancellation
                # already in flight when wait_for_health returned can still land
                # here first). A newer load may already own model_id; writing
                # ANY terminal status below would clobber its row with this
                # superseded attempt's stale result. Nothing to release: unload()
                # already tore down the engine and the port for this generation.
                return
            if stop_event.is_set() and not ok:
                # The give-up handler already wrote ``failed`` and scheduled the
                # unload.  The health wait returned ``False`` because ``stop``
                # was set — NOT because of a genuine health timeout.  Do NOT
                # write again: that would clobber the stall reason with the
                # health-timeout message.  The unload task is already tearing
                # down the engine; nothing else to do here.
                return
            if not ok:
                # #282 — ``alive=False`` is also how wait_for_health now reports
                # a process that straight-up died (fails fast, does not wait out
                # the deadline). That is on_exit's story to tell: it already has
                # (or is about to, from the SAME exit event) write a diagnosed
                # crash message and the prior_status the restart sweep keys on.
                # Writing the generic timeout message here as well would race
                # on_exit's write and can clobber a correct diagnosis with a
                # useless one, or vice versa, for no benefit — nothing below is
                # specific to a genuine timeout once the process is confirmed gone.
                if not sup.is_running(model_id):
                    return
                # Subprocess is left running; operator must force-unload to
                # release GPUs. This is intentional (spec §"Load-route changes")
                # — auto-SIGTERM here was the original race trigger.
                # If the engine log reveals WHY it never came up (KV overflow, OOM,
                # trust_remote_code), surface that instead of the bare timeout.
                generic = "health timeout; subprocess still holding GPUs — force-unload to release"
                diagnosed = _diagnose_or(
                    settings,
                    model_id,
                    generic,
                    backend_name=getattr(model, "backend", None),
                )
                if diagnosed == generic:
                    # #274 — no known failure pattern in the log: the engine may
                    # be hung mid-load rather than crashed, and the bare generic
                    # string told the operator nothing. Append a bounded slice of
                    # the raw tail so the stall is self-diagnosing from
                    # last_error alone. A pattern-matched diagnosis (and the
                    # warmup-probe path) stays exactly as before.
                    tail = _bounded_log_tail(_read_engine_log_tail(settings, model_id))
                    last_error = (
                        f"{generic}\n"
                        f"--- engine log tail (no recognised failure pattern) ---\n"
                        f"{tail}"
                        if tail
                        else generic
                    )
                else:
                    last_error = (
                        f"{diagnosed} (subprocess still holding GPUs — force-unload to release)"
                    )
                async with open_db(settings.db_path) as db:
                    await ModelRepo(db).update_status(
                        model_id,
                        "failed",
                        last_error=last_error,
                    )
                return
            # --- warmup ---------------------------------------------------------
            tracker.mark_warmup_started(time.monotonic())
            await sup.mark_warming(model_id)
            probe_result = await warmup_probe(
                port=port,
                host=host,
                model_id=sup.get_engine_model_id(model_id) or model.served_model_name,
                timeout_s=settings.warmup_probe_timeout_s,
            )
            if stop_event.is_set():
                # The stall watcher gave up during warm-up: the give-up path already wrote
                # ``failed`` and scheduled the unload. Do not overwrite that result.
                return
            if sup.get_generation(model_id) != generation:
                # #275 — superseded while warming up; see the check above
                # wait_for_health for why neither the failure nor the success
                # write below may run for a generation that is no longer current.
                return
            if not probe_result.ok:
                # The probe failed — but the engine log may explain it crashed
                # mid-warmup (e.g. a deferred KV-cache allocation OOM). Prefer the
                # log diagnosis; fall back to the probe detail.
                generic = (
                    f"{probe_result.detail}; subprocess still holding "
                    f"GPUs — force-unload to release"
                )
                diagnosed = _diagnose_or(
                    settings,
                    model_id,
                    generic,
                    backend_name=getattr(model, "backend", None),
                )
                last_error = (
                    generic
                    if diagnosed == generic
                    else f"{diagnosed} (subprocess still holding GPUs — force-unload to release)"
                )
                async with open_db(settings.db_path) as db:
                    await ModelRepo(db).update_status(
                        model_id,
                        "failed",
                        last_error=last_error,
                    )
                return
            await sup.mark_ready(model_id)
            done_at = time.monotonic()
            tracker.mark_done(done_at)
            # #29 — persist health_ok=True now that the warmup probe has
            # actually served a request. Stats/status badges and any future
            # telemetry need to distinguish 'process up but never proved
            # serving' from 'process up and served at least one request'.
            # Both the upsert (creates the row with pid/port/started_at) and
            # the update_health (writes the health columns) MUST happen in
            # this success branch; the legacy code wrote only the upsert and
            # left health_ok stuck at its default 0.
            now_iso = datetime.now(UTC).isoformat()
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(model_id, "loaded")
                await RuntimeRepo(db).upsert(
                    model_id,
                    pid=sup.get_pid(model_id),
                    port=port,
                    started_at=now_iso,
                )
                await RuntimeRepo(db).update_health(model_id, True, now_iso)
            # Record load history so the next load of the same model + config
            # can show "usual" bars and a ready-by time. The total is the
            # wall-clock from load start to mark_done. Recording never fails
            # the load: LoadHistoryRepo.record is defensive, and this whole
            # block is wrapped in the try/except below.
            try:
                total_s = done_at - tracker.started_at
                async with open_db(settings.db_path) as hist_db:
                    await LoadHistoryRepo(hist_db).record(
                        model_id,
                        _fingerprint,
                        total_s,
                        tracker.step_durations(),
                    )
            except Exception:  # noqa: BLE001 — history must never fail a load
                logger.warning("load-history record failed for %s", model_id, exc_info=True)
            if on_loaded is not None:
                try:
                    await on_loaded(tracker)
                except Exception:  # noqa: BLE001 — a history-record failure must not fail the load
                    logger.warning("on_loaded hook failed for %s", model_id, exc_info=True)
        finally:
            if usual_task is not None and not usual_task.done():
                usual_task.cancel()
            if watcher_task is not None and not watcher_task.done():
                watcher_task.cancel()
            # Deterministic close of the follower's file handle so it is
            # released immediately when the watcher task is cancelled, rather
            # than waiting for GC.  Safe to call twice (the watcher may have
            # already closed it on a clean exit).
            follower.close()
            if load_progress is not None:
                load_progress.finish(model_id, generation)

    if behind_lmw(sup):
        # MR4b-2 — lmw runs the load after the spawn (health wait, watcher,
        # give-up decision); the Python branch above is the rollback
        # (VW_ENGINE_SPAWN=python).
        await _start_engine_lmw(
            settings,
            sup,
            port_alloc,
            model,
            port,
            load_overrides,
            on_spawn=on_spawn,
            on_exit=on_exit,
            fingerprint=_fingerprint,
        )
        return
    await _run_load()


# ---------------------------------------------------------------------------
# start_engine behind lmw (MR4b-2)
# ---------------------------------------------------------------------------
#
# Behind lmw the load runner lives in lmw (lmw/src/engine/load/runner.rs): the
# health wait, the log watcher, the vitals, the stall policy and the give-up
# decision run there from the spawn on, and lmw keeps the progress the two
# progress routes and the 503 estimate read. Python keeps everything before the
# spawn, the warm-up probe and every database write: it long-polls lmw's
# outcome and writes exactly what the Python branch of ``start_engine`` writes
# for the same event, in the same order, with the same texts.

# ``last_error`` when lmw's runner ended without an outcome while the engine
# still runs (no Python text covers it: the Python runner cannot die apart
# from its own task).
_LMW_STOPPED_WATCHING = (
    "lmw stopped watching the load; engine still running — force-unload to release"
)

# The detached calls a lmw load leaves behind (the give-up's force-unload, the
# ``load-end`` of its ``finally``): strong references, so the GC does not drop
# them mid-flight.
_lmw_background: set[asyncio.Task[None]] = set()


def _lmw_detach(coro: Coroutine[Any, Any, None], what: str, model_id: str) -> asyncio.Task[None]:
    task = asyncio.create_task(coro)
    _lmw_background.add(task)

    def _drop_when_done(t: asyncio.Task[None]) -> None:
        _lmw_background.discard(t)
        if t.cancelled():
            return
        exc = t.exception()
        if exc is not None:
            logger.error("%s failed for %s: %s", what, model_id, exc, exc_info=exc)

    task.add_done_callback(_drop_when_done)
    return task


async def _drain_lmw_background() -> None:
    """Wait for the detached calls of lmw loads (tests)."""
    while _lmw_background:
        await asyncio.wait(set(_lmw_background))


async def _lmw_runner_meta(settings: Settings, model: ModelRow, fingerprint: str) -> dict[str, Any]:
    """The load's ``meta.runner``: what the Python runner reads at the spawn,
    read here and sent with the load (Settings stays the one reader)."""
    model_id = model.id
    try:
        health_path = registry.get(getattr(model, "backend", None)).capabilities.health_path
    except Exception:  # noqa: BLE001 — registry failure is non-fatal here
        logger.debug("could not resolve backend health path for %s; /health", model_id)
        health_path = "/health"
    policy = StallPolicy.from_settings(settings)
    # The usual times, read before the load with today's query (a nicety: a
    # failure loads with none, as a failed background read does today).
    try:
        usual_total, usual_steps = await asyncio.to_thread(
            _read_usual_sync, settings.db_path, model_id, fingerprint
        )
    except Exception:  # noqa: BLE001 — usual times are a nicety, never fatal
        logger.warning("load-history usual lookup failed for %s", model_id, exc_info=True)
        usual_total, usual_steps = None, {}
    return {
        "health_path": health_path,
        "backend": _tracker_backend(model),
        "policy": {"warn_s": policy.warn_s, "give_up_s": policy.give_up_s, "max_s": policy.max_s},
        "usual_total_s": usual_total,
        "usual_steps": {step.value: float(v) for step, v in usual_steps.items()},
        "log_path": str(settings.logs_dir / f"{model_id}.log"),
        "gpu_indices": [int(i) for i in model.gpu_indices],
    }


async def _lmw_give_up(
    settings: Settings, sup: LmwSupervisor, model: ModelRow, generation: int, outcome: LoadOutcome
) -> None:
    """``on_give_up`` for a ``gave_up`` outcome: the generation re-check, the
    ``failed`` write with today's text, then the force-unload as a SEPARATE task
    (it cancels this load's runner task; see the Python branch's HAZARD note)."""
    model_id = model.id
    if sup.get_generation(model_id) != generation:
        return
    # Never raises, as today's watcher contained its on_give_up: a failure here
    # must not escape the load runner (watchdog._restart would see it).
    try:
        last_error = f"{outcome.reason} — gave up; engine stopped and GPUs released"
        if outcome.fatal:
            last_error += _fatal_load_suffix(settings, model_id, getattr(model, "backend", None))
        else:
            last_error += _engine_failure_suffix(
                settings, model_id, getattr(model, "backend", None)
            )
        async with open_db(settings.db_path) as db:
            await ModelRepo(db).update_status(
                model_id,
                "failed",
                last_error=last_error,
            )
        _lmw_detach(sup.unload(model_id, force=True), "give-up unload", model_id)
    except Exception:  # noqa: BLE001 — contained like the watcher's on_give_up
        logger.error("load-progress give-up handling failed for %s", model_id, exc_info=True)


async def _start_engine_lmw(
    settings: Settings,
    sup: LmwSupervisor,
    port_alloc: PortAllocator,
    model: ModelRow,
    port: int,
    load_overrides: dict[str, Any] | None,
    *,
    on_spawn: Callable[[int], None] | None,
    on_exit: Callable[[int], Awaitable[None]],
    fingerprint: str,
) -> None:
    """``start_engine``'s ``_run_load`` behind lmw; see the section note.

    ``on_loaded`` is not called here: lmw keeps the tracker (no caller passes
    one). Load history is recorded from lmw's ``ready`` answer."""
    model_id = model.id
    runner = await _lmw_runner_meta(settings, model, fingerprint)
    # #278 — as the Python branch.
    generation_at_start = sup.get_generation(model_id)
    try:
        await sup.load(model, port=port, on_exit=on_exit, overrides=load_overrides, runner=runner)
    except Exception as e:
        superseded = sup.get_generation(model_id) != generation_at_start or sup.is_running(model_id)
        if superseded:
            logger.warning(
                "load of %s failed (%s) but a newer load already owns the model; "
                "not writing 'failed' over its row",
                model_id,
                e,
            )
        else:
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(model_id, "failed", last_error=str(e))
            port_alloc.release(port)
        return
    # #275 — this attempt's generation; re-checked before every terminal write.
    generation = sup.get_generation(model_id)
    try:
        if on_spawn is not None:
            on_spawn(generation)
        variant = sup.get_variant(model_id)
        if isinstance(variant, Variant):
            try:
                async with open_db(settings.db_path) as db:
                    await ModelVariantRepo(db).ensure(variant)
                mark_recorded(settings.db_path, variant.id)
            except Exception:  # noqa: BLE001
                logger.warning("could not record the variant of %s", model_id, exc_info=True)
        host = sup.get_host(model_id) or "127.0.0.1"

        outcome = await sup.wait_load_outcome(model_id, generation)
        if outcome.kind == "stopped":
            # The engine exited (on_exit owns the message, #282), was unloaded,
            # or a newer load took the model (#275): nothing to write. Unless
            # the load is still this one and lmw says its engine still runs:
            # lmw's runner ended without a decision (a bug in lmw), and nothing
            # would ever move the row out of 'loading'.
            if (
                sup.get_generation(model_id) == generation
                and await sup.engine_still_running(model_id, generation) is True
            ):
                logger.warning(
                    "lmw stopped watching the load of %s (generation %s) while its "
                    "engine still runs; marking it failed",
                    model_id,
                    generation,
                )
                async with open_db(settings.db_path) as db:
                    await ModelRepo(db).update_status(
                        model_id,
                        "failed",
                        last_error=_LMW_STOPPED_WATCHING,
                    )
            return
        if outcome.kind == "gave_up":
            await _lmw_give_up(settings, sup, model, generation, outcome)
            return
        if sup.get_generation(model_id) != generation:
            return  # #275 — superseded; see the Python branch
        if outcome.kind == "health_timeout":
            if not sup.is_running(model_id):
                return  # #282 — on_exit's story to tell
            generic = "health timeout; subprocess still holding GPUs — force-unload to release"
            diagnosed = _diagnose_or(
                settings,
                model_id,
                generic,
                backend_name=getattr(model, "backend", None),
            )
            if diagnosed == generic:
                # #274 — the bounded raw tail.
                tail = _bounded_log_tail(_read_engine_log_tail(settings, model_id))
                last_error = (
                    f"{generic}\n"
                    f"--- engine log tail (no recognised failure pattern) ---\n"
                    f"{tail}"
                    if tail
                    else generic
                )
            else:
                last_error = (
                    f"{diagnosed} (subprocess still holding GPUs — force-unload to release)"
                )
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(
                    model_id,
                    "failed",
                    last_error=last_error,
                )
            return
        # --- warmup (outcome healthy) --------------------------------------
        await sup.mark_warming(model_id)
        # lmw's watcher runs on through the warm-up: a give-up there replaces
        # ``healthy``. Watched beside the probe so its write lands when it does
        # (today's on_give_up timing), not when the probe returns.
        gave_up = False

        async def _watch_give_up() -> None:
            nonlocal gave_up
            later = await sup.wait_load_outcome(model_id, generation, skip="healthy")
            if later.kind == "gave_up":
                gave_up = True
                await _lmw_give_up(settings, sup, model, generation, later)

        watch = asyncio.create_task(_watch_give_up())
        try:
            probe_result = await warmup_probe(
                port=port,
                host=host,
                model_id=sup.get_engine_model_id(model_id) or model.served_model_name,
                timeout_s=settings.warmup_probe_timeout_s,
            )
            if gave_up:
                # The give-up path wrote ``failed`` and scheduled the unload (or is
                # finishing that write): do not overwrite its result.
                await asyncio.wait({watch})
                return
        finally:
            if not watch.done():
                watch.cancel()
        if sup.get_generation(model_id) != generation:
            return  # #275 — superseded while warming up
        if not probe_result.ok:
            generic = (
                f"{probe_result.detail}; subprocess still holding "
                f"GPUs — force-unload to release"
            )
            diagnosed = _diagnose_or(
                settings,
                model_id,
                generic,
                backend_name=getattr(model, "backend", None),
            )
            last_error = (
                generic
                if diagnosed == generic
                else f"{diagnosed} (subprocess still holding GPUs — force-unload to release)"
            )
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(
                    model_id,
                    "failed",
                    last_error=last_error,
                )
            return
        times = await sup.mark_ready_times(model_id)
        # #29 — as the Python branch.
        now_iso = datetime.now(UTC).isoformat()
        async with open_db(settings.db_path) as db:
            await ModelRepo(db).update_status(model_id, "loaded")
            await RuntimeRepo(db).upsert(
                model_id,
                pid=sup.get_pid(model_id),
                port=port,
                started_at=now_iso,
            )
            await RuntimeRepo(db).update_health(model_id, True, now_iso)
        # Load history from lmw's ``ready`` answer (the tracker is in lmw).
        try:
            if times is None:
                logger.warning("lmw's ready answer for %s has no load times", model_id)
            else:
                steps: dict[Step, float] = {}
                for key, dur in times.step_durations.items():
                    try:
                        steps[Step(key)] = dur
                    except ValueError:
                        continue
                async with open_db(settings.db_path) as hist_db:
                    await LoadHistoryRepo(hist_db).record(
                        model_id,
                        fingerprint,
                        times.total_s,
                        steps,
                    )
        except Exception:  # noqa: BLE001 — history must never fail a load
            logger.warning("load-history record failed for %s", model_id, exc_info=True)
    finally:
        # Python's ``finally`` finishes its registry entry; behind lmw, the
        # runner of this generation is stopped and its progress dropped (a no-op
        # after ``ready``, a give-up or a removal). Detached, so a cancelled
        # runner (an unload, a shutdown) still sends it before the cancellation
        # propagates, and nothing here awaits it.
        _lmw_detach(sup.end_load(model_id, generation), "ending the lmw load", model_id)


@router.post("/{model_id}/load", status_code=202)
async def load_model(model_id: str, request: Request, _user: str = Depends(require_jwt)):
    settings = request.app.state.settings
    sup = request.app.state.supervisor
    port_alloc = request.app.state.port_allocator

    async with open_db(settings.db_path) as db:
        model = await ModelRepo(db).get(model_id)
        if not model:
            raise HTTPException(404, "not found")
        # #256 -- the row may predate the register-time refusal, so the flag is
        # checked here too rather than trusting that refusal ever ran for it.
        # #264: loading does NOT itself execute the repo's Python -- the column
        # is never emitted to the engine. This is a check on the stored grant,
        # defence in depth for a row that got the flag before #256 landed.
        if model.trust_remote_code:
            refuse_session_only(request, message=TRUST_REMOTE_CODE_LOAD_MESSAGE)
        if model.status not in ("pulled", "failed"):
            raise HTTPException(409, f"cannot load from status '{model.status}'")
        # Before the GPU checks and the claim: an engine module that is not installed
        # (or has only prereleases), or that this driver cannot run, cannot be loaded.
        why = registry.load_refusal(model.backend, getattr(settings, "engine_driver", "local"))
        if why is not None:
            raise HTTPException(503 if why == registry.MODULES_UNAVAILABLE_REASON else 422, why)
        allowed = (await SetupRepo(db).get()).draft.get("allowed_gpu_indices", [])
        if not set(model.gpu_indices).issubset(set(allowed)):
            raise HTTPException(
                422, f"gpu_indices {model.gpu_indices} not subset of allowed {allowed}"
            )
        # Physical-presence pre-flight: a model can be allow-listed yet point
        # at a GPU index that has since vanished (card pulled, driver
        # re-index). Hand vLLM a bad CUDA_VISIBLE_DEVICES and it crashes
        # opaquely; fail fast with the same envelope the fit-preview check
        # uses so the frontend can reuse its handling. Reuse the shared probe
        # cache (same one /api/system/gpus and fit-preview read).
        from app.system.routes_gpus import probe_cache  # noqa: PLC0415

        snap = await probe_cache(request.app.state).get()
        # Fail CLOSED: a configured index absent from the probe — OR a
        # probe error that leaves us with no ground truth at all — must
        # block the load (mirrors the fit-preview check). When the probe
        # errored ``snap.gpus`` is empty, so every configured index is
        # "missing" and ``available`` is ``[]``; handing vLLM a
        # CUDA_VISIBLE_DEVICES we cannot confirm only crashes opaquely.
        present = {g.index for g in snap.gpus}
        missing = [i for i in model.gpu_indices if i not in present]
        if missing:
            raise HTTPException(
                422,
                detail={
                    "error_code": "gpu_index_missing",
                    "message": f"gpu_indices {missing} not present in nvidia-smi probe",
                    "available": sorted(present),
                    "probe_error": snap.probe_error,
                },
            )
        # #278 slice 1 — claim the model BEFORE writing 'loading': while the
        # watchdog restarts this model the row still reads 'failed', so the
        # status check above would let us through and we would spawn a second
        # engine the restart is about to force-unload (the 05:55:10 double
        # spawn). The loser backs off; the winner holds the claim for the
        # whole load (released on every pre-spawn exit, else by the runner's
        # done-callback below).
        held = sup.claim(model_id, "load")
        if held is not None:
            raise HTTPException(
                409,
                f"model {model_id} is being restarted by the watchdog; retry when it settles",
            )
        await ModelRepo(db).update_status(model_id, "loading")

    # --- KV-budget preflight (runs synchronously, BEFORE spawning the engine).
    # Resolves the effective max_model_len from LOCAL inputs only (on-disk
    # config + live GPU probe + on-disk snapshot size) and decides whether the
    # requested context can fit. Two outcomes change the launch:
    #   - CAP: row.max_model_len is NULL (no user intent) and the model-max
    #     context won't fit → auto-cap to a fittable value via overrides, and
    #     report it in the 202 body's ``context_capped`` field.
    #   - BLOCK: the user EXPLICITLY set a max_model_len that won't fit → 422.
    # Everything else proceeds unchanged. The decision is fail-open: any gap in
    # the local inputs yields PROCEED, never a false block (a real crash is then
    # made actionable by the engine-log diagnostics below).
    try:
        config, total_vram, weights_size = await _gather_preflight_inputs(settings, model, request)
        decision = decide_preflight(
            config=config,
            total_vram=total_vram,
            weights_size=weights_size,
            row_max_model_len=model.max_model_len,
            gpu_memory_utilization=model.gpu_memory_utilization,
            max_batch_size=model.max_batch_size,
        )
        load_overrides: dict[str, Any] | None = None
        context_capped: dict[str, Any] | None = None
        if decision.kind == "block":
            # Restore the row to a re-loadable status — we never spawned anything.
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(model_id, "pulled")
            raise HTTPException(
                422,
                detail={
                    "error_code": "wont_fit",
                    "message": (
                        f"max_model_len={model.max_model_len} will not fit on the "
                        f"selected GPU(s): the KV cache plus weights exceed available "
                        f"VRAM. Lower max_model_len"
                        + (
                            f" to <= {decision.recommended_max_model_len}"
                            if decision.recommended_max_model_len
                            else ""
                        )
                        + " or select GPU(s) with more memory."
                    ),
                    "recommended_max_model_len": decision.recommended_max_model_len,
                    "breakdown": decision.breakdown,
                },
            )
        if decision.kind == "cap":
            load_overrides = {"max_model_len": decision.cap_to}
            context_capped = {
                "from": decision.from_len,
                "to": decision.cap_to,
                "reason": "kv_cache_exceeds_vram",
            }
            logger.info(
                "load preflight auto-capped max_model_len for %s: %s -> %s "
                "(kv_cache_exceeds_vram)",
                model_id,
                decision.from_len,
                decision.cap_to,
            )

        port = port_alloc.allocate()

        load_task = _spawn_background(
            request,
            start_engine(
                settings,
                sup,
                port_alloc,
                model,
                port,
                load_overrides,
                load_progress=request.app.state.load_progress,
            ),
        )
    except BaseException:
        # #278 slice 1 — nothing was handed to a runner, so the done-callback
        # below will never fire: give the claim back ourselves, whatever this
        # synchronous exit was (wont_fit 422, PortExhausted, ...).
        sup.release_claim(model_id, "load")
        raise
    # #275 root cause — so a force-unload can cancel this task directly
    # instead of leaving it to run out its own wait_for_health timeout
    # against an engine the unload already tore down.
    sup.register_load_runner(model_id, load_task)
    # #278 slice 1 — from here the claim is owned by the runner's lifecycle:
    # it settles the moment the runner does, success, health-timeout failure
    # or cancellation, so a stuck engine cannot wedge the model against the
    # watchdog's restart.
    load_task.add_done_callback(lambda _t: sup.release_claim(model_id, "load"))
    body: dict[str, Any] = {"status": "loading", "port": port}
    if context_capped is not None:
        body["context_capped"] = context_capped
    return body


def _unloadable_statuses(force: bool) -> tuple[str, ...]:
    """Which model statuses ``POST /{id}/unload`` accepts.

    #236 — ``force=true`` has to mean force. The transient statuses are
    precisely the ones an operator needs it for: a warden that died mid-load
    leaves a row in 'loading' whose engine no longer exists anywhere, and the
    plain guard below refused exactly that ("cannot unload from status
    'loading'"), so the ONLY way out was editing SQLite by hand. A force
    unload kills whatever the supervisor still holds (nothing, after a
    restart) and writes a terminal status unconditionally.

    'pulling' is deliberately NOT here: no engine is involved in a download,
    and the terminal status this route writes is 'pulled' — a lie for a
    half-finished pull. Boot reconciliation
    (app/runtime/boot_reconcile.py) is what recovers those.
    """
    if force:
        return ("loaded", "failed", "loading", "unloading")
    return ("loaded", "failed")


@router.post("/{model_id}/unload", status_code=202)
async def unload_model(
    model_id: str,
    request: Request,
    force: bool = False,
    _user: str = Depends(require_jwt),
):
    settings = request.app.state.settings
    sup = request.app.state.supervisor
    async with open_db(settings.db_path) as db:
        model = await ModelRepo(db).get(model_id)
        if not model:
            raise HTTPException(404, "not found")
        if model.status not in _unloadable_statuses(force):
            raise HTTPException(409, f"cannot unload from status '{model.status}'")
        # The engine's port is returned by sup.unload() itself (verified finding #3; #236's
        # force-unload-from-'loading' case included).
    # #166 — surface the refusal SYNCHRONOUSLY (the state check is instant),
    # but run the engine teardown itself in a background task. A large
    # multi-GPU engine can take many seconds to terminate; doing that inline
    # kept the request open until the client/proxy disconnected, at which
    # point the CSRF ``BaseHTTPMiddleware`` raised Starlette's
    # ``RuntimeError("No response returned.")`` → HTTP 500, leaving the row
    # stranded in 'unloading' (the terminal transition below never ran).
    try:
        await sup.ensure_unloadable(model_id, force=force)
    except UnloadRefused as e:
        raise HTTPException(
            409,
            (f"refused: supervisor state is {e.state.name}; " f"use ?force=true to override"),
        ) from e
    prior_status = model.status
    async with open_db(settings.db_path) as db:
        await ModelRepo(db).update_status(model_id, "unloading")
    # S7 (#124) — flush the proxy's per-repo tokenizer cache so a long-lived
    # warden that loads-and-unloads a rotating set of models doesn't
    # accumulate one cached tokenizer per ever-seen repo (code-review
    # finding #5). ``evict`` is a no-op if the repo was never tokenized.
    tok_cache = getattr(request.app.state, "tokenizers", None)
    hf_repo = model.hf_repo

    async def runner() -> None:
        try:
            await sup.unload(model_id, force=force)
        except UnloadRefused:
            # State changed between the pre-flight check and teardown. Roll
            # back so the row never strands in the transient 'unloading'.
            async with open_db(settings.db_path) as db:
                await ModelRepo(db).update_status(model_id, prior_status)
            return
        except Exception:
            # Teardown raised, but the engine is gone either way. Never leave
            # the row stuck in 'unloading' — fall through to the terminal
            # transition so recovery never requires a control-plane restart.
            logger.exception(
                "unload teardown for %s raised; forcing terminal state",
                model_id,
            )
        # sup.unload() returned the engine's port (verified finding #3).
        async with open_db(settings.db_path) as db:
            await RuntimeRepo(db).clear(model_id)
            await ModelRepo(db).update_status(model_id, "pulled")
        if tok_cache is not None and hf_repo:
            await tok_cache.evict(hf_repo)
        # #279: drop this model's pooled upstream clients (the engine is gone).
        # Wired here, not in the supervisor, to keep the supervisor free of
        # proxy imports; engine crashes are covered by the generation change.
        pool = getattr(request.app.state, "upstream_clients", None)
        if pool is not None:
            try:
                await pool.discard_model(model_id)
            except Exception:  # noqa: BLE001
                logger.debug("upstream pool discard for %s failed", model_id, exc_info=True)

    _spawn_background(request, runner())
    return {"status": "unloading"}
