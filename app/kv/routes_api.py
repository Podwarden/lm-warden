"""``GET /api/kv/usage``: the KV store's use per model and per key (admin only).

The figures come from the ``lmw_kv`` daemon and cover the time since it started
(``since``). With no daemon, or one that does not answer, ``available`` is False: the
page says the store is not answering and nothing fails. See ``app.kv.usage``.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import require_jwt
from app.db.database import open_db
from app.db.repos.tokens import TokenRepo
from app.kv import live, metrics, usage, warm
from app.kv.live import KvLive
from app.kv.schemas import KvUsage

router = APIRouter(prefix="/api/kv", tags=["kv"])


@router.get("/usage", response_model=KvUsage)
async def get_kv_usage(request: Request, _user: str = Depends(require_jwt)) -> dict[str, Any]:
    """The tiers (capacity, used, dead), then per model its weight, part and use, and per
    key inside it: use, fair share and evictions per tier, and who evicted its blocks.
    With a minor 2 store, ``reuse`` per model and per key (reuse, reloads, disk bytes
    written and read, the histogram of reloads at eviction, regret) and each model's
    ``top_reused`` (null: not available). Byte counts; keys no longer on the server are
    ``unknown``. ``pool_error`` and ``nvme_error`` say why the store keeps its RAM pool or
    its disk tier off (null when fine)."""
    stats = await usage.fetch_stats(request.app.state)
    nk = usage.network_key(request.app.state)
    names: dict[bytes, tuple[str, str]] = {}
    if stats is not None and nk is not None:
        async with open_db(request.app.state.settings.db_path) as db:
            rows = await TokenRepo(db).list_all()
        try:
            names = usage.tenant_names(rows, nk)
        except ImportError:
            names = {}
    top = await usage.fetch_tops(request.app.state, stats)
    out = usage.kv_usage(stats, names, top)
    out.update(usage.store_errors(stats, getattr(request.app.state, "kv_store", None)))
    return out


@router.get("/live", response_model=KvLive)
async def get_kv_live(
    request: Request, after: str | None = None, _user: str = Depends(require_jwt)
) -> dict[str, Any]:
    """What the KV Cache Store page draws, polled every 2 s (admin only): the tier sizes
    and use, the engine's KV pool, the requests in flight, and the requests that finished
    after the ``after`` cursor (at most 200, oldest first; send back ``cursor``). Unknown
    figures are null. Never prompt text. See ``app.kv.live``."""
    return await live.build_live(request.app.state, after)


class WarmBody(BaseModel):
    """What to keep warm, for whom, and for how long."""

    model_config = ConfigDict(extra="forbid")

    #: The session id ``GET /api/kv/live`` shows for a request (32 hex characters; an ``s_``
    #: prefix from a Prompt Lens page is accepted too).
    session: str = Field(min_length=32, max_length=128)
    #: The inference key the session belongs to (its id, not its secret).
    token_id: str = Field(min_length=1, max_length=64)
    #: Minutes to keep it, up to ``kv_pin_max_ttl_min``; 0 releases it.
    ttl_min: int = Field(default=10, ge=0, le=1440)
    #: Also bring its blocks that are only on disk into RAM (free memory only).
    preload: bool = False


class KvWarmed(BaseModel):
    """The store's answer. ``session_known`` False: the store has no note of that session for
    that key (nothing ran with it since the feature was switched on, or its note aged out)."""

    pinned: int = 0
    ram: int = 0
    nvme: int = 0
    missing: int = 0
    refused: int = 0
    released: int = 0
    preload_queued: int = 0
    session_known: bool | None = None
    chain_blocks: int | None = None
    #: Why the walk stopped at a limit (``global`` or ``tenant``), and the limits now in force:
    #: they follow the pool's size, so a smaller pool after a restart shows here.
    refused_reason: str | None = None
    #: With a refusal: bytes the blocks from the refused one on would add, i.e. what the pin
    #: limit (``kv_pin_max_pct`` or ``kv_pin_floor_mb``) must grow by to keep the whole prefix.
    needed_bytes: int | None = None
    floor_ram_bytes: int | None = None
    ram_limit_bytes: int | None = None
    nvme_limit_bytes: int | None = None
    tenant_ram_limit_bytes: int | None = None
    tenant_nvme_limit_bytes: int | None = None
    tenant_ram_bytes: int = 0
    tenant_nvme_bytes: int = 0
    ttl_s: float = 0.0


@router.post("/warm", response_model=KvWarmed)
async def post_kv_warm(
    body: WarmBody, request: Request, _user: str = Depends(require_jwt)
) -> dict[str, Any]:
    """Keep one session's cached prefix warm (admin session or admin token).

    For a router or the proxy that knows a session will return. The store pins the blocks it
    has for ``session`` under ``token_id``'s cache identity for ``ttl_min`` minutes (0
    releases them) and, with ``preload``, also reads its disk-only blocks back into RAM.
    Pinned bytes count against that key's share and cap, all pins together are limited by
    ``kv_pin_max_pct`` and expire, so they never starve other keys. 409 while
    ``kv_warm_sessions`` is off, 404 for an unknown key, 503 when the store is not
    answering. See ``app.kv.warm``."""
    try:
        tenant = await warm.tenant_of_token(request.app.state, body.token_id)
        return await warm.warm(
            request.app.state, tenant, body.session, body.ttl_min, preload=body.preload
        )
    except warm.WarmError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from None


@router.get("/metrics", response_class=PlainTextResponse)
async def get_kv_metrics(request: Request, _user: str = Depends(require_jwt)) -> PlainTextResponse:
    """The KV store's figures in the Prometheus text format (admin session or admin token;
    for Prometheus use an admin token as the scrape's bearer credential). Tiers (capacity,
    use, dead), hits and misses by tier, loads and saves, evictions, watermark passes,
    prefetch, the engines' reattach states, pins, the codec's ratio and the per-chunk window
    estimate. Labels are fixed lists: never a session, key, model or tenant. When the daemon
    does not answer, only ``lmw_kv_up 0`` and the engine states. See ``app.kv.metrics``."""
    stats = await usage.fetch_stats(request.app.state)
    sup = getattr(request.app.state, "supervisor", None)
    tiers = getattr(sup, "kv_tiers", None)
    try:
        engines = tiers() if callable(tiers) else {}
    except Exception:  # noqa: BLE001 -- a gauge, never the scrape
        engines = {}
    return PlainTextResponse(
        metrics.render(stats, engines=engines), media_type=metrics.CONTENT_TYPE
    )
