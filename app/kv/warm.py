"""Keep a conversation's cache warm: ``POST /api/kv/warm`` and the after-a-turn hook.

A router or the proxy knows a session is likely to come back (a coding agent between two
turns, a chat the user has not closed). This asks the KV store daemon to keep that session's
stored prefix where it is for a while (the ``pin`` op, protocol minor 9), and optionally to
bring its disk-only blocks back into RAM.

What the api sends is a session id and the key that owns it; the daemon is given only a
16-byte tag (``lmw_kv.scopes.session_tag``: the tenant and the session id hashed together),
under which the engine's connector noted where that session's stored prefix ends. So the key
holder's session cannot be named by another key, and no session id or block key crosses to the
daemon from here.

Settings (runtime settings, all applied at once; the first is the master switch and off by
default, so a new install changes nothing):

- ``kv_warm_sessions`` (false): engines note session prefixes (``lmw_warm`` in
  ``kv_transfer_params``), the daemon accepts pins, this endpoint and the hook work.
- ``kv_warm_after_turn_min`` (0, off): after each finished turn of a session, keep it warm for
  this many minutes. Each turn extends it; it never shortens a pin.
- ``kv_pin_max_pct`` (10): the most of each tier all pins may hold (0 to 50), split by weight
  between the keys that hold pins now (an idle key reserves nothing) and bounded by each key's
  own cap (``lmw_kv.fair.pin_limit``).
- ``kv_pin_floor_mb`` (512): what every key may always pin, whoever else holds pins (at most a
  quarter of the budget), so one conversation of a typical size can be kept warm.
- ``kv_pin_max_ttl_min`` (60): the longest a pin lasts (1 to 1440).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

log = logging.getLogger(__name__)

ENABLED_KEY = "kv_warm_sessions"
AFTER_TURN_KEY = "kv_warm_after_turn_min"
MAX_PCT_KEY = "kv_pin_max_pct"
MAX_TTL_KEY = "kv_pin_max_ttl_min"
FLOOR_KEY = "kv_pin_floor_mb"
SETTING_KEYS = (ENABLED_KEY, AFTER_TURN_KEY, MAX_PCT_KEY, MAX_TTL_KEY, FLOOR_KEY)

DEFAULT_MAX_PCT = 10
MAX_PCT_BOUNDS = (0, 50)
DEFAULT_MAX_TTL_MIN = 60
MAX_TTL_BOUNDS = (1, 1440)
AFTER_TURN_BOUNDS = (0, 1440)
DEFAULT_FLOOR_MB = 512
FLOOR_BOUNDS = (0, 65536)

#: The id of a session as ``/api/kv/live`` and the Prompt Lens pages show it: the 32 hex
#: characters of the keyed lookup ref (``app.sessions.refs.sess_ref``), with or without the
#: ``s_`` of a session page id and a segment suffix. A client's own session id is not accepted:
#: the api keeps only the ref, so the ref is what names a session here.
SESSION_RE = re.compile(r"(?:s_)?([0-9a-f]{32})[0-9a-f]*")

_scopes: ModuleType | None
try:
    _scopes = importlib.import_module("lmw_kv.scopes")
except ImportError:  # an install without the KV tier package
    _scopes = None


@dataclass(frozen=True)
class WarmConfig:
    enabled: bool = False
    after_turn_min: int = 0
    max_pct: int = DEFAULT_MAX_PCT
    max_ttl_min: int = DEFAULT_MAX_TTL_MIN
    floor_mb: int = DEFAULT_FLOOR_MB

    @property
    def pin_pct(self) -> int:
        """What the daemon is told as ``pin_max_pct``: 0 (refuse every pin) unless enabled."""
        return self.max_pct if self.enabled else 0


def _int(raw: str | None, bounds: tuple[int, int], default: int) -> int:
    try:
        v = int(raw) if raw is not None else default
    except ValueError:
        return default
    return v if bounds[0] <= v <= bounds[1] else default


def parse_config(runtime: Mapping[str, str]) -> WarmConfig:
    """The warm settings from the runtime settings; a missing or bad value is its default."""
    return WarmConfig(
        enabled=str(runtime.get(ENABLED_KEY, "")).strip().lower() in ("1", "true", "yes", "on"),
        after_turn_min=_int(runtime.get(AFTER_TURN_KEY), AFTER_TURN_BOUNDS, 0),
        max_pct=_int(runtime.get(MAX_PCT_KEY), MAX_PCT_BOUNDS, DEFAULT_MAX_PCT),
        max_ttl_min=_int(runtime.get(MAX_TTL_KEY), MAX_TTL_BOUNDS, DEFAULT_MAX_TTL_MIN),
        floor_mb=_int(runtime.get(FLOOR_KEY), FLOOR_BOUNDS, DEFAULT_FLOOR_MB),
    )


def config_of(app_state: Any) -> WarmConfig:
    """The config the last policy sync stored on the app (off before any sync)."""
    cfg = getattr(app_state, "kv_warm", None)
    return cfg if isinstance(cfg, WarmConfig) else WarmConfig()


#: Counts for the metrics endpoint (``app.kv.metrics``): bounded keys, no session or key labels.
COUNTS: dict[str, int] = dict.fromkeys(
    ("requests", "pinned_blocks", "unknown_session", "refused", "errors", "auto_requests"), 0
)


class WarmError(Exception):
    """A request the api refuses; ``status`` and ``detail`` become the HTTP error."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def session_tag(tenant: bytes, session: str) -> bytes:
    if _scopes is None:
        raise WarmError(503, "the KV store package is not installed")
    tag: bytes = _scopes.session_tag(tenant, session)
    return tag


async def warm(
    app_state: Any, tenant: bytes, session: str, ttl_min: int, *, preload: bool = False
) -> dict[str, Any]:
    """Ask the daemon to keep ``tenant``'s ``session`` warm for ``ttl_min`` minutes (0 releases).

    Returns the daemon's counts plus ``ttl_s`` (what was asked, before the daemon's own
    ceiling). Raises ``WarmError``: 409 when the feature is off, 503 when the store is not
    answering or is too old to know the op. A session the store has no note of is not an error:
    ``session_known`` is False and nothing is pinned.
    """
    cfg = config_of(app_state)
    if not cfg.enabled:
        raise WarmError(409, f"keeping sessions warm is off (set {ENABLED_KEY})")
    m = SESSION_RE.fullmatch(session)
    if not m:
        raise WarmError(
            422,
            "session: the session id shown by /api/kv/live or the Prompt Lens pages "
            "(32 hex characters; a request shown as req:... has no session)",
        )
    session = m.group(1)
    sup = getattr(app_state, "kv_store", None)
    try:
        client = sup.client() if sup is not None else None
    except Exception:  # noqa: BLE001
        client = None
    if client is None:
        raise WarmError(503, "the KV store is not answering")
    tag = session_tag(tenant, session)
    ttl_s = min(max(ttl_min, 0), cfg.max_ttl_min) * 60.0
    COUNTS["requests"] += 1
    try:
        got = await asyncio.to_thread(
            client.pin, b"", [], ttl_s, tenant=tenant, preload=preload, session=tag
        )
    except Exception as exc:  # noqa: BLE001 -- the type only
        COUNTS["errors"] += 1
        log.warning("kv: keep-warm failed (%s)", type(exc).__name__)
        raise WarmError(503, "the KV store did not take the request") from None
    if got is None:
        COUNTS["errors"] += 1
        raise WarmError(503, "the KV store did not take the request (is it older than this api?)")
    COUNTS["pinned_blocks"] += int(got.get("pinned", 0) or 0)
    if got.get("session_known") is False:
        COUNTS["unknown_session"] += 1
    elif got.get("refused"):
        COUNTS["refused"] += 1
    keep = (
        "pinned", "ram", "nvme", "missing", "refused", "released", "preload_queued",
        "session_known", "chain_blocks", "tenant_ram_bytes", "tenant_nvme_bytes",
        "refused_reason", "ram_limit_bytes", "nvme_limit_bytes",
        "tenant_ram_limit_bytes", "tenant_nvme_limit_bytes", "needed_bytes", "floor_ram_bytes",
    )  # fmt: skip
    out = {k: got[k] for k in keep if k in got}
    out["ttl_s"] = ttl_s
    return out


async def tenant_of_token(app_state: Any, token_id: str) -> bytes:
    """The accounting tenant of an inference key (``token_id``), for a caller that acts for it.
    Raises ``WarmError``: 404 for no such inference key, 503 without a network key."""
    from app.db.database import open_db
    from app.db.repos.tokens import TokenRepo
    from app.kv.usage import network_key
    from app.proxy.kv_scope import kv_identity

    nk = network_key(app_state)
    if nk is None:
        raise WarmError(503, "no network key: sessions cannot be named")
    async with open_db(app_state.settings.db_path) as db:
        row = await TokenRepo(db).get(token_id)
    if row is None or row.scope != "inference":
        raise WarmError(404, "no such key")
    try:
        tenant: bytes = kv_identity(row, nk).tenant
    except ValueError:
        raise WarmError(409, "this key has no cache identity") from None
    return tenant


async def after_turn(app_state: Any, token_id: str | None, session: str | None) -> None:
    """The automatic hook: a turn of ``session`` just finished, keep it warm for the configured
    minutes. Never raises (it runs after the response); does nothing unless both
    ``kv_warm_sessions`` and ``kv_warm_after_turn_min`` are set."""
    cfg = config_of(app_state)
    if not (cfg.enabled and cfg.after_turn_min > 0 and token_id and session):
        return
    try:
        tenant = await tenant_of_token(app_state, token_id)
        COUNTS["auto_requests"] += 1
        got = await warm(app_state, tenant, session, cfg.after_turn_min)
        if got.get("session_known") is False:
            # The engine notes a session's prefix as the request finishes, on a thread: the
            # first turn of a session can get here first. Ask once more.
            await asyncio.sleep(0.5)
            await warm(app_state, tenant, session, cfg.after_turn_min)
    except WarmError as exc:
        log.debug("kv: keep-warm after a turn skipped (%s)", exc.detail)
    except Exception:  # noqa: BLE001
        log.debug("kv: keep-warm after a turn failed", exc_info=True)
