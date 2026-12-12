"""Runtime + per-model settings API.

GET/PATCH `/api/settings/runtime` is the single read/write surface for the
runtime tunables seeded by migration 0010 (plus the admin_username derived
from the users table and the admin_password sentinel). The PATCH response
classifies each changed key into one of:

  * "none"           — takes effect immediately, no restart needed
  * "model-reload"   — already-loaded models won't pick this up until
                       they're unloaded + reloaded (e.g. hf_token)
  * "warden-restart" — process-level config bound at import time
                       (e.g. session TTLs); operator must restart warden

The classification is returned in `requires_restart_kinds` so the FE can
nudge the operator to take the appropriate follow-up action.

The legacy `POST /api/settings` shape (allowed_gpu_indices + hf_token) is
removed. Phase 1 of the redesign moved the wizard onto `/api/setup`, so
nothing in-tree depended on the old POST contract. HF-token validation
semantics are preserved here: a PATCH that supplies `hf_token` calls
`validate_hf_token` first, and on ValueError returns 422 with the message
(same shape as the prior endpoint).

Admin credentials (`admin_username`, `admin_password`) are routed to the
`users` table — NOT the settings KV — because the login path reads only
from `users`. A PATCH that writes them into settings KV would be a
write-only operation that quietly breaks future password changes AND
leaks the plaintext into the DB. See routing block in `patch_runtime`.

Per-model settings (Task 3.3) live on a sibling router `model_settings_router`
mounted under `/api/models/{model_id}/settings`.
"""

import asyncio
import json
import logging
import re
from collections.abc import Callable
from dataclasses import asdict
from typing import Any
from urllib.parse import urlsplit

import bcrypt
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.auth.deps import refuse_session_only, require_jwt
from app.auth.passwords import new_password_problem
from app.auth.principal import principal_of
from app.db.database import open_db
from app.db.repos.models import ModelRepo
from app.db.repos.settings import SettingsRepo
from app.home import current_mode
from app.kv import policy_sync
from app.models.field_aliases import translate_renamed
from app.models.policy import OPERATOR_FIELDS, TRISTATE_FIELDS
from app.models.serialisation import thinking_policy_supported_for
from app.models.writer import apply_model_change, refuse_session_to_set
from app.runtime.kv_store import kv_enabled
from app.system.hf import validate_hf_token

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])


# Core's keys; extensions add theirs through Registry.settings_keys, merged in
# by _runtime_keys() / _coercers(). (key, kind) where kind is one of
# "none" | "model-reload" | "warden-restart".
# Drives both PATCH validation (unknown keys → 400) and the
# requires_restart_kinds echo.
RUNTIME_KEYS: dict[str, str] = {
    "admin_username": "none",
    "admin_password": "none",  # writes invalidate sessions but no restart
    "hf_token": "model-reload",
    "default_gpu_indices": "none",
    "default_token_expiration_days": "none",
    "rotation_grace_hours": "none",
    "session_access_ttl_minutes": "warden-restart",
    "session_refresh_ttl_days": "warden-restart",
    "sse_ticket_ttl_seconds": "warden-restart",
    "vllm_version": "warden-restart",
    "log_retention_lines": "none",
    # #154 settings redesign (subsumes #151): canonical externally-reachable
    # base URL. Read on every snippet render in the FE — no restart needed.
    # Absent row = "use window.location.origin" (FE-side fallback).
    "public_url": "none",
    # What the address shows (spec 2026-11-04): read per request, no restart.
    "home_page_mode": "none",
    "home_page_off_action": "none",
    # Engine watchdog (2026-08-17). Read from the KV on every tick, so a change
    # takes effect on the next pass -- no restart kind.
    "watchdog_enabled": "none",
    "watchdog_restore_on_boot": "none",
    "watchdog_interval_s": "none",
    "watchdog_failure_threshold": "none",
    "watchdog_max_restarts": "none",
    # Daily update check (spec 2026-11-20): read on every pass, no restart.
    "update_check_enabled": "none",
    # Prompt Lens (owner request 2026-11-22): applied at once by the PATCH
    # (app/proxy/prompt_lens_switch.py); overrides VW_PROMPT_LENS_ENABLED.
    "prompt_lens_enabled": "none",
    # KV-cache tier daemon (read when the api starts it). RAM tier size in GiB,
    # NVMe tier directory (empty = no NVMe tier) and its cap in GB.
    "kv_store_ram_gib": "warden-restart",
    "kv_store_nvme_dir": "warden-restart",
    "kv_store_nvme_cap_gb": "warden-restart",
    # The daemon uses the NVMe folder only while <folder>/.lmw-kv-disk exists (mount guard).
    "kv_store_nvme_marker": "warden-restart",
    # The daemon refuses an NVMe folder on the root disk (same device as "/", or an
    # overlay, tmpfs or ramfs) unless this is true.
    "kv_store_nvme_allow_root_disk": "warden-restart",
    # How a NEW key shares the KV cache (O1): read when a key is created, no restart.
    "kv_isolation_default": "none",
    # KV eviction (spec 5.4): sent to the running daemon at once (app/kv/policy_sync.py).
    # kv_evict_policy "lru" (default) or "fair"; idle protection in RAM in minutes
    # (default 120) and on NVMe in hours (default 168).
    "kv_evict_policy": "none",
    "kv_idle_ram_min": "none",
    "kv_idle_nvme_h": "none",
    # Watermark eviction (percent of the tier; default 90 / 80; high 100 turns it off for
    # the tier): sent to the running daemon at once. low must stay below high.
    "kv_ram_high_pct": "none",
    "kv_ram_low_pct": "none",
    "kv_nvme_high_pct": "none",
    "kv_nvme_low_pct": "none",
    # Keep a conversation warm (app/kv/warm.py), sent to the running daemon at once. The first
    # is the master switch (default false); then minutes to keep a session warm after each of
    # its turns (0: off), the share of each tier all pins may hold (default 10) and the longest
    # a pin lasts in minutes (default 60).
    "kv_warm_sessions": "none",
    # Optional prompt shaping (app/proxy/shaping.py, #363) for the whole install; default true.
    "prompt_shaping": "none",
    "kv_warm_after_turn_min": "none",
    "kv_pin_max_pct": "none",
    "kv_pin_max_ttl_min": "none",
    # What each key may always pin, in MB (default 512; at most a quarter of the pin budget).
    "kv_pin_floor_mb": "none",
}


def _runtime_keys(request: Request) -> dict[str, str]:
    """Core's keys plus the ones extensions registered (name -> restart kind)."""
    reg = getattr(request.app.state, "ext", None)
    extra = {k.name: k.restart_kind for k in reg.settings_keys} if reg else {}
    return {**RUNTIME_KEYS, **extra}


def _home_modes(request: Request) -> tuple[str, ...]:
    """The home page modes this instance can serve: core always offers off and
    builtin; ``custom`` only when a registered provider declares it (an edition
    package). Built per request so the 422 text names only these."""
    reg = getattr(request.app.state, "ext", None)
    has_custom = bool(reg and any(p.mode == "custom" for p in reg.home_providers))
    return ("off", "builtin", "custom") if has_custom else ("off", "builtin")


def _coercers(request: Request) -> dict[str, Any]:
    reg = getattr(request.app.state, "ext", None)
    extra = {k.name: k.coerce for k in reg.settings_keys} if reg else {}
    return {**_COERCERS, "home_page_mode": _choice(*_home_modes(request)), **extra}


# Keys that should never be returned to the client in plaintext.
_SECRET_KEYS = frozenset({"hf_token", "admin_password"})

# Sentinel returned in place of secret/credential values.
_MASKED = "***"

# Username pattern — matches auth/routes.py LoginBody.username constraints
# (length 1–64). Restricted character set keeps the value safe to embed in
# JWT subjects, log lines, and SQL identifiers.
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


# ---------------------------------------------------------------------------
# Coercers: each one returns the canonical TEXT representation to persist, or
# raises ValueError with a human-readable reason. Coercers run BEFORE any DB
# write so a single bad value aborts the whole PATCH with 422 (no partial
# writes). Bounds mirror the constraints on the related token-create payload
# (app/tokens/routes_api.py) so persisting a setting can't yield a future
# invalid Pydantic Field.
# ---------------------------------------------------------------------------


def _nonneg_int(v: Any) -> str:
    iv = int(v)  # raises ValueError on non-numeric strings, bools-as-non-ints
    if isinstance(v, bool):  # bool is an int subclass; reject explicitly
        raise ValueError("must be an integer, not a boolean")
    if iv < 0:
        raise ValueError("must be >= 0")
    return str(iv)


def _pos_int(v: Any) -> str:
    if isinstance(v, bool):
        raise ValueError("must be an integer, not a boolean")
    iv = int(v)
    if iv <= 0:
        raise ValueError("must be > 0")
    return str(iv)


def _bounded_int(min_v: int, max_v: int):
    def _check(v: Any) -> str:
        if isinstance(v, bool):
            raise ValueError("must be an integer, not a boolean")
        iv = int(v)
        if iv < min_v or iv > max_v:
            raise ValueError(f"must be between {min_v} and {max_v}")
        return str(iv)

    return _check


def _gpu_list(v: Any) -> str:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError as exc:
            raise ValueError("must be a JSON list of non-negative ints") from exc
    if not isinstance(v, list):
        raise ValueError("must be a JSON list of non-negative ints")
    for i in v:
        # bool is an int subclass; exclude it explicitly.
        if isinstance(i, bool) or not isinstance(i, int) or i < 0:
            raise ValueError("must be a JSON list of non-negative ints")
    return json.dumps(v)


def _nonempty_str(v: Any) -> str:
    if not isinstance(v, str) or v == "":
        raise ValueError("must be a non-empty string")
    return v


# #155 — canonical bool coercer. Accepts real Python bools and the common
# canonical truthy/falsy strings. Stored as 'true' / 'false' (lowercase)
# so the route layer can `raw.strip().lower() in {"true",...}` without
# re-parsing JSON. Free-form strings (e.g. "maybe", "1.5") raise so junk
# values can't land in the settings KV.
_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def _bool(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        lowered = v.strip().lower()
        if lowered in _TRUE:
            return "true"
        if lowered in _FALSE:
            return "false"
    raise ValueError(
        "must be a boolean (true/false) or one of " "'true'/'false'/'yes'/'no'/'on'/'off'/'1'/'0'"
    )


def _choice(*allowed: str) -> Callable[[Any], str]:
    """Coercer for an enum-like string setting."""

    def coerce(v: Any) -> str:
        if not isinstance(v, str) or v.strip().lower() not in allowed:
            raise ValueError("must be one of " + ", ".join(repr(a) for a in allowed))
        return v.strip().lower()

    return coerce


# #154 settings redesign (subsumes #151).
#
# Coerces a `public_url` setting payload. Accepts an absolute http(s) URL
# with a non-empty netloc. The trailing slash is stripped before persist so
# downstream `f"{base}/v1/chat"` concatenation never produces `//v1/chat`.
#
# Rejects:
#   * non-string / empty / whitespace-only values (URL must be explicit)
#   * non-http(s) schemes (e.g. ftp://, file://) — we only embed the URL
#     in user-facing HTTP snippets and the SSE/proxy stack already binds
#     to http(s)
#   * URLs without a netloc (e.g. "http://", "https:///foo") — these
#     parse but are semantically empty
#   * URLs > 2048 bytes — protects log lines and snippet rendering from
#     pathological inputs. Matches the de-facto IE-era limit; nothing
#     legitimate needs more.
#
# What we deliberately DO NOT validate:
#   * Reachability — we don't fetch the URL. Operators may configure the
#     warden's public URL before DNS / cert is live; warden auth doesn't
#     depend on it. This matches the former `landing_page_enabled`, which also
#     accepts arbitrary values without round-tripping.
#   * Same-origin to the warden — by design, this setting EXISTS for the
#     case where the public URL is different from `window.location.origin`.
def _url(v: Any) -> str:
    if not isinstance(v, str):
        raise ValueError("must be a string")
    s = v.strip()
    if not s:
        raise ValueError("must be a non-empty URL")
    if len(s) > 2048:
        raise ValueError("must be <= 2048 characters")
    try:
        parts = urlsplit(s)
    except ValueError as exc:
        raise ValueError(f"is not a parseable URL: {exc}") from exc
    if parts.scheme not in ("http", "https"):
        raise ValueError("must use http:// or https:// scheme")
    if not parts.netloc:
        raise ValueError("must include a host (non-empty netloc)")
    # Persist without trailing slash so concatenated snippets are clean.
    return s.rstrip("/")


def _abs_dir_or_empty(v: Any) -> str:
    """A directory path for the KV store's NVMe tier; empty means no NVMe tier."""
    if not isinstance(v, str):
        raise ValueError("must be a string")
    s = v.strip()
    if s and not s.startswith("/"):
        raise ValueError("must be an absolute path or empty")
    if len(s) > 1024 or "\0" in s:
        raise ValueError("is not a valid path")
    return s


# Per-spec, lines 350–363 of docs/superpowers/specs/2026-05-11-vllm-warden-ui-redesign-design.md:
#   default_token_expiration_days: matches TokenCreate Field(ge=0, le=3650)
#   rotation_grace_hours:          matches TokenRotate Field(ge=0, le=720)
#   session_access_ttl_minutes:    minutes, must be positive
#   session_refresh_ttl_days:      days, must be positive
#   sse_ticket_ttl_seconds:        seconds, must be positive
#   log_retention_lines:           lines, must be positive
_COERCERS = {
    "default_gpu_indices": _gpu_list,
    "default_token_expiration_days": _bounded_int(0, 3650),
    "rotation_grace_hours": _bounded_int(0, 720),
    "session_access_ttl_minutes": _pos_int,
    "session_refresh_ttl_days": _pos_int,
    "sse_ticket_ttl_seconds": _pos_int,
    "vllm_version": _nonempty_str,
    "log_retention_lines": _pos_int,
    # #154 settings redesign (subsumes #151): canonical externally-reachable
    # base URL for user-facing snippets.
    "public_url": _url,
    # home_page_mode's allowed set depends on the edition: _coercers() builds it.
    "home_page_off_action": _choice("console", "404"),
    # Engine watchdog. Bounds are deliberately tight: an interval under 5s would
    # hammer the engine, and a threshold of 1 would restart on a single GC pause.
    "watchdog_enabled": _bool,
    "watchdog_restore_on_boot": _bool,
    "watchdog_interval_s": _bounded_int(5, 3600),
    "watchdog_failure_threshold": _bounded_int(2, 20),
    "watchdog_max_restarts": _bounded_int(0, 20),
    "update_check_enabled": _bool,
    "prompt_lens_enabled": _bool,
    "kv_store_ram_gib": _bounded_int(1, 4096),
    "kv_store_nvme_dir": _abs_dir_or_empty,
    "kv_store_nvme_cap_gb": _bounded_int(1, 1_000_000),
    "kv_store_nvme_marker": _bool,
    "kv_store_nvme_allow_root_disk": _bool,
    "kv_isolation_default": _choice("sharing", "isolated"),
    # The same bounds as app/kv/policy_sync.py, which reads them.
    "kv_evict_policy": _choice("lru", "fair"),
    "kv_idle_ram_min": _bounded_int(1, 10080),
    "kv_idle_nvme_h": _bounded_int(1, 8760),
    "kv_ram_high_pct": _bounded_int(50, 100),
    "kv_ram_low_pct": _bounded_int(1, 99),
    "kv_nvme_high_pct": _bounded_int(50, 100),
    "kv_nvme_low_pct": _bounded_int(1, 99),
    "kv_warm_sessions": _bool,
    "prompt_shaping": _bool,
    "kv_warm_after_turn_min": _bounded_int(0, 1440),
    "kv_pin_max_pct": _bounded_int(0, 50),
    "kv_pin_max_ttl_min": _bounded_int(1, 1440),
    "kv_pin_floor_mb": _bounded_int(0, 65536),
    # hf_token, admin_username, admin_password are handled out-of-band below.
}


#: Runtime keys only a signed-in session may change (spec 2026-09-19,
#: decision 3). They are the session credential itself -- the operator's
#: username and password -- and the lifetimes of the session's credentials
#: (access JWT, refresh cookie, SSE ticket). An admin token that could change
#: the password would lock the owner out of the session-only revoke that ends
#: it, so a leaked token could keep itself alive. Every other runtime key is
#: ordinary configuration an admin token may change.
#:
#: `public_url` joined this set after final-review finding I1 (2026-09-19),
#: as defence in depth: it is the host client-facing URLs are built from, and
#: a leaked admin token must not be able to steer it to a lookalike host it
#: controls. (The admin-token reveal screen uses the page origin instead, so
#: no stored setting can redirect a freshly revealed secret.)
#:
#: An extension marks its own keys session-only (``SettingKey.session_only``;
#: the website's tracking IDs, 2026-10-07); _session_only_keys() adds them.
SESSION_ONLY_RUNTIME_KEYS: frozenset[str] = frozenset(
    {
        "admin_username",
        "admin_password",
        "session_access_ttl_minutes",
        "session_refresh_ttl_days",
        "sse_ticket_ttl_seconds",
        "public_url",
        # Whether the install reports to lmwarden.com is the owner's call,
        # not something a leaked admin token may switch back on.
        "update_check_enabled",
        # Prompt Lens on shows an admin every prompt and reply: a leaked admin
        # token must not be able to turn it on (it may read the status).
        "prompt_lens_enabled",
    }
)


def _session_only_keys(request: Request) -> frozenset[str]:
    reg = getattr(request.app.state, "ext", None)
    extra = {k.name for k in reg.settings_keys if k.session_only} if reg else set()
    return SESSION_ONLY_RUNTIME_KEYS | extra


#: Home page modes every edition has. Any other mode in app.home.MODES
#: puts an edition's own page live on the public address, which (like the
#: upload behind it) only a signed-in session may do; an admin token may still
#: switch between these two.
_TOKEN_HOME_MODES = ("off", "builtin")


def _session_only_home_mode(request: Request, body: dict[str, Any]) -> bool:
    """True when the body asks for a home page mode this edition SERVES beyond
    off/builtin (today ``custom``, where an edition package provides it). A
    mode the edition does not serve is not refused here: it falls through to
    the coercer's 422, which lists only the modes on offer, so a Community
    install never hears of uploaded pages."""
    v = body.get("home_page_mode")
    if not isinstance(v, str):
        return False
    mode = v.strip().lower()
    return mode in _home_modes(request) and mode not in _TOKEN_HOME_MODES


def _refuse_session_only_keys(request: Request, body: dict[str, Any]) -> None:
    """403 ``session_only`` when a non-session credential (an admin token)
    sends any session-only key (core's or an extension's), or a
    ``home_page_mode`` this edition serves beyond off/builtin. Runs before any validation or
    write, so a refused PATCH changes nothing at all. Delegates the
    "is this a session?" check and the 403 shape to app/auth/deps.py::
    refuse_session_only, shared with the trust_remote_code refusals (#256)."""
    if _session_only_home_mode(request, body):
        refuse_session_only(
            request,
            message=(
                f"home_page_mode {body['home_page_mode'].strip().lower()!r} can only be set "
                "from a signed-in session: it puts an uploaded page live on the public "
                "address. Admin tokens may set 'off' or 'builtin'. Nothing in this request "
                "was applied."
            ),
            keys=["home_page_mode"],
        )
    keys = sorted(_session_only_keys(request).intersection(body))
    if keys:
        refuse_session_only(
            request,
            message=(
                f"{', '.join(keys)} can only be changed from a signed-in session. "
                "Admin tokens cannot change the operator's credentials or session "
                "lifetimes, so a leaked token cannot lock the owner out of revoking "
                "it. Nothing in this request was applied."
            ),
            keys=keys,
        )


async def _first_admin_id(db) -> int | None:
    """Return the id of the single-admin row, or None if no admin exists yet."""
    cur = await db.execute("SELECT id FROM users ORDER BY id LIMIT 1")
    row = await cur.fetchone()
    return row[0] if row else None


@router.get("/runtime")
async def get_runtime(request: Request, _user: str = Depends(require_jwt)) -> dict[str, Any]:
    """Return the full runtime-settings surface.

    Sources:
      * `admin_username` / `admin_password` — first row of the users table
        (single-admin model; password is never returned in plaintext)
      * everything else — `settings` table, falling back to None when a key
        has not yet been written
    """
    settings = request.app.state.settings
    keys = _runtime_keys(request)
    async with open_db(settings.db_path) as db:
        kv = await SettingsRepo(db).get_many(
            [k for k in keys if k not in ("admin_username", "admin_password")]
        )
        # Single-admin model — first row.
        cur = await db.execute("SELECT username FROM users ORDER BY id LIMIT 1")
        admin_row = await cur.fetchone()

    out: dict[str, Any] = {k: kv.get(k) for k in keys}
    out["admin_username"] = admin_row[0] if admin_row else None
    # admin_password — sentinel when an admin exists, else None.
    out["admin_password"] = _MASKED if admin_row else None
    # Mask hf_token if a value was persisted; leave None if absent.
    if out.get("hf_token") is not None:
        out["hf_token"] = _MASKED
    # Prompt Lens: the value in effect when no setting is stored (the env, else
    # on), so the switch shows what is actually on. Where it comes from:
    # GET /api/admin/prompt-lens/status.
    if out.get("prompt_lens_enabled") is None:
        from app.proxy import prompt_lens_switch

        out["prompt_lens_enabled"] = (
            "true" if prompt_lens_switch.configured(request.app) else "false"
        )
    return out


@router.get("/env")
async def get_env_settings(request: Request, _user: str = Depends(require_jwt)) -> dict[str, Any]:
    """Every environment setting (``app/settings/env_catalog.py``): the KV connector knobs and
    the container variables, each with its rules, the environment's own value, the value saved
    here and the value in effect. Secrets show only whether they are set."""
    import os

    from app.settings import env_catalog, env_view

    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        stored = await SettingsRepo(db).get_many(
            [env_catalog.storage_key(n) for n in env_catalog.BY_NAME]
        )
    saved: dict[str, str] = {}
    for key, value in stored.items():
        name = env_catalog.name_of(key)
        if name is not None:
            saved[name] = value
    return {"settings": env_view.describe(saved, os.environ)}


@router.patch("/env")
async def patch_env_settings(
    body: dict[str, Any], request: Request, _user: str = Depends(require_jwt)
) -> dict[str, Any]:
    """Save (``NAME: value``) or clear (``NAME: null``) environment settings. All entries are
    checked before any is written. KV connector knobs reach each engine at its next load;
    container variables at the next api restart (``requires_restart_kinds``)."""
    from app.settings import env_catalog, env_view

    try:
        changes = env_view.validate_patch(body)
    except env_view.PatchError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from None
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        repo = SettingsRepo(db)
        for name, value in changes.items():
            key = env_catalog.storage_key(name)
            if value is None:
                await repo.delete(key)
            else:
                await repo.set(key, value)
    log.info("environment settings changed: %s", ", ".join(sorted(changes)))
    kinds = env_view.restart_kinds(list(changes))
    return {"ok": True, "requires_restart_kinds": kinds, "requires_restart": kinds}


_WATERMARK_PAIRS = (
    ("kv_ram_high_pct", "kv_ram_low_pct"),
    ("kv_nvme_high_pct", "kv_nvme_low_pct"),
)


async def _check_watermark_pairs(request: Request, to_write: dict[str, str]) -> None:
    """422 when a write would leave a tier's low mark at or above its high mark (a high mark of
    100 is "off" and takes any low one). A key not in the write is read from what is stored,
    else the default (90 / 80): the pair that would be in force is what is checked."""
    from app.kv.policy_sync import DEFAULT_HIGH_PCT, DEFAULT_LOW_PCT

    touched = [(h, lo) for h, lo in _WATERMARK_PAIRS if h in to_write or lo in to_write]
    if not touched:
        return
    async with open_db(request.app.state.settings.db_path) as db:
        stored = await SettingsRepo(db).get_many([k for pair in touched for k in pair])
    for hk, lk in touched:
        high = int(to_write.get(hk) or stored.get(hk) or DEFAULT_HIGH_PCT)
        low = int(to_write.get(lk) or stored.get(lk) or DEFAULT_LOW_PCT)
        if high < 100 and low >= high:
            culprit = lk if lk in to_write else hk
            raise HTTPException(
                status_code=422,
                detail=f"{culprit}: {lk} ({low}) must be below {hk} ({high})",
            )


@router.patch("/runtime")
async def patch_runtime(
    body: dict[str, Any],
    request: Request,
    _user: str = Depends(require_jwt),
) -> dict[str, Any]:
    """Patch a subset of runtime settings.

    Validation order (all checks run before ANY write — no partial writes):
      1. Unknown keys → 400. SESSION_ONLY_RUNTIME_KEYS from an admin token
         → 403 ``session_only``.
      2. `hf_token` empty-string → 422 (clearing is not a supported op).
      3. `hf_token` non-empty → validated against the HF API; ValueError → 422.
      4. `admin_username` → must match `_USERNAME_RE` → 422 on failure.
      5. `admin_password` → non-empty, >= 12 characters, <= 72 bytes → 422.
      6. Every other supplied key → run its coercer (type + bounds) → 422 on failure.

    Routing:
      * `admin_username` / `admin_password` → UPDATE users (NOT settings KV).
        Login reads from `users` only, so writing creds into the KV would be
        a no-op for auth AND leak plaintext.
      * Everything else → SettingsRepo.set(key, coerced_value).

    Response: `{"ok": True, "requires_restart_kinds": [...], "requires_restart": [...]}`
    where both fields contain the unique non-"none" kinds in sorted order.
    `requires_restart` is retained for the FE that the plan author wrote
    against; `requires_restart_kinds` is the spec name.
    """
    keys = _runtime_keys(request)
    coercers = _coercers(request)
    bad = [k for k in body if k not in keys]
    if bad:
        raise HTTPException(status_code=400, detail=f"unknown keys: {sorted(bad)}")
    # Credentials and session lifetimes are session-only -- refused whole,
    # before anything is validated or written.
    _refuse_session_only_keys(request, body)

    # --- Pre-write validation ------------------------------------------------

    # hf_token: empty-string is a 422 (clear-token affordance is not in spec).
    if "hf_token" in body:
        if not isinstance(body["hf_token"], str) or body["hf_token"] == "":
            raise HTTPException(status_code=422, detail="hf_token cannot be empty")
        try:
            await validate_hf_token(body["hf_token"])
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    # admin_username: pattern check before we open the DB.
    if "admin_username" in body:
        v = body["admin_username"]
        if not isinstance(v, str) or not _USERNAME_RE.fullmatch(v):
            raise HTTPException(
                status_code=422,
                detail=(
                    "admin_username: must be 1–64 chars, " "alphanumeric, underscore, or hyphen"
                ),
            )

    # admin_password: the new-password rule (app/auth/passwords.py) -- at
    # least 12 characters, at most 72 bytes. The ceiling is bcrypt's: past it
    # the hash would silently ignore the tail (or, on newer bcrypt, raise).
    if "admin_password" in body:
        v = body["admin_password"]
        if not isinstance(v, str) or v == "":
            raise HTTPException(status_code=422, detail="admin_password cannot be empty")
        problem = new_password_problem(v)
        if problem is not None:
            raise HTTPException(status_code=422, detail=f"admin_password: {problem}")

    # Coerce every other key. Build the dict of canonical TEXT values to write
    # so the inner DB block can stay short.
    to_write: dict[str, str] = {}
    # Prompt Lens "Use server default": null clears the stored switch, so the
    # env value (VW_PROMPT_LENS_ENABLED, else on) applies again.
    prompt_lens_clear = "prompt_lens_enabled" in body and body["prompt_lens_enabled"] is None
    for k, v in body.items():
        if k in ("admin_username", "admin_password", "hf_token"):
            continue  # handled above / out-of-band
        if k == "prompt_lens_enabled" and prompt_lens_clear:
            continue
        coercer = coercers.get(k)
        if coercer is None:
            # Defensive: a key in RUNTIME_KEYS but missing from _COERCERS would
            # silently bypass validation. Today that set is empty, but keep the
            # guard so a future RUNTIME_KEYS addition without a coercer fails loudly.
            raise HTTPException(
                status_code=500,
                detail=f"internal: no coercer registered for key {k!r}",
            )
        try:
            to_write[k] = coercer(v)
        except (ValueError, TypeError) as e:
            raise HTTPException(status_code=422, detail=f"{k}: {e}") from e

    await _check_watermark_pairs(request, to_write)

    # `custom` needs a provider that declares it (an edition package); core alone
    # has none, so Community's coercer (_home_modes) refuses it with a 422 that
    # lists only off / builtin (_session_only_home_mode lets it through to that).

    # hf_token is written as-is (already validated), but only after the rest.
    if "hf_token" in body:
        to_write["hf_token"] = body["hf_token"]

    # --- Writes --------------------------------------------------------------

    kinds: set[str] = set()
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        # Admin creds → users table.
        if "admin_username" in body or "admin_password" in body:
            admin_id = await _first_admin_id(db)
            if admin_id is None:
                # No admin row yet — should never happen in a running system
                # (setup wizard seeds it), but fail cleanly rather than UPDATE
                # 0 rows silently.
                raise HTTPException(
                    status_code=409,
                    detail="no admin user exists yet; complete setup first",
                )
            cur = await db.execute("SELECT username FROM users WHERE id = ?", (admin_id,))
            old_name = (await cur.fetchone() or [None])[0]
            if "admin_username" in body:
                await db.execute(
                    "UPDATE users SET username = ? WHERE id = ?",
                    (body["admin_username"], admin_id),
                )
            same_password = False
            if "admin_password" in body:
                # lifecycle.retire-bootstrap: re-entering the password the admin
                # already has (the one from LM_BOOTSTRAP_ADMIN_PASSWORD) is not a
                # take-over, so it must not retire the temporary flag.
                cur = await db.execute("SELECT password_hash FROM users WHERE id = ?", (admin_id,))
                old_hash = (await cur.fetchone() or [None])[0]
                if old_hash:
                    same_password = await asyncio.to_thread(
                        bcrypt.checkpw,
                        body["admin_password"].encode("utf-8"),
                        old_hash.encode("utf-8"),
                    )
                pw_hash = bcrypt.hashpw(
                    body["admin_password"].encode("utf-8"), bcrypt.gensalt()
                ).decode("utf-8")
                await db.execute(
                    "UPDATE users SET password_hash = ? WHERE id = ?",
                    (pw_hash, admin_id),
                )
            await db.commit()
            if "admin_password" in body and not same_password:
                # lifecycle.retire-bootstrap: a person has taken the admin over
                # from the LM_BOOTSTRAP_ADMIN_PASSWORD it was created with.
                from app.setup.bootstrap import retire_temporary_admin

                await retire_temporary_admin(settings.db_path, _user)
            # Verified finding #2: a new password or name ends every other sign-in of this user. The
            # session making a password change carries on; a rename ends it too (its tokens name the
            # old user), so the admin signs in again under the new name.
            if old_name is not None:
                current = getattr(request.state, "session_id", None)
                await request.app.state.auth_sessions.end_subject_except(
                    "admin", old_name, keep=None if "admin_username" in body else current
                )
            # admin_* are classified "none" in RUNTIME_KEYS — no kind to add.
            # Keep the lookup centralised so a future re-classification is
            # picked up by the loop above.
            for k in ("admin_username", "admin_password"):
                if k in body:
                    kind = keys[k]
                    if kind != "none":
                        kinds.add(kind)

        # Everything else → settings KV.
        repo = SettingsRepo(db)
        mode_before = (await current_mode(db))[0] if "home_page_mode" in to_write else None
        for k, stored in to_write.items():
            if k == "prompt_lens_enabled":
                continue  # below
            await repo.set(k, stored)
            kind = keys[k]
            if kind != "none":
                kinds.add(kind)

        # Prompt Lens: applied at once (no restart), right after its own write,
        # so memory follows the stored value. Off ends
        # every open stream and drops what memory holds. Each save is recorded
        # (prompt_lens_switch_audit) and logged with who made it.
        if "prompt_lens_enabled" in to_write or prompt_lens_clear:
            from app.proxy import prompt_lens_switch

            new_value = None if prompt_lens_clear else to_write["prompt_lens_enabled"] == "true"
            # One save at a time, so two opposite saves cannot leave the stored
            # value and the one in memory apart.
            async with prompt_lens_switch.save_lock(request.app):
                before = prompt_lens_switch.status(request.app)
                if new_value is None:
                    await repo.delete("prompt_lens_enabled")
                else:
                    await repo.set("prompt_lens_enabled", to_write["prompt_lens_enabled"])
                prompt_lens_switch.apply(request.app, new_value)
                after = prompt_lens_switch.status(request.app)
            principal = principal_of(request)
            via = "session" if principal.is_session else f"admin token {principal.id}"
            await prompt_lens_switch.record_change(
                db, actor=_user, via=via, before=before, after=after
            )
            if before["enabled"] != after["enabled"]:
                log.info(
                    "Prompt Lens %s -> %s by %s (%s)",
                    "on" if before["enabled"] else "off",
                    "on" if after["enabled"] else "off",
                    _user,
                    via,
                )

    # What `/` serves changed: say who did it (a session's username, or the
    # admin token id it acted through) in the application log.
    if mode_before is not None and mode_before != to_write["home_page_mode"]:
        principal = principal_of(request)
        via = "session" if principal.is_session else f"admin token {principal.id}"
        log.info(
            "home page mode %s -> %s by %s (%s)",
            mode_before,
            to_write["home_page_mode"],
            _user,
            via,
        )

    if "prompt_shaping" in to_write:
        # What the proxy reads per request (app/proxy/routes.py); applied at once.
        request.app.state.prompt_shaping_on = to_write["prompt_shaping"] == "true"

    if any(k.startswith("kv_") for k in to_write):
        policy_sync.request_sync(request.app.state)  # the daemon hears at once

    out_kinds = sorted(kinds)
    return {
        "ok": True,
        "requires_restart_kinds": out_kinds,
        "requires_restart": out_kinds,
    }


# ---------------------------------------------------------------------------
# Per-model settings (Task 3.3)
# ---------------------------------------------------------------------------

# #110, restructured by the model-write-path step 0. The PATCH allowlist for
# /api/models/{id}/settings is now READ OFF the per-column policy table in
# app/models/policy.py rather than derived here.
#
# History, because the shape matters: `_PATCHABLE_MODEL_FIELDS` started
# hand-maintained and drifted from `ModelRow` every time a column was added
# (#85's filename / parallelism_strategy / max_batch_size and #106's
# hf_config_repo / tokenizer_repo were never wired up). #110 replaced it with
# `dataclasses.fields(ModelRow)` MINUS a `_NEVER_PATCH` blocklist, which fixed
# the rot by inverting the default: new columns became patchable unless someone
# remembered to exclude them. That default is how `trust_remote_code` (#256) and
# `prior_status` (#260) arrived on this surface.
#
# `MODEL_FIELD_POLICY` keeps #110's drift guard -- it must name every ModelRow
# column or the import fails -- without the writable-by-default inversion: an
# unclassified column is a hard startup failure, not a patchable field. The
# per-column reasoning, including why `extra_args` / `engine_image` stay open and
# why `prior_status` is locked to the state machine, lives there as `why=`.
_PATCHABLE_MODEL_FIELDS: frozenset[str] = OPERATOR_FIELDS

# Capability flags are TRI-state, not boolean: 1 = yes, 0 = no, NULL = "nobody
# has stated an answer". The third state is load-bearing — app/chat2/catalog.py
# only auto-detects vision from the on-disk HF config while the column is NULL,
# so collapsing NULL into 0 is what silently turned every pasted image into
# "[image omitted]" on a model that could read it perfectly well.
#
# JSON has exactly one way to say "no value", so the wire contract is:
#   * `true` / `false`  -> explicit 1 / 0, the operator's answer wins forever
#   * `null`            -> back to auto (NULL)
#   * key omitted       -> left exactly as it was
# The last of those is already how every other field on this endpoint behaves,
# so there is no extra sentinel to learn.
#
# Which columns those are is a property of the column, so it is read off the
# policy table's `tristate=True` entries. The coercion itself now lives in
# app/models/writer.py, which every write path shares.
_MODEL_TRISTATE_FIELDS = TRISTATE_FIELDS


model_settings_router = APIRouter(prefix="/api/models", tags=["model-settings"])


@model_settings_router.get("/{model_id}/settings")
async def get_model_settings(
    model_id: str,
    request: Request,
    _user: str = Depends(require_jwt),
) -> dict[str, Any]:
    """Return the whole persisted ModelRow.

    The `supports_*` capability flags come back RAW (null / 0 / 1) rather than
    coerced to a bool, so a client can tell "the operator said no" from "nobody
    said, so it is auto-detected" — see `_MODEL_TRISTATE_FIELDS`.

    Also carries the derived, read-only `thinking_policy_supported` (true / false
    / null when the chat template cannot be read), same helper as the models
    list and detail routes.
    """
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        m = await ModelRepo(db).get(model_id)
    if not m:
        raise HTTPException(status_code=404, detail="model not found")
    body = asdict(m)
    body["thinking_policy_supported"] = thinking_policy_supported_for(m, settings.hf_cache_dir)
    return body


def _require_installed_engine(current: Any, body: dict[str, Any]) -> None:
    """422 a bare ``engine_vllm_version`` that names no installed bundled engine (#343).

    A bare version (the merged row has no ``engine_channel``) selects an install
    under the engines root; one that is not there would only fail at load time.
    ``null`` (back to the default engine) and a channel-pinned version (an
    upstream image tag) are not checked. Shape errors (a path) are left to the
    writer's ``ModelSpec`` validation.
    """
    from app.runtime.backends.vllm.engines import VERSION_ID_RE, list_bundled_engines

    version = body.get("engine_vllm_version")
    if not isinstance(version, str) or not version:
        return
    channel = body["engine_channel"] if "engine_channel" in body else current.engine_channel
    if channel or not VERSION_ID_RE.fullmatch(version):
        return
    installed = list_bundled_engines()
    if version not in installed:
        have = ", ".join(installed) or "none"
        raise HTTPException(
            status_code=422,
            detail=(
                f"engine_vllm_version: {version!r} is not a bundled engine in this "
                f"image (installed: {have})"
            ),
        )


@model_settings_router.patch("/{model_id}/settings")
async def patch_model_settings(
    model_id: str,
    body: dict[str, Any],
    request: Request,
    _user: str = Depends(require_jwt),
) -> dict[str, Any]:
    """Patch a model's persistent settings.

    Every key is optional; an omitted key is left exactly as it was. The body is
    merged into the current row and the RESULT is validated as a whole row by
    `app/models/schemas.py::ModelSpec`, so this endpoint applies the same rules
    `POST /api/models` does -- including the cross-field ones a partial body
    cannot express, like `tensor_parallel_size` matching `len(gpu_indices)` and
    `extra_env` matching the row's backend.

    That is #262's fix. This route used to carry a hand-written subset of
    register's validation: three coercers and a `gpu_indices` check, with
    `json.dumps(v)` for the JSON columns and the raw JSON value for everything
    else. A string `extra_args` therefore round-tripped as a string and
    `args += extra_args` appended it to argv one CHARACTER at a time; slug
    patterns, length bounds and numeric bounds were not applied at all; and a
    `served_model_name` that collided with another row -- the column is UNIQUE
    in SQL -- reached SQLite as an IntegrityError and came back as a 500.

    Answers:

    * 400 -- a key no operator may write (a `Writer.RUNTIME` or `Writer.DB`
      column, or an unknown one), or one of the three untyped-body shapes this
      endpoint has always answered 400 for (`gpu_indices`, `backend`, a
      capability flag), or a GPU the host does not permit;
    * 403 `session_only` -- an admin token setting `trust_remote_code` true;
    * 404 -- no such model;
    * 409 -- the model is loaded (unload first), or the new
      `served_model_name` is taken;
    * 422 -- a value that breaks a rule of the merged row.

    Refuses to mutate a model that is currently `status == 'loaded'` — that
    column is authoritative state set by the supervisor on transitions. The
    operator must unload the model first, which is a 409. One carve-out: a body
    whose keys are ALL capability flags is allowed through on a loaded model.
    Those columns are inert metadata that the load runner and the engine never
    read (only the chat2 catalog does, per request), and the loaded model is
    precisely the one an operator is looking at when they notice vision is set
    wrong — making them unload it to fix a label is backwards. Mixing in any
    real engine setting puts the whole patch back under the guard.

    ``trust_remote_code: true`` is session-only here (#256, C1), for exactly the
    reason it is session-only on register and on load: patching the flag on
    persists the same grant by a different verb. (#264: no engine ever reads
    this column, so "the row is what a later load reads" was not the mechanism;
    what read it was the warden's own proxy tokenizer, and that is gone too.
    The refusal stays -- an admin token must not be able to write the grant.)
    Refused first, before the database is even opened, so a refused PATCH
    changes nothing at all -- not even a 404 lookup. Turning the flag off, and
    every other setting, stays open to an admin token.

    Nothing is written unless every check passes: `apply_model_change` refuses
    before it writes, never part-way through.
    """
    body = translate_renamed(body)  # slot_disk_* are the old names of cache_*
    principal = principal_of(request)
    # Before the DB is touched, so the answer to an admin token is the refusal
    # rather than a 404 for a model it may not know exists. The writer runs the
    # same check again on the merged change; this one is about ordering.
    refuse_session_to_set(principal, body)

    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        m = await ModelRepo(db).get(model_id)
        if not m:
            raise HTTPException(status_code=404, detail="model not found")
        _require_installed_engine(m, body)
        await apply_model_change(
            db,
            principal=principal,
            current=m,
            changes=body,
            # The body is raw JSON, so the three columns whose wire form is
            # ambiguous (`gpu_indices`, `backend`, a capability flag) go through
            # the writer's coercers and keep this endpoint's existing 400s.
            from_untyped_body=True,
        )
    await policy_sync.after_model_change(request.app.state, model_id, body, was_on=kv_enabled(m))

    return {"ok": True}


@model_settings_router.delete("/{model_id}/layout-notice", status_code=204)
async def dismiss_layout_notice(
    model_id: str,
    request: Request,
    _user: str = Depends(require_jwt),
) -> None:
    """Dismiss the info-level "Parallel layout updated" notice (#286).

    * 404 -- no such model;
    * 409 -- the notice is a warning: that one means the row's ``extra_args``
      still carry a layout the boot pass could not fix, and it clears only when
      the operator edits them;
    * 204 -- cleared, or there was nothing to clear.
    """
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        repo = ModelRepo(db)
        m = await repo.get(model_id)
        if not m:
            raise HTTPException(status_code=404, detail="model not found")
        if m.layout_notice_level == "warning":
            raise HTTPException(
                status_code=409,
                detail="a warning cannot be dismissed: fix the model's extra_args",
            )
        await repo.clear_info_layout_notice(model_id)
    return None


# -- Prompt Lens price cards (analysis Task 2.2) --------------------------------------

lens_prices_router = APIRouter(prefix="/api/admin/lens", tags=["prompt-lens"])

_CARD_FIELDS = (
    "id, provider, model, currency, input_per_m_micros, output_per_m_micros, "
    "cache_read_per_m_micros, cache_write_per_m_micros, effective_from"
)
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class LensRateCard(BaseModel):
    """One platform price card (``rate_cards`` row with no org), in micro-units
    of the currency per million tokens (100000 = 0.10)."""

    provider: str = Field(min_length=1, max_length=120)
    model: str = Field(min_length=1, max_length=200)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    input_per_m_micros: int = Field(ge=0, le=10**12)
    output_per_m_micros: int = Field(ge=0, le=10**12)
    cache_read_per_m_micros: int | None = Field(default=None, ge=0, le=10**12)
    cache_write_per_m_micros: int | None = Field(default=None, ge=0, le=10**12)
    effective_from: str


class LensRateCardsPut(BaseModel):
    cards: list[LensRateCard] = Field(max_length=200)


class LensReferenceCard(BaseModel):
    """Price an own model as ``provider``/``model``; both null clears it."""

    provider: str | None = Field(default=None, max_length=120)
    model: str | None = Field(default=None, max_length=200)


def _card_json(r: Any) -> dict[str, Any]:
    keys = (
        "id",
        "provider",
        "model",
        "currency",
        "input_per_m_micros",
        "output_per_m_micros",
        "cache_read_per_m_micros",
        "cache_write_per_m_micros",
        "effective_from",
    )
    return dict(zip(keys, r, strict=True))


@lens_prices_router.get("/rate-cards")
async def get_lens_rate_cards(
    request: Request, _user: str = Depends(require_jwt)
) -> dict[str, Any]:
    """The platform's price cards, the shipped list prices (not yet confirmed)
    and each own model's reference card."""
    from app.lens.prices import REFERENCE_PREFIX, load_defaults

    async with open_db(request.app.state.settings.db_path) as db:
        cur = await db.execute(
            f"SELECT {_CARD_FIELDS} FROM rate_cards WHERE org_id IS NULL "
            "ORDER BY provider, model, effective_from DESC"
        )
        cards = [_card_json(r) for r in await cur.fetchall()]
        cur = await db.execute(
            "SELECT key, value FROM settings WHERE key LIKE ?", (REFERENCE_PREFIX + "%",)
        )
        reference: dict[str, Any] = {}
        for key, value in await cur.fetchall():
            try:
                d = json.loads(value)
            except ValueError:
                continue
            if isinstance(d, dict):
                reference[key[len(REFERENCE_PREFIX) :]] = {
                    "provider": d.get("provider"),
                    "model": d.get("model"),
                }
    return {"cards": cards, "defaults": load_defaults(), "reference": reference}


@lens_prices_router.put("/rate-cards")
async def put_lens_rate_cards(
    body: LensRateCardsPut, request: Request, user: str = Depends(require_jwt)
) -> dict[str, Any]:
    """Add or replace price cards (one per provider, model and effective date). Kept from
    v2026.11.26.1: now the same audited write as ``PUT /api/admin/prices/override``."""
    from app.lens import price_store

    for c in body.cards:
        if not _DATE.fullmatch(c.effective_from):
            raise HTTPException(status_code=422, detail="effective_from must be YYYY-MM-DD")
    async with open_db(request.app.state.settings.db_path) as db:
        for c in body.cards:
            await price_store.set_override(
                db,
                actor=user,
                provider=c.provider,
                model=c.model,
                prices={
                    "currency": c.currency.upper(),
                    "input_per_m_micros": c.input_per_m_micros,
                    "output_per_m_micros": c.output_per_m_micros,
                    "cache_read_per_m_micros": c.cache_read_per_m_micros,
                    "cache_write_per_m_micros": c.cache_write_per_m_micros,
                },
                effective_from=c.effective_from,
            )
    return {"ok": True, "saved": len(body.cards)}


@lens_prices_router.put("/reference-card/{model_id}")
async def put_lens_reference_card(
    model_id: str,
    body: LensReferenceCard,
    request: Request,
    user: str = Depends(require_jwt),
) -> dict[str, Any]:
    """Price own model ``model_id`` as another provider's card (money is shown
    for own engines only with one); null clears it."""
    from app.lens import price_store

    if (body.provider is None) != (body.model is None):
        raise HTTPException(status_code=422, detail="give both provider and model, or neither")
    async with open_db(request.app.state.settings.db_path) as db:
        if not await ModelRepo(db).get(model_id):
            raise HTTPException(status_code=404, detail="model not found")
        await price_store.set_reference(
            db, actor=user, model_id=model_id, provider=body.provider, model=body.model
        )
    return {"ok": True}
