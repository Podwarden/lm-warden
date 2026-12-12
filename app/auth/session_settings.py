"""Apply the session and SSE-ticket lifetimes saved in Settings at startup.

They are ``warden-restart`` settings (app/settings/routes_api.py): the Settings page stores them
and says a restart applies them. Sign-in reads them from ``app.state.settings``, so the stored
values are folded into it once, when the app starts. A value that is missing or not a positive
whole number keeps the built-in default; the settings API already refuses such values on write.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

from app.config import Settings

logger = logging.getLogger(__name__)

#: Stored setting key -> ``Settings`` field (the same name).
LIFETIME_KEYS: tuple[str, ...] = (
    "session_access_ttl_minutes",
    "session_refresh_ttl_days",
    "sse_ticket_ttl_seconds",
)


def _positive_int(raw: Any) -> int | None:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def with_stored_lifetimes(settings: Settings, stored: dict[str, Any]) -> Settings:
    """``settings`` with each lifetime that ``stored`` holds a usable value for."""
    values: dict[str, int] = {}
    for key in LIFETIME_KEYS:
        raw = stored.get(key)
        if raw is None:
            continue
        value = _positive_int(raw)
        if value is None:
            logger.warning(
                "setting %s=%r is not a positive whole number; using the default", key, raw
            )
            continue
        values[key] = value
    if not values:
        return settings
    return dataclasses.replace(
        settings,
        session_access_ttl_minutes=values.get(
            "session_access_ttl_minutes", settings.session_access_ttl_minutes
        ),
        session_refresh_ttl_days=values.get(
            "session_refresh_ttl_days", settings.session_refresh_ttl_days
        ),
        sse_ticket_ttl_seconds=values.get(
            "sse_ticket_ttl_seconds", settings.sse_ticket_ttl_seconds
        ),
    )
