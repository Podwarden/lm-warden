"""Apply environment settings saved through the API (``app/settings/env_catalog.py``).

* Container values (``VW_*`` and friends) replace the process environment once, at the very
  start of ``app.config.load_settings``, before anything reads it. They need an api restart.
* Connector values (``LMW_KV_*``) are read at each model load and become the engine's
  environment defaults; a model's own ``extra_env`` still wins.

Both read the ``settings`` table with plain ``sqlite3`` (read-only), so they work before the
async database layer exists. Any problem (no database yet, no table, a bad row) changes
nothing: a value that cannot be applied is logged and skipped, never fatal.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import MutableMapping
from pathlib import Path

from app.settings import env_catalog as ec

log = logging.getLogger("vllm_warden.settings.env")

#: The environment's own value of each variable a saved value replaced (None = was unset).
_ORIGINAL: dict[str, str | None] = {}
#: What was applied at this start.
_APPLIED: dict[str, str] = {}


def _saved_rows(db_path: Path) -> dict[str, str]:
    if not Path(db_path).is_file():
        return {}
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5) as c:
            rows = c.execute(
                "SELECT key, value FROM settings WHERE key LIKE ?", (ec.PREFIX + "%",)
            ).fetchall()
    except sqlite3.Error as exc:
        log.debug("environment settings not read from %s: %s", db_path, exc)
        return {}
    return {k: "" if v is None else str(v) for k, v in rows}


def _valid(db_path: Path, group_is_kv: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, raw in _saved_rows(db_path).items():
        name = ec.name_of(key)
        if name is None:
            continue
        s = ec.BY_NAME[name]
        if (s.group == ec.GROUP_KV) != group_is_kv:
            continue
        try:
            out[name] = ec.coerce(s, raw)
        except ValueError as exc:
            log.warning("saved environment setting ignored: %s", exc)
    return out


def apply_container_overrides(db_path: Path, environ: MutableMapping[str, str]) -> dict[str, str]:
    """Lay the saved container values over ``environ``; returns what was applied. A blank
    value removes the variable, so the built-in default applies."""
    applied = _valid(db_path, group_is_kv=False)
    for name, value in applied.items():
        _ORIGINAL.setdefault(name, environ.get(name))
        if value == "":
            environ.pop(name, None)
        else:
            environ[name] = value
    _APPLIED.clear()
    _APPLIED.update(applied)
    if applied:
        log.info("environment settings from the database: %s", ", ".join(sorted(applied)))
    return applied


def original_value(name: str) -> str | None:
    """The environment's own value of ``name`` before a saved value replaced it."""
    return _ORIGINAL.get(name)


def applied_at_start() -> dict[str, str]:
    return dict(_APPLIED)


def replaced_at_start(name: str) -> bool:
    return name in _ORIGINAL


def connector_defaults(db_path: Path) -> dict[str, str]:
    """The saved ``LMW_KV_*`` values for an engine's environment (blank ones left out: the
    connector's own default applies)."""
    return {k: v for k, v in _valid(db_path, group_is_kv=True).items() if v != ""}
