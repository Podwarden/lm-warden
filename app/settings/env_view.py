"""What ``GET``/``PATCH /api/settings/env`` say and accept (pure; the routes are thin).

Each setting is described with three values: ``environment`` (the process environment's own,
before any saved value replaced it), ``saved`` (stored through the API, None = nothing saved)
and ``in_effect`` (what the api or the next engine actually uses). Secrets show only whether
they are set.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.settings import env_catalog as ec
from app.settings import env_overrides as eo

MASK = "********"


def _show(s: ec.EnvSetting, value: str | None) -> str | None:
    if value is None:
        return None
    return MASK if s.secret and value != "" else value


def describe(saved: Mapping[str, str], environ: Mapping[str, str]) -> list[dict[str, Any]]:
    """Every catalogue entry, in catalogue order. ``saved`` maps NAME -> stored value."""
    out: list[dict[str, Any]] = []
    for s in ec.CATALOGUE:
        stored = saved.get(s.name) if s.editable else None
        running = environ.get(s.name)
        own = eo.original_value(s.name) if eo.replaced_at_start(s.name) else running
        if s.group == ec.GROUP_KV:
            # read by the connector inside the engine at each load: the saved global value,
            # else the connector's default (a model's extra_env can still override it)
            in_effect = stored if stored not in (None, "") else s.default
            pending = False
        else:
            in_effect = running if running is not None else s.default
            target = (stored if stored is not None else own) or ""
            pending = s.editable and target != (running or "")
        out.append(
            {
                "name": s.name,
                "group": s.group,
                "description": s.description,
                "kind": s.kind,
                "default": s.default,
                "minimum": s.minimum,
                "maximum": s.maximum,
                "choices": list(s.choices),
                "applies": s.applies,
                "editable": s.editable,
                "locked_reason": s.locked_reason or None,
                "managed_by": s.managed_by or None,
                "secret": s.secret,
                "environment": _show(s, own),
                "saved": stored,
                "in_effect": _show(s, in_effect),
                "restart_pending": pending,
            }
        )
    return out


class PatchError(ValueError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail


def validate_patch(body: Mapping[str, Any]) -> dict[str, str | None]:
    """NAME -> the string to save, or None to clear it. Every entry is checked before any
    is written: an unknown name is 400, a locked one or a bad value 422."""
    if not isinstance(body, Mapping) or not body:
        raise PatchError(400, "send an object of NAME: value (null clears a saved value)")
    unknown = sorted(k for k in body if k not in ec.BY_NAME)
    if unknown:
        raise PatchError(400, f"unknown settings: {unknown}")
    out: dict[str, str | None] = {}
    problems: list[str] = []
    for name, raw in body.items():
        s = ec.BY_NAME[name]
        if raw is None:
            if not s.editable:
                problems.append(f"{name} cannot be changed here")
            out[name] = None
            continue
        try:
            out[name] = ec.coerce(s, raw)
        except ValueError as exc:
            problems.append(str(exc))
    if problems:
        raise PatchError(422, "; ".join(problems))
    return out


def restart_kinds(names: list[str]) -> list[str]:
    return sorted({ec.BY_NAME[n].applies for n in names})
