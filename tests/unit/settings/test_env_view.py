"""The view and the validation behind GET/PATCH /api/settings/env."""

from __future__ import annotations

import pytest

from app.settings import env_overrides as eo
from app.settings import env_view as ev


def _row(rows, name):
    return next(r for r in rows if r["name"] == name)


def test_every_catalogue_entry_is_described_with_its_rules() -> None:
    rows = ev.describe({}, {})
    names = [r["name"] for r in rows]
    assert "LMW_KV_WINDOW_CHUNK_TOKENS" in names and "VW_COOKIE_SECRET" in names
    w = _row(rows, "LMW_KV_WINDOW_CHUNK_TOKENS")
    assert (w["kind"], w["default"], w["applies"], w["editable"]) == (
        "int",
        "0",
        "model-load",
        True,
    )
    c = _row(rows, "VW_COOKIE_SECRET")
    assert c["editable"] is False and c["locked_reason"] and c["secret"] is True


def test_secrets_are_masked_and_never_echoed() -> None:
    rows = ev.describe({}, {"VW_COOKIE_SECRET": "s" * 40, "VW_JWT_SECRET": ""})
    c = _row(rows, "VW_COOKIE_SECRET")
    assert c["environment"] == ev.MASK and c["in_effect"] == ev.MASK
    assert "s" * 40 not in str(rows)
    assert _row(rows, "VW_JWT_SECRET")["environment"] == ""


def test_connector_in_effect_is_the_saved_value_else_the_default() -> None:
    rows = ev.describe({"LMW_KV_WINDOW_CHUNK_TOKENS": "256"}, {})
    assert _row(rows, "LMW_KV_WINDOW_CHUNK_TOKENS")["in_effect"] == "256"
    assert _row(rows, "LMW_KV_PREFETCH")["in_effect"] == "1"


def test_a_saved_container_value_not_yet_running_is_pending_restart() -> None:
    rows = ev.describe({"VW_RUNAWAY_MODE": "log"}, {"VW_RUNAWAY_MODE": "off"})
    r = _row(rows, "VW_RUNAWAY_MODE")
    assert (r["saved"], r["in_effect"], r["restart_pending"]) == ("log", "off", True)
    rows = ev.describe({"VW_RUNAWAY_MODE": "log"}, {"VW_RUNAWAY_MODE": "log"})
    assert _row(rows, "VW_RUNAWAY_MODE")["restart_pending"] is False


def test_clearing_a_value_applied_at_start_is_pending_until_restart(tmp_path) -> None:
    import sqlite3

    db = tmp_path / "vllm-warden.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT)")
        c.execute("INSERT INTO settings VALUES ('env:VW_NONSTREAM_MAX_S', '900')")
    environ = {"VW_NONSTREAM_MAX_S": "1800"}
    eo.apply_container_overrides(db, environ)
    r = _row(ev.describe({}, environ), "VW_NONSTREAM_MAX_S")  # saved value since cleared
    assert (r["environment"], r["in_effect"], r["restart_pending"]) == ("1800", "900", True)


def test_patch_normalises_values_and_null_clears() -> None:
    got = ev.validate_patch(
        {"LMW_KV_PREFETCH": False, "VW_RUNAWAY_MODE": "LOG", "VW_GPU_PROBE": None}
    )
    assert got == {"LMW_KV_PREFETCH": "0", "VW_RUNAWAY_MODE": "log", "VW_GPU_PROBE": None}
    assert ev.restart_kinds(list(got)) == ["model-load", "warden-restart"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({}, 400),
        ({"NOPE": "1"}, 400),
        ({"VW_COOKIE_SECRET": "x" * 40}, 422),
        ({"VW_COOKIE_SECRET": None}, 422),
        ({"VW_PROMPT_LENS_ENABLED": "1"}, 422),
        ({"LMW_KV_WINDOW_CHUNK_TOKENS": "-1", "LMW_KV_PREFETCH": "1"}, 422),
    ],
)
def test_patch_refusals(body, status) -> None:
    with pytest.raises(ev.PatchError) as e:
        ev.validate_patch(body)
    assert e.value.status == status
