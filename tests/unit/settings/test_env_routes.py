"""GET/PATCH /api/settings/env end to end (admin session)."""

from __future__ import annotations

import sqlite3

from tests.conftest import csrf_header, jwt_login, seed_admin_user


def _h(client, tmp_data_dir):
    seed_admin_user(tmp_data_dir / "vllm-warden.db")
    h = {**jwt_login(client)}
    h.update(csrf_header(client))
    return h


def _row(client, h, name):
    rows = client.get("/api/settings/env", headers=h).json()["settings"]
    return next(r for r in rows if r["name"] == name)


def test_needs_a_sign_in(client) -> None:
    assert client.get("/api/settings/env").status_code == 401


def test_save_read_and_clear_a_connector_setting(client, tmp_data_dir) -> None:
    h = _h(client, tmp_data_dir)
    r = client.patch("/api/settings/env", json={"LMW_KV_WINDOW_CHUNK_TOKENS": 256}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["requires_restart_kinds"] == ["model-load"]
    row = _row(client, h, "LMW_KV_WINDOW_CHUNK_TOKENS")
    assert (row["saved"], row["in_effect"]) == ("256", "256")
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as c:
        assert c.execute(
            "SELECT value FROM settings WHERE key = 'env:LMW_KV_WINDOW_CHUNK_TOKENS'"
        ).fetchone() == ("256",)
    assert (
        client.patch(
            "/api/settings/env", json={"LMW_KV_WINDOW_CHUNK_TOKENS": None}, headers=h
        ).status_code
        == 200
    )
    assert _row(client, h, "LMW_KV_WINDOW_CHUNK_TOKENS")["saved"] is None


def test_a_container_setting_waits_for_a_restart(client, tmp_data_dir) -> None:
    h = _h(client, tmp_data_dir)
    r = client.patch("/api/settings/env", json={"VW_RUNAWAY_MODE": "log"}, headers=h)
    assert r.json()["requires_restart_kinds"] == ["warden-restart"]
    row = _row(client, h, "VW_RUNAWAY_MODE")
    assert row["saved"] == "log" and row["restart_pending"] is True


def test_locked_bad_and_unknown_settings_are_refused_and_nothing_is_written(
    client, tmp_data_dir
) -> None:
    h = _h(client, tmp_data_dir)
    assert client.patch("/api/settings/env", json={"NOPE": 1}, headers=h).status_code == 400
    r = client.patch(
        "/api/settings/env",
        json={"LMW_KV_PREFETCH": "0", "VW_COOKIE_SECRET": "x" * 40},
        headers=h,
    )
    assert r.status_code == 422
    assert _row(client, h, "LMW_KV_PREFETCH")["saved"] is None
    assert (
        client.patch("/api/settings/env", json={"VW_REQUEST_MAX_WALL_S": -1}, headers=h).status_code
        == 422
    )


def test_secrets_are_never_returned(client, tmp_data_dir) -> None:
    h = _h(client, tmp_data_dir)
    body = client.get("/api/settings/env", headers=h).text
    import os

    secret = os.environ.get("VW_COOKIE_SECRET", "")
    assert secret and secret not in body
