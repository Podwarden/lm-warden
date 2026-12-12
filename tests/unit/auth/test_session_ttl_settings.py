"""The session and SSE-ticket lifetimes saved in Settings take effect after a restart.

They are ``warden-restart`` settings: before this fix the values were stored and shown, but
sign-in kept using the built-in defaults (15 minutes, 7 days, 60 seconds) for good.
"""

import sqlite3
from pathlib import Path

import jwt as pyjwt
from fastapi.testclient import TestClient

from tests.conftest import seed_admin_user


def _store(db: Path, values: dict[str, str]) -> None:
    with sqlite3.connect(db) as c:
        for k, v in values.items():
            c.execute(
                "INSERT INTO settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (k, v),
            )


def _login(c: TestClient):
    r = c.post("/api/auth/login", json={"username": "admin", "password": "hunter2"})
    assert r.status_code == 200, r.text
    return r


def test_saved_lifetimes_apply_after_a_restart(client: TestClient, tmp_data_dir: Path) -> None:
    db = tmp_data_dir / "vllm-warden.db"
    seed_admin_user(db, allowed_gpu_indices=[0])
    _store(
        db,
        {
            "session_access_ttl_minutes": "5",
            "session_refresh_ttl_days": "2",
            "sse_ticket_ttl_seconds": "30",
        },
    )
    from app.main import build_app

    with TestClient(build_app()) as c:  # the restart
        r = _login(c)
        body = r.json()
        assert body["expires_in"] == 5 * 60
        claims = pyjwt.decode(body["access_token"], options={"verify_signature": False})
        assert claims["exp"] - claims["iat"] == 5 * 60
        cookie = next(h for h in r.headers.get_list("set-cookie") if "Max-Age" in h)
        assert f"Max-Age={2 * 86400}" in cookie
        assert c.app.state.sse_tickets.ttl_seconds == 30


def test_unset_or_unusable_values_keep_the_defaults(client: TestClient, tmp_data_dir: Path) -> None:
    db = tmp_data_dir / "vllm-warden.db"
    seed_admin_user(db, allowed_gpu_indices=[0])
    _store(db, {"session_access_ttl_minutes": "abc", "session_refresh_ttl_days": "0"})
    from app.main import build_app

    with TestClient(build_app()) as c:
        body = _login(c).json()
        assert body["expires_in"] == 15 * 60
        assert c.app.state.settings.session_refresh_ttl_days == 7
        assert c.app.state.sse_tickets.ttl_seconds == 60
