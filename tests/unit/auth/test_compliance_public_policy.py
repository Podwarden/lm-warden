"""GET /api/compliance/public is public on purpose (issue #376): the LM Warden OS console
links to the page from its pre-login screen, so a visitor with no account reads it.

It is listed in core's public set (app/auth/public_routes.py), carries no guard, mints no
CSRF cookie, is marked ``security: []`` in the OpenAPI document, and is NOT an admin route:
the Prompt Lens admin-route inventory (tests/route_buckets.py with
tests/unit/lens/admin_text_policy.json) never sees it.
"""

import json
from pathlib import Path

from app.auth.public_routes import core_public_routes, is_public, mints_csrf, public_routes
from tests.conftest import jwt_login, seed_admin_user
from tests.route_buckets import bucket

ROUTE = ("GET", "/api/compliance/public")
POLICY = Path(__file__).parents[1] / "lens" / "admin_text_policy.json"


def test_listed_in_core_public_routes_without_a_csrf_cookie() -> None:
    entries = [r for r in core_public_routes() if (r.method, r.path) == ROUTE]
    assert len(entries) == 1
    assert entries[0].mint_csrf is False
    assert entries[0].prefix is False


def test_only_get_is_public(client) -> None:
    app = client.app
    assert ROUTE in public_routes(app)
    assert is_public(app, *ROUTE)
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        assert not is_public(app, method, ROUTE[1])
    assert not mints_csrf(app, ROUTE[1])


def test_bucketed_public_not_admin(client) -> None:
    assert bucket(client.app, *ROUTE) == "public"
    inventory = json.loads(POLICY.read_text())
    assert f"{ROUTE[0]} {ROUTE[1]}" not in inventory


def test_answers_with_no_credential_and_sets_no_cookie(client) -> None:
    client.cookies.clear()
    r = client.get(ROUTE[1])
    assert r.status_code in (200, 404, 503)
    assert r.status_code not in (401, 403)
    assert "set-cookie" not in r.headers


def test_marked_public_in_openapi(client, tmp_data_dir) -> None:
    seed_admin_user(tmp_data_dir / "vllm-warden.db")
    spec = client.get("/api/openapi.json", headers=jwt_login(client)).json()
    assert spec["paths"][ROUTE[1]]["get"]["security"] == []
