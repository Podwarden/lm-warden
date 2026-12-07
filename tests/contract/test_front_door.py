"""Front-door contract suite: the externally visible HTTP behaviour of the public port.

Written against today's Python app; reused unchanged against lmw. Expected values come from the
Python modules that define them (redirect table, UI headers, body cap), never from a copy.
"""

from __future__ import annotations

import httpx
import pytest

from app.utils.body_cap import MB
from app.webui.mount import UI_CSP, UI_PERMISSIONS_POLICY
from app.webui.redirects import REDIRECTS

API_CSP = "default-src 'none'; frame-ancestors 'none'; sandbox"
V1_CAP = 64 * MB  # Settings.max_request_body_mb default; the harness does not override it


def test_healthz_and_readyz(client: httpx.Client) -> None:
    health = client.get("/healthz")
    assert health.status_code == 200
    body = health.json()
    assert body["ok"] is True
    assert set(body) == {"ok", "gpu", "models"}

    ready = client.get("/readyz")
    # A fresh install has no model, so it is alive but correctly not ready.
    assert ready.status_code == 503
    assert set(ready.json()) == {"ready", "reason"}
    assert ready.json()["ready"] is False


def test_ui_root_and_headers(client: httpx.Client) -> None:
    r = client.get("/ui/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["content-security-policy"] == UI_CSP
    assert UI_CSP == "frame-ancestors 'none'; base-uri 'self'; object-src 'none'"
    assert r.headers["permissions-policy"] == UI_PERMISSIONS_POLICY


def test_ui_asset_and_apple_icon(client: httpx.Client) -> None:
    asset = client.get("/ui/_next/static/chunks/app.js")
    assert asset.status_code == 200
    assert "app" in asset.text
    icon = client.get("/ui/apple-icon")
    assert icon.status_code == 200
    assert icon.headers["content-type"] == "image/png"


def _expected_location(dest: str, uri: str) -> str:
    return dest.replace("{uri}", uri)


@pytest.mark.parametrize(("source", "dest", "status"), REDIRECTS)
def test_table_redirects(client: httpx.Client, source: str, dest: str, status: int) -> None:
    # A bare source is requested as is; a wildcard source gets a child segment and a query.
    if source.endswith("/*"):
        path = source[:-1] + "child"
        query = "?x=1"
    else:
        path, query = source, ""
    r = client.get(path + query)
    assert r.status_code == status
    assert r.headers["location"] == _expected_location(dest, path + query)


def test_table_redirect_keeps_escapes_and_query(client: httpx.Client) -> None:
    r = client.get("/login/a%20b?x=1")
    assert r.status_code == 308
    assert r.headers["location"] == "/ui/login/a%20b?x=1"
    fav = client.get("/favicon.ico")
    assert fav.status_code == 301
    assert fav.headers["location"] == "/ui/icon.svg"


def test_detail_bookmarks(client: httpx.Client) -> None:
    # Two hops: the table rule first, then the /ui detail rule.
    first = client.get("/models/abc")
    assert (first.status_code, first.headers["location"]) == (308, "/ui/models/abc")
    second = client.get("/ui/models/abc")
    assert (second.status_code, second.headers["location"]) == (
        308,
        "/ui/models/detail/?id=abc",
    )
    settings = client.get("/ui/models/abc/settings")
    assert settings.status_code == 308
    assert settings.headers["location"] == "/ui/models/detail/settings/?id=abc"

    token = client.get("/ui/tokens/t1?x=1&id=zz")
    assert token.status_code == 308
    assert token.headers["location"] == "/ui/tokens/detail/?id=t1&x=1"

    # A dotted segment is an export file, not an id: it falls through to the file.
    txt = client.get("/ui/models/index.txt")
    assert txt.status_code == 200
    assert txt.text.strip() == "models-rsc-payload"
    # The literal `detail` segment is the page itself.
    page = client.get("/ui/models/detail/")
    assert page.status_code == 200
    assert "model detail" in page.text

    bare = client.get("/models/detail")
    assert (bare.status_code, bare.headers["location"]) == (308, "/ui/models/detail")


def test_api_unauthenticated(client: httpx.Client) -> None:
    r = client.get("/api/models")
    assert r.status_code == 401
    assert r.headers["content-security-policy"] == API_CSP
    assert r.headers["x-content-type-options"] == "nosniff"


def test_body_over_cap_is_413(client: httpx.Client) -> None:
    r = client.post(
        "/v1/chat/completions",
        content=b"x" * (V1_CAP + 1),
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 413
    assert r.headers["content-type"] == "application/json"
    assert r.json() == {"detail": {"code": "too_large", "message": "Request body over 64 MB."}}


def test_query_string_and_head(client: httpx.Client) -> None:
    # /healthz is a GET-only route in the Python app: HEAD is 405 there, not 200.
    head = client.head("/healthz")
    assert head.status_code == 405
    assert head.headers["allow"] == "GET"
    assert head.content == b""
    # The static export does answer HEAD: 200, the headers, no body.
    ui_head = client.head("/ui/")
    assert ui_head.status_code == 200
    assert ui_head.headers["content-type"].startswith("text/html")
    assert ui_head.content == b""
    assert client.get("/api/models?x=%2F").status_code == 401


def test_client_forwarded_proto_is_not_trusted(client: httpx.Client) -> None:
    # The app's peer is the front door, which it must not take a client's word from: a
    # client-sent X-Forwarded-Proto does not make the request HTTPS. HSTS is the observable:
    # the app sets it only when it believes the scheme is https (VW_TRUST_PROXY_ORIGIN off).
    r = client.get("/api/models", headers={"x-forwarded-proto": "https"})
    assert r.status_code == 401
    assert "strict-transport-security" not in r.headers
