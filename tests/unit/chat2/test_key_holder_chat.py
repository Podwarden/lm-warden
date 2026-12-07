"""Chat for a key holder (signed in with their API key): their own chats, on their own key.

The chats belong to a hidden owner row of the key's rotation lineage; a turn runs as the key
through the proxy's loopback header (app/proxy/auth.py CHAT_AS_HEADER), never the playground
key; the model list is the key's."""

from __future__ import annotations

import sqlite3
from unittest.mock import AsyncMock, patch

import anyio
import httpx

from app.proxy.auth import CHAT_AS_HEADER, chat_as_headers
from tests.unit.chat2.test_routes_turn import _NO_TITLE, _fake_stream, _sse
from tests.unit.stats.test_forest_routes import _forest_login, _ready_key


def _key(client, plaintext):
    return _forest_login(client, plaintext)


def _call(client, method, url, h, **kw):
    """A header-only call: the key holder's fetches send no cookies (``credentials:
    "omit"``), so no CSRF token either. The admin's calls here go the same way (a bearer
    JWT and no cookie), so the test client's jar is cleared before each."""
    client.cookies.clear()
    return client.request(method, url, headers=h, **kw)


def _turn(client, h, chat_id):
    body = _sse(
        {"id": "c", "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}]},
        {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    )
    with (
        patch("httpx.AsyncClient.send", new=AsyncMock(return_value=_fake_stream(body))) as send,
        patch(_NO_TITLE[0], new=_NO_TITLE[1]),
    ):
        r = _call(
            client,
            "POST",
            f"/api/chat2/chats/{chat_id}/turns",
            h,
            json={"request_id": "req-0001", "user_parts": [{"type": "text", "text": "hi"}]},
        )
    assert r.status_code == 200, r.text
    return send.call_args.args[0]


def test_a_key_holder_has_their_own_chats_apart_from_the_admins(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    a = admin
    mine = _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"})
    assert mine.status_code in (200, 201), mine.text
    theirs = _call(client, "POST", "/api/chat2/chats", a, json={"model": "qwen"}).json()
    listed = [c["id"] for c in _call(client, "GET", "/api/chat2/chats", k).json()["chats"]]
    assert listed == [mine.json()["id"]]
    assert _call(client, "GET", f"/api/chat2/chats/{theirs['id']}", k).status_code == 404
    admin_listed = [c["id"] for c in _call(client, "GET", "/api/chat2/chats", a).json()["chats"]]
    assert admin_listed == [theirs["id"]]
    with sqlite3.connect(db_path) as c:
        names = [r[0] for r in c.execute("SELECT username FROM users ORDER BY id")]
    assert names == ["admin", "key:tok1"]


def test_the_owner_row_can_never_sign_in(tmp_data_dir, client):
    _db, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    assert _call(client, "GET", "/api/chat2/_whoami", k).status_code == 200
    r = client.post("/api/auth/login", json={"username": "key:tok1", "password": "x"})
    assert r.status_code == 401


def test_a_key_holders_turn_runs_on_their_own_key(tmp_data_dir, client):
    _db, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    chat = _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"}).json()
    sent = _turn(client, k, chat["id"])
    assert "authorization" not in {h.lower() for h in sent.headers}
    token_id, _, secret = sent.headers[CHAT_AS_HEADER].rpartition(":")
    assert token_id == "tok1" and secret == client.app.state.chat_as_secret
    # an admin's turn still runs on the playground key
    a = admin
    chat = _call(client, "POST", "/api/chat2/chats", a, json={"model": "qwen"}).json()
    sent = _turn(client, a, chat["id"])
    assert sent.headers["authorization"].startswith("Bearer vw_")
    assert CHAT_AS_HEADER not in sent.headers


def test_the_model_list_is_the_keys(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    assert [m["id"] for m in _call(client, "GET", "/api/chat2/models", k).json()["models"]] == [
        "qwen"
    ]
    with sqlite3.connect(db_path) as c:
        c.execute("UPDATE api_tokens SET allowed_models = 'other' WHERE id = 'tok1'")
    client.app.state.token_cache.__init__()  # the direct write bypassed the repo's invalidation
    assert _call(client, "GET", "/api/chat2/models", k).json()["models"] == []
    assert [m["id"] for m in _call(client, "GET", "/api/chat2/models", admin).json()["models"]] == [
        "qwen"
    ]


def _v1_models(app, headers, host="127.0.0.1"):
    async def go():
        transport = httpx.ASGITransport(app=app, client=(host, 40000))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.get("/v1/models", headers=headers)

    return anyio.run(go)


def test_the_proxy_runs_a_loopback_call_as_the_key_only_with_the_secret(tmp_data_dir, client):
    _db, _plaintext, _admin = _ready_key(client, tmp_data_dir)
    app = client.app
    good = chat_as_headers(app.state, "tok1")
    assert _v1_models(app, good).status_code == 200
    assert _v1_models(app, {CHAT_AS_HEADER: "tok1:wrong"}).status_code == 401
    assert _v1_models(app, {CHAT_AS_HEADER: "nokey:" + app.state.chat_as_secret}).status_code == 401
    assert _v1_models(app, good, host="10.0.0.5").status_code == 401  # not a loopback client
    with sqlite3.connect(_db) as c:
        c.execute("UPDATE api_tokens SET paused_at = datetime('now') WHERE id = 'tok1'")
    app.state.token_cache.__init__()
    assert _v1_models(app, good).status_code == 403  # a paused key stays paused


def test_chats_follow_the_key_through_a_rotation(tmp_data_dir, client):
    _db, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    chat = _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"}).json()
    r = _call(client, "POST", "/api/me/key/rotate", k, json={"grace_hours": 0})
    assert r.status_code == 201, r.text
    k2 = _key(client, r.json()["plaintext"])
    listed = [c["id"] for c in _call(client, "GET", "/api/chat2/chats", k2).json()["chats"]]
    assert listed == [chat["id"]]


def test_the_internal_header_never_leaves_for_an_engine_or_anthropic():
    from app.router.passthrough import request_headers_for_upstream

    out = request_headers_for_upstream({CHAT_AS_HEADER: "tok1:s", "content-type": "x"})
    assert CHAT_AS_HEADER not in out and out["content-type"] == "x"
