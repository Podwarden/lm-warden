"""Chat for a key holder (signed in with their API key): their own chats, on their own key.

The chats belong to a hidden owner row of the key's rotation lineage; a turn runs as the key
through the proxy's loopback header (app/proxy/auth.py CHAT_AS_HEADER), never the playground
key; the model list is the key's."""

from __future__ import annotations

import asyncio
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


def test_deleting_an_older_key_of_the_family_keeps_the_chats(tmp_data_dir, client):
    """The owner row is the family's (``kv_tenant_id``), not the first key's: deleting that
    key, which nulls its successor's ``rotated_from``, moves nothing."""
    _db, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    chat = _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"}).json()
    r = _call(client, "POST", "/api/me/key/rotate", k, json={"grace_hours": 24})
    k2 = _key(client, r.json()["plaintext"])
    assert _call(client, "DELETE", "/api/tokens/tok1", admin).status_code == 204
    listed = [c["id"] for c in _call(client, "GET", "/api/chat2/chats", k2).json()["chats"]]
    assert listed == [chat["id"]]


def _attach(db_path, data_dir, user_id, chat_id):
    sha = "ab" * 32
    f = data_dir / "chat2" / str(user_id) / f"{sha}.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"png")
    with sqlite3.connect(db_path) as c:
        c.execute(
            "INSERT INTO attachments(id, user_id, chat_id, kind, mime, size_bytes, sha256, "
            "created_at) VALUES (?, ?, ?, 'image', 'image/png', 3, ?, '2026-12-07T00:00:00.000Z')",
            (f"att-{user_id}", user_id, chat_id, sha),
        )
    return f


def test_deleting_the_familys_last_key_deletes_its_chats(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    mine = _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"}).json()
    theirs = _call(client, "POST", "/api/chat2/chats", admin, json={"model": "qwen"}).json()
    with sqlite3.connect(db_path) as c:
        (owner,) = c.execute("SELECT id FROM users WHERE username = 'key:tok1'").fetchone()
        (admin_id,) = c.execute("SELECT id FROM users WHERE username = 'admin'").fetchone()
    data_dir = client.app.state.settings.data_dir
    my_file = _attach(db_path, data_dir, owner, mine["id"])
    their_file = _attach(db_path, data_dir, admin_id, theirs["id"])
    name = _call(client, "GET", "/api/me/key", k).json()["name"]
    r = _call(client, "POST", "/api/me/key/revoke", k, json={"confirm_name": name})
    assert r.status_code == 204, r.text
    with sqlite3.connect(db_path) as c:
        assert c.execute("SELECT COUNT(*) FROM users WHERE id = ?", (owner,)).fetchone() == (0,)
        assert c.execute("SELECT user_id FROM chats").fetchall() == [(admin_id,)]
        assert c.execute("SELECT user_id FROM attachments").fetchall() == [(admin_id,)]
    assert not my_file.parent.exists()
    assert their_file.exists()


def test_a_family_that_never_chatted_is_deleted_as_before(tmp_data_dir, client):
    db_path, _plaintext, admin = _ready_key(client, tmp_data_dir)
    assert _call(client, "DELETE", "/api/tokens/tok1", admin).status_code == 204
    with sqlite3.connect(db_path) as c:
        assert c.execute("SELECT username FROM users").fetchall() == [("admin",)]


def test_revoking_rotating_or_pausing_a_key_cancels_its_chat_turns(tmp_data_dir, client):
    _db, plaintext, admin = _ready_key(client, tmp_data_dir)
    live = client.app.state.chat2_live_turns
    with patch.object(live, "cancel_key", wraps=live.cancel_key) as cancel:
        r = _call(client, "PATCH", "/api/tokens/tok1", admin, json={"paused": True})
        assert r.status_code == 200, r.text
        assert cancel.call_args.args == ("tok1",)
        _call(client, "PATCH", "/api/tokens/tok1", admin, json={"paused": False})
        r = _call(client, "POST", "/api/tokens/tok1/rotate", admin, json={"grace_hours": 1})
        assert r.status_code == 201, r.text
        assert cancel.call_args.args == ("tok1",)
        new_id = r.json()["id"]
        assert _call(client, "DELETE", f"/api/tokens/{new_id}", admin).status_code == 204
        assert cancel.call_args.args == (new_id,)


def test_cancel_key_cancels_only_that_keys_running_turns():
    from app.chat2.live import LiveTurns

    async def go():
        reg = LiveTurns()
        turns = {}
        for chat, tok in (("c1", "tok1"), ("c2", "tok2"), ("c3", None), ("c4", "tok1")):
            lv = reg.start(chat, request_id="r", message_id="m", token_id=tok)
            lv.task = asyncio.ensure_future(asyncio.sleep(60))
            turns[chat] = lv
        await asyncio.sleep(0)
        got = reg.cancel_key("tok1")
        await asyncio.gather(*got, return_exceptions=True)
        cancelled = sorted(c for c, lv in turns.items() if lv.task.cancelled())
        assert cancelled == ["c1", "c4"]
        assert sorted(lv.chat_id for lv in turns.values() if lv.task.cancelled()) == ["c1", "c4"]
        got = reg.cancel_chats({"c2"})
        await asyncio.gather(*got, return_exceptions=True)
        assert turns["c2"].task.cancelled() and not turns["c3"].task.cancelled()
        turns["c3"].task.cancel()

    asyncio.run(go())


def test_a_purge_waits_for_a_cancelled_turn_to_write_its_tail(tmp_data_dir, client):
    """The turn lock is released only after the aborted tail is written: the purge deletes
    nothing until then, so the tail never lands in a deleted chat."""
    from app.chat2.identity import purge_key_owner
    from app.chat2.locks import TurnLocks

    db_path, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    chat = _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"}).json()
    settings = client.app.state.settings

    async def go():
        locks = TurnLocks()
        locks.try_acquire(chat["id"])
        seen = []

        async def tail():
            await asyncio.sleep(0.2)
            with sqlite3.connect(db_path) as c:
                seen.append(c.execute("SELECT COUNT(*) FROM chats").fetchone()[0])
            locks.release(chat["id"])

        writer = asyncio.ensure_future(tail())
        assert await purge_key_owner(settings, "tok1", locks=locks) is not None
        await writer
        return seen

    assert anyio.run(go) == [1]  # the chat was still there when the tail was written
    with sqlite3.connect(db_path) as c:
        assert c.execute("SELECT COUNT(*) FROM chats").fetchone() == (0,)


def test_the_collector_purges_an_owner_row_whose_family_is_gone(tmp_data_dir, client):
    from app.chat2.gc import collect_once

    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    _call(client, "POST", "/api/chat2/chats", k, json={"model": "qwen"})
    with sqlite3.connect(db_path) as c:  # a key row gone without the purge (a racing sign-in)
        c.execute("PRAGMA foreign_keys = ON")
        c.execute("DELETE FROM api_tokens WHERE id = 'tok1'")
        c.execute("INSERT INTO users(username, password_hash) VALUES ('key:other', 'x')")
    rep = anyio.run(collect_once, client.app.state.settings)
    assert rep.purged_key_owners == 2
    with sqlite3.connect(db_path) as c:
        assert c.execute("SELECT username FROM users").fetchall() == [("admin",)]
        assert c.execute("SELECT COUNT(*) FROM chats").fetchone() == (0,)


def test_a_cancelled_turn_is_not_cancelled_twice():
    from app.chat2.live import LiveTurns

    async def go():
        reg = LiveTurns()
        lv = reg.start("c1", request_id="r", message_id="m", token_id="tok1")
        lv.task = asyncio.ensure_future(asyncio.sleep(60))
        await asyncio.sleep(0)
        assert reg.cancel_key("tok1") == [lv.task]
        assert reg.cancel_chats({"c1"}) == []
        await asyncio.gather(lv.task, return_exceptions=True)

    asyncio.run(go())


def test_a_v2026_12_07_1_owner_row_is_adopted_not_swept(tmp_data_dir, client):
    """That release named the row after the first key of the chain still present: after its
    root was deleted, a successor's id. The successor's next sign-in takes the row over."""
    from app.chat2.gc import collect_once

    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _key(client, plaintext)
    r = _call(client, "POST", "/api/me/key/rotate", k, json={"grace_hours": 24})
    new_id, k2_plain = r.json()["id"], r.json()["plaintext"]
    assert _call(client, "DELETE", "/api/tokens/tok1", admin).status_code == 204
    with sqlite3.connect(db_path) as c:
        c.execute("INSERT INTO users(username, password_hash) VALUES (?, 'x')", (f"key:{new_id}",))
        (uid,) = c.execute("SELECT id FROM users WHERE username = ?", (f"key:{new_id}",)).fetchone()
        c.execute(
            "INSERT INTO chats(id, user_id, title, model, settings_json, created_at, updated_at) "
            "VALUES ('old-chat', ?, 't', 'qwen', '{}', '2026-12-07T00:00:00.000Z', "
            "'2026-12-07T00:00:00.000Z')",
            (uid,),
        )
    assert anyio.run(collect_once, client.app.state.settings).purged_key_owners == 0
    k2 = _key(client, k2_plain)
    listed = [c["id"] for c in _call(client, "GET", "/api/chat2/chats", k2).json()["chats"]]
    assert listed == ["old-chat"]
    with sqlite3.connect(db_path) as c:
        names = [r[0] for r in c.execute("SELECT username FROM users ORDER BY id")]
    assert names == ["admin", "key:tok1"]
