"""The key holder's own reasoning settings (0073): a default level and a budget under the
admin's cap. The holder sets them on /api/me/key, the admin on /api/tokens/{id}."""

from __future__ import annotations

import sqlite3

from tests.conftest import csrf_header
from tests.unit.stats.test_forest_routes import _forest_login, _ready_key


def _cols(db_path, tid="tok1"):
    with sqlite3.connect(db_path) as c:
        return c.execute(
            "SELECT reasoning_budget, holder_reasoning_budget, holder_reasoning_effort "
            "FROM api_tokens WHERE id = ?",
            (tid,),
        ).fetchone()


def test_holder_sets_and_clears_their_level_and_budget(tmp_data_dir, client):
    db_path, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _forest_login(client, plaintext)
    got = client.get("/api/me/key", headers=k).json()
    assert got["holder_reasoning_budget"] is None and got["holder_reasoning_effort"] is None
    r = client.patch(
        "/api/me/key", json={"reasoning_effort": "high", "reasoning_budget": 10000}, headers=k
    )
    assert r.status_code == 200, r.text
    assert r.json()["holder_reasoning_effort"] == "high"
    assert r.json()["holder_reasoning_budget"] == 10000
    assert _cols(db_path) == (None, 10000, "high")
    # omitted: left alone; null: cleared
    assert client.patch("/api/me/key", json={"name": "lap"}, headers=k).status_code == 200
    assert _cols(db_path) == (None, 10000, "high")
    r = client.patch("/api/me/key", json={"reasoning_budget": None}, headers=k)
    assert r.status_code == 200 and _cols(db_path) == (None, None, "high")
    r = client.patch("/api/me/key", json={"reasoning_effort": None}, headers=k)
    assert r.status_code == 200 and _cols(db_path) == (None, None, None)


def test_holder_budget_cannot_exceed_the_admins_cap(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    h = {**admin, **csrf_header(client)}
    assert (
        client.patch("/api/tokens/tok1", json={"reasoning_budget": 8000}, headers=h).status_code
        == 200
    )
    k = _forest_login(client, plaintext)
    r = client.patch("/api/me/key", json={"reasoning_budget": 9000, "name": "renamed"}, headers=k)
    assert r.status_code == 422 and "8000" in r.text
    assert _cols(db_path) == (8000, None, None)
    assert client.get("/api/me/key", headers=k).json()["name"] != "renamed"  # nothing applied
    r = client.patch("/api/me/key", json={"reasoning_budget": 8000}, headers=k)
    assert r.status_code == 200 and _cols(db_path) == (8000, 8000, None)


def test_holder_input_is_validated(tmp_data_dir, client):
    db_path, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _forest_login(client, plaintext)
    for body in (
        {"reasoning_effort": "xhigh"},
        {"reasoning_budget": 0},
        {"reasoning_budget": "100"},
        {"reasoning_budget": True},
        {"holder_reasoning_budget": 100},
    ):
        assert client.patch("/api/me/key", json=body, headers=k).status_code == 422, body
    assert _cols(db_path) == (None, None, None)


def test_admin_sets_the_holders_settings_too(tmp_data_dir, client):
    db_path, _plaintext, admin = _ready_key(client, tmp_data_dir)
    h = {**admin, **csrf_header(client)}
    r = client.patch(
        "/api/tokens/tok1",
        json={"holder_reasoning_budget": 6000, "holder_reasoning_effort": "medium"},
        headers=h,
    )
    assert r.status_code == 200, r.text
    assert r.json()["holder_reasoning_budget"] == 6000
    assert r.json()["holder_reasoning_effort"] == "medium"
    assert _cols(db_path) == (None, 6000, "medium")
    got = client.get("/api/tokens/tok1", headers=admin).json()
    assert got["holder_reasoning_effort"] == "medium"


def _audited(client):
    from unittest.mock import MagicMock

    rec = MagicMock()
    client.app.state.admin_audit = rec
    return lambda: [c.kwargs["path"] for c in rec.record.call_args_list]


def test_a_reasoning_change_writes_an_audit_row(tmp_data_dir, client):
    _db, plaintext, admin = _ready_key(client, tmp_data_dir)
    paths = _audited(client)
    k = _forest_login(client, plaintext)
    r = client.patch(
        "/api/me/key", json={"reasoning_effort": "low", "reasoning_budget": 3000}, headers=k
    )
    assert r.status_code == 200, r.text
    got = [p for p in paths() if "key.holder_" in p]
    assert sorted(p.split(" ")[-1] for p in got) == [
        "key.holder_reasoning_budget=3000",
        "key.holder_reasoning_effort=low",
    ]
    # the same values again change nothing and write nothing
    client.patch("/api/me/key", json={"reasoning_budget": 3000}, headers=k)
    assert len([p for p in paths() if "key.holder_" in p]) == 2
    h = {**admin, **csrf_header(client)}
    r = client.patch(
        "/api/tokens/tok1",
        json={"reasoning_budget": 9000, "holder_reasoning_budget": None},
        headers=h,
    )
    assert r.status_code == 200, r.text
    tail = [p.split(" ")[-1] for p in paths() if "key.reasoning" in p or "key.holder_" in p][-2:]
    assert sorted(tail) == ["key.holder_reasoning_budget=none", "key.reasoning_budget=9000"]
