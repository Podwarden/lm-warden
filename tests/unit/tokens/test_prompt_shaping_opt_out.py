"""Prompt shaping opt-outs on a key (#363, migration 0071): the admin's and the holder's
own switch, each written to its own column; a holder cannot set the admin's."""

from __future__ import annotations

import sqlite3

from tests.conftest import csrf_header
from tests.unit.stats.test_forest_routes import _forest_login, _ready_key


def _cols(db_path, tid="tok1"):
    with sqlite3.connect(db_path) as c:
        return c.execute(
            "SELECT prompt_shaping_admin_off, prompt_shaping_holder_off FROM api_tokens WHERE id = ?",
            (tid,),
        ).fetchone()


def test_defaults_are_on(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    assert _cols(db_path) == (0, 0)
    got = client.get("/api/tokens/tok1", headers=admin).json()
    assert got["prompt_shaping_off"] is False
    assert got["prompt_shaping_holder_off"] is False


def test_admin_patch_sets_admin_column_only(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    h = {**admin, **csrf_header(client)}
    r = client.patch("/api/tokens/tok1", json={"prompt_shaping_off": True}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json()["prompt_shaping_off"] is True
    assert _cols(db_path) == (1, 0)
    assert (
        client.patch("/api/tokens/tok1", json={"prompt_shaping_off": None}, headers=h).status_code
        == 422
    )
    r = client.patch("/api/tokens/tok1", json={"prompt_shaping_off": False}, headers=h)
    assert r.status_code == 200 and _cols(db_path) == (0, 0)


def test_holder_patch_sets_holder_column_only(tmp_data_dir, client):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    k = _forest_login(client, plaintext)
    got = client.get("/api/me/key", headers=k).json()
    assert got["prompt_shaping_off"] is False and got["prompt_shaping_admin_off"] is False
    r = client.patch("/api/me/key", json={"prompt_shaping_off": True}, headers=k)
    assert r.status_code == 200, r.text
    assert r.json()["prompt_shaping_off"] is True
    assert r.json()["prompt_shaping_admin_off"] is False
    assert _cols(db_path) == (0, 1)
    # The admin's switch shows to the holder read-only, apart from their own.
    h = {**admin, **csrf_header(client)}
    client.patch("/api/tokens/tok1", json={"prompt_shaping_off": True}, headers=h)
    got = client.get("/api/me/key", headers=k).json()
    assert got["prompt_shaping_off"] is True and got["prompt_shaping_admin_off"] is True


def test_holder_cannot_set_the_admin_column_or_null(tmp_data_dir, client):
    db_path, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _forest_login(client, plaintext)
    r = client.patch("/api/me/key", json={"prompt_shaping_admin_off": True}, headers=k)
    assert r.status_code == 422
    assert (
        client.patch("/api/me/key", json={"prompt_shaping_off": None}, headers=k).status_code == 422
    )
    assert _cols(db_path) == (0, 0)


def test_omitting_the_field_leaves_it_alone(tmp_data_dir, client):
    db_path, plaintext, _admin = _ready_key(client, tmp_data_dir)
    k = _forest_login(client, plaintext)
    client.patch("/api/me/key", json={"prompt_shaping_off": True}, headers=k)
    assert client.patch("/api/me/key", json={"name": "lap"}, headers=k).status_code == 200
    assert _cols(db_path) == (0, 1)
