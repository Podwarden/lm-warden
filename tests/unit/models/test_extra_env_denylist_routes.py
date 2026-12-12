"""The ``extra_env`` deny rule on every write door and at load.

A key that names a plugin, a path, a directory or a configuration file, or that turns
on an engine development switch, is refused with a 422 naming the key: on register
(``POST /api/models``), on the settings PATCH and on a template save. A row stored
before the rule existed is refused at ``POST /api/models/{id}/load`` before the
model is claimed, with the same 422, until the key is removed.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.system import lmw_internal
from tests.conftest import csrf_header, jwt_login, seed_admin_user
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "5c" * 32

DENIED = [
    "NCCL_NET_PLUGIN",
    "NCCL_TUNER_PLUGIN",
    "TRITON_CACHE_DIR",
    "VLLM_LOGGING_CONFIG_PATH",
    "VLLM_SERVER_DEV_MODE",
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    "VLLM_PLUGINS",
    "VLLM_ALLOW_INSECURE_SERIALIZATION",
    "VLLM_CONFIGURE_LOGGING",
    "NCCL_DEBUG_FILE",
    "TORCH_HOME",
    "VLLM_CACHE_ROOT",
]

#: Not plain environment variable names: refused whatever the allowlist says.
BAD_NAMES = ["VLLM_PLUGINS=a,", "A\nB", "A\x00B", "9LIVES", "", "NCCL_DÉBUG"]


def _strings(value: object) -> list[str]:
    """Every string in a JSON answer (a 422's detail may be a list of errors)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _names(r, key: str) -> bool:
    """Whether the answer names ``key`` with its escapes shown."""
    return any(repr(key) in s for s in _strings(r.json()))


@pytest.fixture
def auth(client: TestClient, tmp_data_dir: Path) -> dict[str, str]:
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0, 1])
    return {**jwt_login(client), **csrf_header(client)}


def _db(tmp_data_dir: Path) -> Path:
    return tmp_data_dir / "vllm-warden.db"


def _register(client: TestClient, auth: dict[str, str], extra_env: dict[str, str], name="m"):
    return client.post(
        "/api/models",
        json={
            "served_model_name": name,
            "hf_repo": "o/r",
            "gpu_indices": [0],
            "extra_env": extra_env,
        },
        headers=auth,
    )


def _insert_row(db_path: Path, extra_env: dict[str, str], model_id: str = "m1") -> None:
    """A row as an earlier version stored it, bypassing today's write checks."""
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, "
            "gpu_indices, tensor_parallel_size, dtype, max_model_len, "
            "gpu_memory_utilization, trust_remote_code, extra_args, extra_env, status, "
            "pulled_bytes, pulled_total, last_error) "
            "VALUES (?, ?, 'o/r', 'main', '[0]', 1, NULL, NULL, 0.9, 0, '[]', ?, 'pulled', "
            "0, NULL, NULL)",
            (model_id, model_id, json.dumps(extra_env)),
        )
        db.commit()


def _status(db_path: Path, model_id: str = "m1") -> str:
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT status FROM models WHERE id = ?", (model_id,)).fetchone()[0]


# ---- write doors -------------------------------------------------------------


@pytest.mark.parametrize("key", DENIED)
def test_register_refuses_a_denied_key(client, auth, tmp_data_dir, key):
    r = _register(client, auth, {"NCCL_DEBUG": "INFO", key: "1"})
    assert r.status_code == 422, r.text
    assert key in r.text
    with sqlite3.connect(_db(tmp_data_dir)) as db:
        assert db.execute("SELECT COUNT(*) FROM models").fetchone()[0] == 0


def test_register_accepts_an_ordinary_prefixed_key(client, auth, tmp_data_dir):
    r = _register(client, auth, {"NCCL_DEBUG": "INFO"})
    assert r.status_code == 201, r.text
    with sqlite3.connect(_db(tmp_data_dir)) as db:
        row = db.execute("SELECT extra_env FROM models").fetchone()
    assert json.loads(row[0]) == {"NCCL_DEBUG": "INFO"}


@pytest.mark.parametrize("key", DENIED)
def test_settings_patch_refuses_a_denied_key(client, auth, tmp_data_dir, key):
    _insert_row(_db(tmp_data_dir), {})
    r = client.patch("/api/models/m1/settings", json={"extra_env": {key: "1"}}, headers=auth)
    assert r.status_code == 422, r.text
    assert key in r.text


def test_settings_patch_removes_a_stored_denied_key(client, auth, tmp_data_dir):
    """The way out for a row stored before the rule: write extra_env without the key."""
    _insert_row(_db(tmp_data_dir), {"NCCL_DEBUG": "INFO", "NCCL_NET_PLUGIN": "/x.so"})
    r = client.patch(
        "/api/models/m1/settings", json={"extra_env": {"NCCL_DEBUG": "INFO"}}, headers=auth
    )
    assert r.status_code == 200, r.text
    with sqlite3.connect(_db(tmp_data_dir)) as db:
        row = db.execute("SELECT extra_env FROM models WHERE id = 'm1'").fetchone()
    assert json.loads(row[0]) == {"NCCL_DEBUG": "INFO"}


@pytest.mark.parametrize("key", DENIED)
def test_template_save_refuses_a_denied_key(client, auth, key):
    r = client.post(
        "/api/models/templates",
        json={"id": "t1", "label": "t1", "hf_repo": "o/r", "extra_env": {key: "1"}},
        headers=auth,
    )
    assert r.status_code == 422, r.text
    assert key in r.text


@pytest.mark.parametrize("key", BAD_NAMES)
def test_every_write_door_refuses_a_key_that_is_not_an_env_name(client, auth, tmp_data_dir, key):
    r = _register(client, auth, {"NCCL_DEBUG": "INFO", key: "x"})
    assert r.status_code == 422, r.text
    assert _names(r, key), r.text
    _insert_row(_db(tmp_data_dir), {})
    r = client.patch("/api/models/m1/settings", json={"extra_env": {key: "x"}}, headers=auth)
    assert r.status_code == 422, r.text
    assert _names(r, key), r.text
    r = client.post(
        "/api/models/templates",
        json={"id": "t1", "label": "t1", "hf_repo": "o/r", "extra_env": {key: "x"}},
        headers=auth,
    )
    assert r.status_code == 422, r.text
    assert _names(r, key), r.text


def test_a_value_with_a_nul_is_refused_at_write(client, auth):
    r = _register(client, auth, {"NCCL_DEBUG": "IN\x00FO"})
    assert r.status_code == 422, r.text
    assert "NUL" in r.text


# ---- load --------------------------------------------------------------------


@pytest.fixture
def lmw(client, monkeypatch) -> FakeLmw:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    return fake


@pytest.mark.parametrize(
    "key",
    [
        "NCCL_NET_PLUGIN",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_PLUGINS",
        "VLLM_ALLOW_INSECURE_SERIALIZATION",
        "TRITON_HOME",
        *BAD_NAMES,
    ],
)
def test_load_refuses_a_stored_denied_key_before_the_claim(client, auth, tmp_data_dir, lmw, key):
    _insert_row(_db(tmp_data_dir), {"NCCL_DEBUG": "INFO", key: "1"})
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 422, r.text
    assert repr(key) in r.json()["detail"]
    # Nothing was claimed and nothing was loaded; the row can be loaded once fixed.
    assert not any(p.endswith(("/claim", "/load")) for p in lmw.paths()), lmw.paths()
    assert lmw.claims == {}
    assert _status(_db(tmp_data_dir)) == "pulled"
