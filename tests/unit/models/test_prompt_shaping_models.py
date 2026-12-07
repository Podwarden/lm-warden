"""``models.prompt_shaping`` (#363, migration 0071): on by default, live-editable."""

import pytest
from fastapi.testclient import TestClient

from tests.conftest import csrf_header, jwt_login
from tests.unit.models.test_thinking_policy_models import _get, _seed
from tests.unit.models.test_thinking_policy_models import db_path as db_path  # noqa: F401


@pytest.fixture
def auth(client: TestClient) -> dict[str, str]:
    return {**jwt_login(client), **csrf_header(client)}


def test_default_is_on(db_path):  # noqa: F811
    _seed(db_path)
    assert _get(db_path).prompt_shaping is True


def test_patch_round_trips_while_loaded(client, db_path, auth):  # noqa: F811
    _seed(db_path, status="loaded")
    r = client.patch("/api/models/m1/settings", json={"prompt_shaping": False}, headers=auth)
    assert r.status_code == 200, r.text
    assert _get(db_path).prompt_shaping is False
    assert client.get("/api/models/m1", headers=auth).json()["prompt_shaping"] is False
    r = client.patch("/api/models/m1/settings", json={"prompt_shaping": True}, headers=auth)
    assert r.status_code == 200 and _get(db_path).prompt_shaping is True


def test_patch_refuses_junk(client, db_path, auth):  # noqa: F811
    _seed(db_path)
    for bad in ("maybe", None, 5):
        r = client.patch("/api/models/m1/settings", json={"prompt_shaping": bad}, headers=auth)
        assert r.status_code in (400, 422), (bad, r.text)
    assert _get(db_path).prompt_shaping is True
