"""Runtime setting ``prompt_shaping`` (#363): a boolean, no restart, on when absent."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.settings.routes_api import RUNTIME_KEYS
from tests.conftest import csrf_header, jwt_login, seed_admin_user

URL = "/api/settings/runtime"


@pytest.fixture
def auth(client: TestClient, tmp_data_dir: Path) -> dict[str, str]:
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0])
    return {**jwt_login(client), **csrf_header(client)}


def test_restart_class_is_none() -> None:
    assert RUNTIME_KEYS["prompt_shaping"] == "none"


def test_absent_means_on(client, auth) -> None:
    assert client.app.state.prompt_shaping_on is True


@pytest.mark.parametrize("value,on", [(False, False), ("off", False), (True, True), ("yes", True)])
def test_accepts_booleans_and_refreshes_the_proxy_flag(client, auth, value, on) -> None:
    r = client.patch(URL, json={"prompt_shaping": value}, headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["requires_restart_kinds"] == []
    assert client.app.state.prompt_shaping_on is on
    assert client.get(URL, headers=auth).json()["prompt_shaping"] in (on, str(on).lower())


def test_rejects_maybe(client, auth) -> None:
    assert client.patch(URL, json={"prompt_shaping": "maybe"}, headers=auth).status_code == 422
    assert client.app.state.prompt_shaping_on is True
