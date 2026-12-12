"""#369: the admin model API reports how each model's tokens are counted."""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db.database import open_db
from app.db.repos.models import ModelRepo, ModelRow
from app.proxy.tokenizers import CountingStatus
from tests.conftest import csrf_header, jwt_login, seed_admin_user


def _row(model_id: str) -> ModelRow:
    return ModelRow(
        id=model_id,
        served_model_name=model_id,
        hf_repo="org/repo",
        hf_revision="main",
        gpu_indices=[0],
        tensor_parallel_size=1,
        dtype="auto",
        max_model_len=2048,
        gpu_memory_utilization=0.9,
        trust_remote_code=False,
        extra_args=[],
        status="pulled",
        pulled_bytes=0,
        pulled_total=None,
        last_error=None,
        extra_env={},
    )


@pytest.fixture
def auth(client: TestClient, tmp_data_dir: Path) -> dict[str, str]:
    db_path = tmp_data_dir / "vllm-warden.db"
    seed_admin_user(db_path, allowed_gpu_indices=[0])

    async def _seed():
        async with open_db(str(db_path)) as db:
            await ModelRepo(db).insert(_row("m1"))
            await ModelRepo(db).insert(_row("m2"))

    asyncio.run(_seed())
    return {**jwt_login(client), **csrf_header(client)}


def test_list_and_detail_carry_the_counting_status(client: TestClient, auth, monkeypatch):
    status = CountingStatus("engine", "no local tokenizer: not cached", "repo:o/m@main")
    monkeypatch.setattr(
        client.app.state.tokenizers, "status", lambda mid: status if mid == "m1" else None
    )
    expected = {
        "mode": "engine",
        "reason": "no local tokenizer: not cached",
        "source": "repo:o/m@main",
    }
    assert client.get("/api/models/m1", headers=auth).json()["token_counting"] == expected
    listed = {m["id"]: m for m in client.get("/api/models", headers=auth).json()["models"]}
    assert listed["m1"]["token_counting"] == expected
    # not measured yet: null, on both routes
    assert listed["m2"]["token_counting"] is None
    assert client.get("/api/models/m2", headers=auth).json()["token_counting"] is None


def test_no_tokenizer_cache_means_null(client: TestClient, auth):
    del client.app.state.tokenizers
    assert client.get("/api/models/m1", headers=auth).json()["token_counting"] is None
    assert client.get("/api/models", headers=auth).json()["models"][0]["token_counting"] is None


def test_openapi_types_the_field():
    from app.models.schemas import ModelOut, TokenCountingOut

    assert "token_counting" in ModelOut.model_fields
    assert set(TokenCountingOut.model_fields) == {"mode", "reason", "source"}
