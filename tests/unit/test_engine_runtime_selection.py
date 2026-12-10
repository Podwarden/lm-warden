"""``lmw`` is the only engine runtime (app/main.py). ``VW_ENGINE_SPAWN`` is warned
about and ignored, and without ``lmw`` the app still starts: its engine calls
fail as ``lmw_internal.Unavailable("LMW_INTERNAL_URL not set")``."""

from __future__ import annotations

import logging
import sqlite3

import pytest

from app.runtime.lmw_supervisor import LmwPortAllocator, LmwSupervisor
from app.system import lmw_internal
from tests.conftest import csrf_header, jwt_login, seed_admin_user
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "cd" * 32
WARNING = (
    "VW_ENGINE_SPAWN=%r is ignored: lmw starts the engines (the Python engine path was removed)"
)


def _spawn_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == "app.main" and r.msg == WARNING]


@pytest.mark.parametrize("value", ["python", "lmw", "rust"])
def test_engine_spawn_set_is_warned_and_ignored(client_factory, monkeypatch, caplog, value):
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    monkeypatch.setattr(lmw_internal, "_transport", FakeLmw(secret=SECRET).transport())
    monkeypatch.setenv("VW_ENGINE_SPAWN", value)
    caplog.set_level(logging.WARNING, logger="app.main")
    with client_factory() as c:
        assert type(c.app.state.supervisor) is LmwSupervisor
        assert type(c.app.state.port_allocator) is LmwPortAllocator
    [rec] = _spawn_warnings(caplog)
    assert rec.levelno == logging.WARNING
    assert rec.args == (value,)


@pytest.mark.parametrize("value", [None, ""])
def test_engine_spawn_unset_or_empty_is_not_warned(client_factory, monkeypatch, caplog, value):
    if value is None:
        monkeypatch.delenv("VW_ENGINE_SPAWN", raising=False)
    else:
        monkeypatch.setenv("VW_ENGINE_SPAWN", value)
    caplog.set_level(logging.WARNING, logger="app.main")
    with client_factory() as c:
        assert type(c.app.state.supervisor) is LmwSupervisor
    assert _spawn_warnings(caplog) == []


class _Gpu:
    def __init__(self, index: int) -> None:
        self.index = index
        self.memory_total_mib = 16376


class _Snap:
    def __init__(self) -> None:
        self.gpus = [_Gpu(0)]
        self.apps: list = []
        self.probe_error = None


class _Probe:
    async def get(self) -> _Snap:
        return _Snap()


def _seed_pulled_model(db_path) -> None:
    seed_admin_user(db_path, allowed_gpu_indices=[0])
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, "
            "gpu_indices, tensor_parallel_size, dtype, max_model_len, "
            "gpu_memory_utilization, trust_remote_code, extra_args, status, "
            "pulled_bytes, pulled_total, last_error) "
            "VALUES ('qwen', 'qwen', 'o/r', 'main', '[0]', 1, NULL, NULL, 0.9, 0, '[]', "
            "'pulled', 0, NULL, NULL)"
        )
        db.commit()


def test_without_lmw_the_app_starts_and_a_load_fails_cleanly(tmp_data_dir, client):
    assert not lmw_internal.enabled()
    assert client.get("/healthz").status_code == 200
    assert type(client.app.state.supervisor) is LmwSupervisor
    db_path = tmp_data_dir / "vllm-warden.db"
    _seed_pulled_model(db_path)
    client.app.state.gpu_probe_cache = _Probe()
    auth = jwt_login(client)

    # The route's first call to lmw is the model claim, before the row is touched:
    # it raises Unavailable (a 500 on the wire), and the row stays as it was.
    with pytest.raises(lmw_internal.Unavailable) as exc:
        client.post("/api/models/qwen/load", headers={**auth, **csrf_header(client)})
    assert exc.value.reason == "LMW_INTERNAL_URL not set"
    with sqlite3.connect(db_path) as db:
        row = db.execute("SELECT status, last_error FROM models WHERE id='qwen'").fetchone()
    assert row == ("pulled", None)
    assert client.app.state.port_allocator._out == {}
    assert client.get("/healthz").status_code == 200


async def test_without_lmw_a_supervisor_load_fails_with_the_unavailable_text(tmp_path):
    """What ``_start_engine_lmw`` writes into ``last_error`` when ``sup.load`` raises."""
    from app.main import _build_supervisor

    class _Settings:
        load_max_s = 7200.0
        engine_driver = "local"
        hf_cache_dir = str(tmp_path / "hf")
        data_dir = str(tmp_path)
        hf_token_path = str(tmp_path / "hf-token")
        engine_log_max_bytes = 0

    class _Model:
        id = "qwen"
        hf_repo = "o/r"
        hf_revision = "main"
        served_model_name = "qwen"
        gpu_indices = [0]
        tensor_parallel_size = 1
        max_model_len = 8192
        dtype = "auto"
        gpu_memory_utilization = 0.9
        extra_env: dict = {}

    ports, sup = await _build_supervisor(_Settings(), profile="linux", kv_store=None)
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await sup.load(_Model(), port=10000)
    assert exc.value.reason == ("lmw could not set the load admission: LMW_INTERNAL_URL not set")
    assert ports._out == {}
