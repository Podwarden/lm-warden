"""The 503 "ready in ..." estimate behind lmw (MR4b-2): ``_load_eta_s`` reads
the load's ``usual_total_s`` and ``elapsed_s`` from lmw's snapshot
(``GET /internal/v1/load-progress/<id>``) instead of the in-process registry,
with today's texts (tests/unit/proxy/test_model_unavailable.py), and no
estimate when lmw cannot answer.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from app.runtime.engine.lmw_driver import LmwSubprocessDriver
from app.runtime.lmw_supervisor import LmwSupervisor
from app.system import lmw_internal
from tests.unit.proxy.test_model_unavailable import CHAT, _lmw, _seed
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "12" * 32


@pytest.fixture
def served(tmp_data_dir, client):
    client.get("/healthz")
    return tmp_data_dir / "vllm-warden.db"


@pytest.fixture
def lmw(client, monkeypatch) -> Any:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    settings = client.app.state.settings
    before = client.app.state.supervisor
    client.app.state.supervisor = LmwSupervisor(
        settings, driver=LmwSubprocessDriver(log_dir=str(settings.logs_dir))
    )
    yield fake
    client.app.state.supervisor = before


def _post(client, token: str) -> httpx.Response:
    # No engine is reached for a loading model; the only HTTP is lmw's (the fake).
    path, body = CHAT
    return client.post(path, headers={"Authorization": f"Bearer {token}"}, json=body("big", False))


def test_eta_from_lmw(served, client, lmw):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    lmw.progress["m1"] = {"model_id": "m1", "usual_total_s": 300.0, "elapsed_s": 170.0}
    r = _post(client, t)
    assert r.status_code == 503
    assert "'big' is loading; ready in about 2 min." in r.json()["error"]["message"]
    assert _lmw(r)["eta_s"] == 130
    assert _lmw(r)["retry_after_s"] == 130
    assert r.headers["retry-after"] == "130"
    assert lmw.paths("GET").count("load-progress/m1") == 1


def test_eta_under_a_minute_from_lmw(served, client, lmw):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    lmw.progress["m1"] = {"model_id": "m1", "usual_total_s": 60.0, "elapsed_s": 40.0}
    r = _post(client, t)
    assert "'big' is loading; ready in under a minute." in r.json()["error"]["message"]


@pytest.mark.parametrize(
    "snap",
    [
        None,
        {"model_id": "m1", "usual_total_s": None, "elapsed_s": 40.0},
        {"model_id": "m1", "usual_total_s": 60.0, "elapsed_s": 500.0},
    ],
    ids=["no-load", "no-history", "past-usual"],
)
def test_no_eta_from_lmw(served, client, lmw, snap):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    if snap is not None:
        lmw.progress["m1"] = snap
    r = _post(client, t)
    assert r.status_code == 503
    msg = r.json()["error"]["message"]
    assert "'big' is loading." in msg
    assert "ready in" not in msg
    assert "eta_s" not in _lmw(r)


@pytest.mark.parametrize(
    "answer",
    [httpx.ConnectError("refused"), httpx.Response(500, json={"detail": "boom"})],
    ids=["refused", "500"],
)
def test_no_eta_when_lmw_cannot_answer(served, client, lmw, answer):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    lmw.progress["m1"] = {"model_id": "m1", "usual_total_s": 300.0, "elapsed_s": 170.0}
    lmw.progress_answer = answer
    r = _post(client, t)
    assert r.status_code == 503
    assert "'big' is loading." in r.json()["error"]["message"]
    assert "eta_s" not in _lmw(r)
