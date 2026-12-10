"""Route tests for the load-progress API (Task 6).

The snapshots come from lmw (``GET /internal/v1/load-progress[/<id>]``, the
stand-in in tests/unit/runtime/fake_lmw.py); what the route adds on top is in
tests/unit/models/test_load_progress_lmw.py, and the snapshot itself is pinned
by ``lmw/tests/load_progress_golden.rs::snapshot_golden_cases``. Here: auth is
required, 404 when no load is active, and ``GET /api/models/load-progress`` is
NOT shadowed by the ``/{model_id}`` route (the registration-order hazard).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.system import lmw_internal
from tests.conftest import jwt_login, seed_admin_user
from tests.unit.models.test_load_progress_lmw import _raw
from tests.unit.runtime.fake_lmw import FakeLmw

SECRET = "ab" * 32


@pytest.fixture(autouse=True)
def _no_real_gpu_probe_in_lifespan(monkeypatch):
    # The lifespan's stats sampler would spawn real nvidia-smi / ioreg
    # probes; cancelled mid-spawn at shutdown, their subprocess transports
    # outlive the TestClient loop and print "Event loop is closed" at GC.
    monkeypatch.setattr("app.runtime.stats_sampler.query_gpus", AsyncMock(return_value=[]))


@pytest.fixture
def lmw(monkeypatch) -> Any:
    """lmw's internal API, answered by the fake (no load in flight)."""
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    return fake


def _jwt_login(client):
    return jwt_login(client)


def test_requires_auth(tmp_data_dir, client, lmw):
    """Both endpoints 401 without a JWT."""
    client.get("/healthz")
    assert client.get("/api/models/load-progress").status_code == 401
    assert client.get("/api/models/some-id/load-progress").status_code == 401


def test_404_when_not_loading(tmp_data_dir, client, lmw):
    """GET /api/models/{id}/load-progress 404s when no active load exists."""
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db")
    auth = _jwt_login(client)
    r = client.get("/api/models/no-such-model/load-progress", headers=auth)
    assert r.status_code == 404
    assert r.json() == {"detail": "no active load"}


def test_load_progress_list_route_not_shadowed_by_model_id(tmp_data_dir, client, lmw):
    """GET /api/models/load-progress must NOT be captured by the /{model_id}
    route.  FastAPI matches in registration order; the list route is registered
    before /{model_id}, so 'load-progress' is not treated as a model id."""
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db")
    auth = _jwt_login(client)
    # No active loads: the list route returns [] (200), not a 404 from get_model.
    r = client.get("/api/models/load-progress", headers=auth)
    assert r.status_code == 200, r.text
    assert r.json() == []

    # With an active load named "load-progress" (adversarial): the list route
    # still wins and returns it, rather than the per-model route 404ing.
    lmw.progress["load-progress"] = _raw("load-progress", 1, dp_size=1)
    r = client.get("/api/models/load-progress", headers=auth)
    assert r.status_code == 200, r.text
    body = r.json()
    # The list route returns a list containing the "load-progress" model.
    assert isinstance(body, list)
    assert len(body) == 1
    assert body[0]["model_id"] == "load-progress"
