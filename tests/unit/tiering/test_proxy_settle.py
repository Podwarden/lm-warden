"""The proxy settles the cache plan exactly once on every exit path, and short requests skip the tier."""

from __future__ import annotations

import time

from tests.unit.proxy.test_messages import _ready
from tests.unit.tiering.test_proxy_forward import LONG, SHORT, _go, _sent, _tier_on


def _tier_state(client):
    ad = client.app.state.cache_manager.adapters["llamacpp"]
    return ad._states["qwen"]


def test_registry_failure_still_settles_the_plan(tmp_data_dir, client, monkeypatch):
    """A failing live-row registration leaves no live row: the plan must still be settled."""
    from app.proxy.request_registry import RequestRegistry

    async def boom(self, req):
        raise RuntimeError("registry down")

    monkeypatch.setattr(RequestRegistry, "register", boom)
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, send, _ = _go(client, LONG)
    assert r.status_code == 200, r.text
    assert isinstance(_sent(send).get("id_slot"), int)
    st = _tier_state(client)
    assert st.reserved == set()
    # the gate may be held for a moment by the save that follows a finished request
    deadline = time.monotonic() + 5
    while st.gate.locked() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not st.gate.locked()


def test_settle_runs_once_per_request(tmp_data_dir, client, monkeypatch):
    from app.tiering.manager import CacheManager

    n = {"settle": 0}
    orig = CacheManager.settle

    def counting(self, *a, **kw):
        n["settle"] += 1
        return orig(self, *a, **kw)

    monkeypatch.setattr(CacheManager, "settle", counting)
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, _, _ = _go(client, LONG)
    assert r.status_code == 200
    assert n["settle"] == 1


def test_short_request_makes_no_slots_call_and_leaves_the_gate_alone(
    tmp_data_dir, client, monkeypatch
):
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, send, calls = _go(client, SHORT)
    assert r.status_code == 200
    assert "id_slot" not in _sent(send)
    assert not any(u.endswith("/slots") for _, u in calls)
    assert not _tier_state(client).gate.locked()  # a short request never takes the gate
