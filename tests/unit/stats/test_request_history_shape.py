"""The shaping stage's record lands in request_history.shape (#363, migration 0071)."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import AsyncMock, patch

from app.proxy.request_registry import LiveRequest
from tests.conftest import wait_until
from tests.unit.proxy.test_dp_routing_forward import AUTH, _ready, _resp, _sender

DIET = {"strip_tools": ["ls"], "strip_reasoning": "before_last_user"}
BODY = {
    "model": "qwen",
    "tools": [
        {"type": "function", "function": {"name": "ls", "description": "d", "parameters": {}}},
        {"type": "function", "function": {"name": "cat", "description": "d", "parameters": {}}},
    ],
    "messages": [{"role": "user", "content": "hi"}],
}


def test_live_request_carries_shape_default_none():
    assert "shape" in LiveRequest.__dataclass_fields__
    assert LiveRequest.__dataclass_fields__["shape"].default is None


def _shape(client, tmp_data_dir, diet):
    _ready(client, tmp_data_dir)
    db = tmp_data_dir / "vllm-warden.db"
    if diet:
        with sqlite3.connect(db) as c:
            c.execute("UPDATE api_tokens SET prompt_diet = ?", (json.dumps(DIET),))
            c.commit()
    send, _seen = _sender(_resp())
    with patch("httpx.AsyncClient.send", new=AsyncMock(side_effect=send)):
        r = client.post("/v1/chat/completions", headers=AUTH, json=BODY)
    assert r.status_code == 200, r.text

    def _row():
        with sqlite3.connect(db) as c:
            return c.execute("SELECT shape FROM request_history").fetchall() or None

    return wait_until(_row, what="history row")[0][0]


def test_no_rule_change_writes_null(tmp_data_dir, client):
    assert _shape(client, tmp_data_dir, diet=False) is None


def test_a_diet_writes_the_record(tmp_data_dir, client):
    rec = json.loads(_shape(client, tmp_data_dir, diet=True))
    assert rec["rules"] == ["diet/1"] and rec["cache_rules"] == [] and rec["skipped"] == []
