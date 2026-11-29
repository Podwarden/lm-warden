"""Cache manager (llama.cpp slot disk tier) through the proxy: ``id_slot`` on the wire, off by default, fail-open."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch

from app.proxy.model_cache import invalidate_all
from tests.unit.proxy.test_messages import AUTH, _json_upstream, _ready

OK = {
    "id": "c1",
    "object": "chat.completion",
    "model": "qwen",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 3000, "completion_tokens": 1, "total_tokens": 3001},
}
LONG = {
    "model": "qwen",
    "messages": [{"role": "user", "content": "word " * 600}],
}
SHORT = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}


def _sql(db_path, sql: str) -> None:
    with sqlite3.connect(db_path) as db:
        db.execute(sql)
        db.commit()


def _tier_on(client, tmp_data_dir, monkeypatch, *, backend="llamacpp", tier="on") -> None:
    monkeypatch.setenv("VW_HF_CACHE_DIR", str(tmp_data_dir / "hf"))
    (tmp_data_dir / "hf" / "lmw-slot-states" / "qwen").mkdir(parents=True, exist_ok=True)
    _sql(
        tmp_data_dir / "vllm-warden.db",
        f"UPDATE models SET backend='{backend}', cache_tier='{tier}', cache_min_tokens=1024",
    )
    invalidate_all()


def _slots_response(n: int = 4) -> MagicMock:
    r = MagicMock()
    r.status_code = 200
    r.json = MagicMock(return_value=[{"id": i, "is_processing": False} for i in range(n)])
    return r


def _ok_json(body: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = 200
    r.json = MagicMock(return_value=body)
    return r


def _go(client, body, *, slots_error: bool = False):
    calls: list[tuple[str, str]] = []

    async def fake_request(self, method, url, **kw):
        calls.append((method, url))
        if slots_error:
            raise OSError("down")
        if url.endswith("/slots"):
            return _slots_response()
        if "action=save" in url:
            return _ok_json({"n_saved": 3000, "n_written": 3_000_000})
        return _ok_json({})

    send = AsyncMock(return_value=_json_upstream(OK))
    with (
        patch("httpx.AsyncClient.send", new=send),
        patch("httpx.AsyncClient.request", new=fake_request),
    ):
        r = client.post("/v1/chat/completions", headers=AUTH, json=body)
    return r, send, calls


def _sent(send) -> dict:
    return json.loads(send.call_args.args[0].content)


def test_vllm_model_is_never_touched_even_with_the_default_on(tmp_data_dir, client):
    _ready(client, tmp_data_dir)
    r, send, calls = _go(client, LONG)
    assert r.status_code == 200
    assert "id_slot" not in _sent(send)
    assert calls == []


def test_on_pins_a_long_request_to_a_slot(tmp_data_dir, client, monkeypatch):
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, send, calls = _go(client, LONG)
    assert r.status_code == 200, r.text
    assert isinstance(_sent(send).get("id_slot"), int)
    assert any(u.endswith("/slots") for _, u in calls)


def test_short_request_is_not_pinned(tmp_data_dir, client, monkeypatch):
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, send, _ = _go(client, SHORT)
    assert r.status_code == 200
    assert "id_slot" not in _sent(send)


def test_clients_own_id_slot_is_removed(tmp_data_dir, client, monkeypatch):
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, send, _ = _go(client, {**SHORT, "id_slot": 3})
    assert r.status_code == 200
    assert "id_slot" not in _sent(send)


def test_engine_slots_failure_never_fails_the_request(tmp_data_dir, client, monkeypatch):
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    r, send, _ = _go(client, LONG, slots_error=True)
    assert r.status_code == 200
    assert "id_slot" not in _sent(send)


def test_opt_out_sends_no_id_slot(tmp_data_dir, client, monkeypatch):
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch, tier="off")
    r, send, calls = _go(client, LONG)
    assert r.status_code == 200
    assert "id_slot" not in _sent(send) and calls == []


def test_missing_directory_means_no_tier(tmp_data_dir, client, monkeypatch):
    """The load could not make the folder, so the engine runs without --slot-save-path."""
    _ready(client, tmp_data_dir)
    _tier_on(client, tmp_data_dir, monkeypatch)
    (tmp_data_dir / "hf" / "lmw-slot-states" / "qwen").rmdir()
    r, send, calls = _go(client, LONG)
    assert r.status_code == 200
    assert "id_slot" not in _sent(send) and calls == []
