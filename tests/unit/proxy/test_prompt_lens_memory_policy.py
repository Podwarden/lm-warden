"""LMW_LENS_POLICY under memory-only: the app writes no request text to disk.

The real app is built from the environment and its lifespan run, as the other Prompt Lens
endpoint tests do, with ``LMW_LENS_POLICY`` set first. Under ``holder-memory:<seconds>`` the
kept-capture writer queues nothing, debug capture has no store, the content log is ignored
with one warning, and the admin cannot turn keep captures or debug capture on (409), though
both can still be turned off. ``stored`` (and unset) keeps today's behaviour.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.db.database import open_db
from app.db.repos.tokens import TokenRepo, hash_token
from app.lens.text_policy import (
    CAPTURE_REFUSED,
    CONTENT_LOG_IGNORED,
    ENV,
    KEEP_REFUSED,
    PARSE_ERROR,
)
from app.proxy import content_log
from app.proxy.capture import CaptureStore
from tests.conftest import seed_admin_user

MEMORY = "holder-memory:900"
TID = "t"
NAME = "memory-key"
PLAIN = "vw_keyMMMMMMMMMMMMMMMMMMMMMMMMMMMMMM"


def _seed_key(db_path: Path) -> None:
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO api_tokens(id, name, prefix, hash, scope) VALUES (?, ?, ?, ?, ?)",
            (TID, NAME, PLAIN[:8], hash_token(PLAIN), "inference"),
        )
        db.commit()


def _row(db_path: Path) -> sqlite3.Row:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT name, keep_captures, capture_until FROM api_tokens WHERE id = ?", (TID,)
        ).fetchone()
    assert row is not None
    return row


def _kept_count(db_path: Path) -> int:
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        return int(db.execute("SELECT COUNT(*) FROM prompt_lens_kept").fetchone()[0])


@asynccontextmanager
async def _app(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    template: Path,
    policy: str,
    **env: str,
) -> AsyncIterator[Any]:
    """The real app over ``data_dir``, its lifespan running, under ``policy``."""
    from app.main import build_app

    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("VW_DATA_DIR", str(data_dir))
    monkeypatch.setenv(ENV, policy)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    shutil.copyfile(template, data_dir / "vllm-warden.db")
    app = build_app()
    async with app.router.lifespan_context(app):
        seed_admin_user(data_dir / "vllm-warden.db")
        _seed_key(data_dir / "vllm-warden.db")
        yield app


@asynccontextmanager
async def _admin(app: Any) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
        r = await http.post("/api/auth/login", json={"username": "admin", "password": "hunter2"})
        assert r.status_code == 200, r.text
        http.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        yield http


async def _patch(http: httpx.AsyncClient, body: dict[str, Any]) -> httpx.Response:
    """PATCH the key as the admin with a fresh CSRF token (a response may set the cookie
    that makes the CSRF check apply), as Env.admin_csrf does."""
    r = await http.get("/api/csrf")
    return await http.patch(
        f"/api/tokens/{TID}", json=body, headers={"X-CSRF-Token": r.json()["csrf"]}
    )


async def test_malformed_policy_stops_start_up(
    monkeypatch: pytest.MonkeyPatch, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    before = asyncio.all_tasks()
    with pytest.raises(ValueError) as exc:
        async with _app(monkeypatch, tmp_data_dir, migrated_db_template, "holder-memory:0"):
            pass
    assert str(exc.value) == PARSE_ERROR.format(raw="holder-memory:0")
    # Refused before anything starts: no background task (the KV store supervisor, the
    # first one the lifespan starts) is left running.
    left = {t.get_name() for t in asyncio.all_tasks() - before if not t.done()}
    assert left == set()


async def test_memory_only_turns_the_writers_off(
    monkeypatch: pytest.MonkeyPatch,
    tmp_data_dir: Path,
    migrated_db_template: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    async with _app(
        monkeypatch,
        tmp_data_dir,
        migrated_db_template,
        MEMORY,
        VW_CONTENT_LOG_ENABLED="1",
        VW_CONTENT_LOG_TOKENS=TID,
    ) as app:
        assert app.state.lens_policy.memory_only is True
        assert app.state.capture_store is None
        assert app.state.prompt_lens_kept.offer({"token_id": TID}) is False
        assert content_log.should_log(app.state.settings, TID) is False
    assert [r.getMessage() for r in caplog.records].count(CONTENT_LOG_IGNORED) == 1


async def test_stored_keeps_the_writers(
    monkeypatch: pytest.MonkeyPatch,
    tmp_data_dir: Path,
    migrated_db_template: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    async with _app(
        monkeypatch,
        tmp_data_dir,
        migrated_db_template,
        "stored",
        VW_CONTENT_LOG_ENABLED="1",
        VW_CONTENT_LOG_TOKENS=TID,
    ) as app:
        assert app.state.lens_policy.memory_only is False
        assert isinstance(app.state.capture_store, CaptureStore)
        assert app.state.prompt_lens_kept.offer({"token_id": TID}) is True
        assert content_log.should_log(app.state.settings, TID) is True
    assert CONTENT_LOG_IGNORED not in [r.getMessage() for r in caplog.records]


async def test_keep_and_capture_are_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    async with _app(monkeypatch, tmp_data_dir, migrated_db_template, MEMORY) as app:
        db = app.state.settings.db_path
        async with _admin(app) as http:
            r = await _patch(http, {"keep_captures": True})
            assert r.status_code == 409, r.text
            assert r.json() == {"detail": KEEP_REFUSED}
            r = await _patch(http, {"capture_hours": 1})
            assert r.status_code == 409, r.text
            assert r.json() == {"detail": CAPTURE_REFUSED}
            r = await _patch(http, {"keep_captures": True, "name": "renamed"})
            assert r.status_code == 409, r.text
            assert r.json() == {"detail": KEEP_REFUSED}
        row = _row(db)
        assert row["name"] == NAME
        assert row["keep_captures"] == 0
        assert row["capture_until"] is None


async def test_switches_can_still_be_turned_off(
    monkeypatch: pytest.MonkeyPatch, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    async with _app(monkeypatch, tmp_data_dir, migrated_db_template, MEMORY) as app:
        db = app.state.settings.db_path
        # Both switches were turned on before the upgrade.
        async with open_db(db) as conn:
            await TokenRepo(conn).update(TID, keep_captures=True, capture_until=time.time() + 3600)
        before = _row(db)
        assert before["keep_captures"] != 0 and before["capture_until"] is not None
        async with _admin(app) as http:
            r = await _patch(http, {"keep_captures": False, "capture_hours": 0})
            assert r.status_code == 200, r.text
        after = _row(db)
        assert after["keep_captures"] == 0
        assert after["capture_until"] is None


def _finish_a_kept_request(app: Any, rid: str, gen: int) -> None:
    """A request of key ``TID``, started while its keep generation was ``gen``, ends."""
    sections = app.state.prompt_lens_sections
    sections.feed(
        {
            "type": "request_start",
            "req_id": rid,
            "ts": time.time(),
            "token_id": TID,
            "request_id": f"req-{rid}",
            "model": "qwen",
            "prompt": "prompt marker-text",
        }
    )
    sections.put_prompt(
        rid,
        TID,
        {"messages": [{"i": 0, "role": "user", "text": "marker-text"}], "total_chars": 11},
        keep=gen,
    )
    sections.feed(
        {"type": "delta", "req_id": rid, "token_id": TID, "channel": "content", "text": "reply"}
    )
    sections.feed(
        {
            "type": "request_end",
            "req_id": rid,
            "token_id": TID,
            "ts": time.time(),
            "finish_reason": "stop",
        }
    )


async def test_existing_keep_generation_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tmp_data_dir: Path, migrated_db_template: Path
) -> None:
    # The control: under ``stored`` the same request of a generation-7 key is kept, so the
    # zero below is the policy's doing, not a broken keep path or a wrong generation.
    for policy, data_dir, rows in (
        ("stored", tmp_path / "stored", 1),
        (MEMORY, tmp_path / "memory", 0),
    ):
        async with _app(monkeypatch, data_dir, migrated_db_template, policy) as app:
            db = app.state.settings.db_path
            with sqlite3.connect(db) as conn:
                conn.execute("UPDATE api_tokens SET keep_captures = 7 WHERE id = ?", (TID,))
                conn.commit()
            _finish_a_kept_request(app, f"gm-{data_dir.name}", 7)
            kept = app.state.prompt_lens_kept
            await kept.flush()
            assert _kept_count(db) == rows, policy


@pytest.mark.parametrize(("policy", "memory_only"), [(MEMORY, True), ("stored", False)])
async def test_token_list_and_detail_report_the_effective_switches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_data_dir: Path,
    migrated_db_template: Path,
    policy: str,
    memory_only: bool,
) -> None:
    async with _app(monkeypatch, tmp_data_dir, migrated_db_template, policy) as app:
        db = app.state.settings.db_path
        until = time.time() + 3600
        # Both switches were turned on before the upgrade.
        async with open_db(db) as conn:
            await TokenRepo(conn).update(TID, keep_captures=True, capture_until=until)
        async with _admin(app) as http:
            r = await http.get("/api/tokens")
            assert r.status_code == 200, r.text
            (listed,) = [t for t in r.json()["items"] if t["id"] == TID]
            r = await http.get(f"/api/tokens/{TID}")
            assert r.status_code == 200, r.text
            detail = r.json()
        for body in (listed, detail):
            if memory_only:
                assert body["keep_captures"] is False
                assert body["capture_until"] is None
            else:
                assert body["keep_captures"] is True
                assert body["capture_until"] == pytest.approx(until)
        # The stored values are untouched: only the report is the effective state.
        row = _row(db)
        assert row["keep_captures"] != 0 and row["capture_until"] == pytest.approx(until)


# ---- Lens capture failures in the server log ----------------------------------


class _RaisingHub:
    def publish(self, event: dict[str, Any], keep: bool = True) -> None:
        int("client text MARKER-4f1")  # ValueError quoting the "request"


@pytest.mark.parametrize("policy", [MEMORY, "stored", None])
def test_lens_capture_failure_logs_no_request_text_under_memory_only(
    monkeypatch, caplog, policy
) -> None:
    """Under memory-only a Lens capture failure logs the exception's type only: its message
    (here quoting client text) would reach the server log on disk. Under stored the warning
    keeps its traceback, as before."""
    from app.proxy import routes

    if policy is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, policy)
    with caplog.at_level(logging.WARNING, logger="vllm_warden.prompt_lens"):
        routes._gm_publish(_RaisingHub(), {"type": "delta"})
    (rec,) = [r for r in caplog.records if r.name == "vllm_warden.prompt_lens"]
    assert rec.funcName == "_gm_publish"
    if policy == MEMORY:
        assert rec.exc_info is None
        assert rec.getMessage() == "prompt_lens publish failed for delta: ValueError"
        assert "MARKER-4f1" not in caplog.text
    else:
        assert rec.exc_info is not None
        assert rec.getMessage() == "prompt_lens publish failed for delta"
        assert "MARKER-4f1" in caplog.text
