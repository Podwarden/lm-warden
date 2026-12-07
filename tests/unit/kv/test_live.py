"""``GET /api/kv/live``: what the KV Cache Store page draws (admin only).

Shape, cursor paging, the store off, no model loaded, tiers not recorded, admin only, and
that no prompt text or raw session key reaches the answer.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.kv import live as live_mod
from app.kv.live import MAX_EVENTS, parse_cursor, served_of
from app.proxy.request_registry import LiveRequest
from tests.unit.kv.test_usage import MODEL, NK, _Client, _history, _stats, _Sup, _tiers
from tests.unit.stats.test_forest_routes import _forest_login, _ready_key

REF = "7dc3a44e" * 4


def _model(db_path: Path, **cols: Any) -> None:
    """The seeded model, loaded (a runtime row) with the given columns."""
    with sqlite3.connect(db_path) as db:
        db.execute("INSERT OR REPLACE INTO model_runtime(model_id, port) VALUES ('qwen', 8001)")
        for k, v in cols.items():
            db.execute(f"UPDATE models SET {k} = ? WHERE id = 'qwen'", (v,))
        db.commit()


def _engine(monkeypatch, tokens=315_645, perc=0.5, size=26_944_000_000, seqs=8):
    async def fake(state: Any, model: Any, out: live_mod.Engine) -> None:
        out.kv_tokens, out.kv_used_perc, out.kv_bytes = tokens, perc, size

    monkeypatch.setattr(live_mod, "_read_engine", fake)
    monkeypatch.setattr(live_mod, "_max_running", lambda state, model: seqs)


def _ready(client, tmp_data_dir, reply: Any = "stats", **model_cols: Any):
    db_path, plaintext, admin = _ready_key(client, tmp_data_dir)
    stats = _stats(client.app.state.kvsig_key.secret) if reply == "stats" else reply
    client.app.state.kv_store = _Sup(_Client(stats) if stats is not None else None)
    _model(db_path, **model_cols)
    return db_path, plaintext, admin


def _rows(db_path: Path, n: int, now: float, *, first: int = 0, **extra: Any) -> None:
    _history(
        db_path,
        [
            {
                "id": f"{i:04d}" + "f" * 28,
                "finished_at": now - 60 + i * 0.01,
                "prompt_tokens": 1000,
                "ttft_s": 0.5,
                "duration_s": 2.0,
                "kvsig_sess_ref": REF,
                **_tiers(100, 200, 300),
                **extra,
            }
            for i in range(first, first + n)
        ],
    )


def test_shape_with_the_store_on(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram+nvme", tensor_parallel_size=4)
    _engine(monkeypatch)
    _rows(db_path, 1, time.time())
    r = client.get("/api/kv/live", headers=admin)
    assert r.status_code == 200, r.text
    b = r.json()
    assert list(b) == [
        "now", "cursor", "capacity", "tiers", "counters", "running", "events", "recent", "engine_started",
        "calibration", "daemon", "shadow", "backfill",
    ]  # fmt: skip
    assert b["capacity"] == {
        "gpu_kv_tokens": 315_645,
        "gpu_kv_bytes": 26_944_000_000,
        "gpus": 4,
        "max_running": 8,
        "ram_bytes": 1000,
        "disk_bytes": 9000,
        "bytes_per_token": 85_362,
        "store_bytes_per_token": None,
        "model": "qwen",
        "store": "ram+nvme",
    }
    t = b["tiers"]
    assert t["gpu_used_tokens"] == round(0.5 * 315_645)
    assert t["ram"] == {"used": 600, "dead": 10} and t["disk"] == {"used": 5000, "dead": 20}
    # per key, summed over models, the deleted family and the internal tenant by name
    assert {(k["token_id"], k["name"]): (k["ram"], k["disk"]) for k in t["by_key"]} == {
        ("tok1", "test"): (300, 2000),
        ("unknown", "unknown"): (200, 1000),
        ("internal", "internal"): (100, 0),
    }
    c = b["counters"]
    assert c["ram_evictions"] == 4
    assert set(c) == {
        "saved_positions", "ram_evictions", "disk_bytes_written", "disk_bytes_read",
        "reloads", "ram_reloads", "disk_reloads",
    }  # fmt: skip
    assert b["running"] == []
    (ev,) = b["events"]
    assert set(ev) == {
        "request_id", "session", "key", "token_id", "model", "started", "first_token", "ended",
        "prompt_tokens", "served", "served_known", "completion_tokens",
    }  # fmt: skip
    assert ev["session"] == REF and ev["key"] == "test" and ev["token_id"] == "tok1"
    assert ev["served"] == {"gpu": 100, "ram": 200, "disk": 300, "computed": 400}
    assert ev["served_known"] is True
    assert ev["first_token"] == pytest.approx(ev["started"] + 0.5)
    assert ev["ended"] == pytest.approx(ev["started"] + 2.0)
    assert b["cursor"].split(":")[1].isdigit()


def test_disk_counters_from_the_reuse_block(tmp_data_dir, client, monkeypatch):
    stats = _stats(NK)
    stats["reuse"] = {"half_life_s": 21600, "nvme_bytes_written": 777, "nvme_bytes_read": 55}
    _db, _p, admin = _ready(client, tmp_data_dir, stats, kv_store="nvme")
    _engine(monkeypatch)
    c = client.get("/api/kv/live", headers=admin).json()["counters"]
    assert c["disk_bytes_written"] == 777 and c["disk_bytes_read"] == 55
    # the daemon counts reloads and saved positions of what is stored now: not monotonic
    assert c["reloads"] is None and c["saved_positions"] is None


CALIB = {
    "minor": 6,
    "tiers": {
        "ram": {"a": 0.05, "b": 5e-5, "samples": 0, "samples_total": 0, "fitted": False,
                "break_even_tokens": 213},
        "nvme": {"a": 0.9, "b": 0.00037, "samples": 12, "samples_total": 40, "fitted": True,
                 "break_even_tokens": None},
        "compute": {"a": 0.05, "b": 0.00029, "samples": 30, "samples_total": 90, "fitted": True},
    },
    "skipped": {"ram": {"decisions": 0, "tokens": 0}, "nvme": {"decisions": 3, "tokens": 90_000}},
    "loaded": {"decisions": 9, "ram_tokens": 5000, "nvme_tokens": 0},
    "recent": [{"loaded_ram": 12000, "loaded_nvme": 0, "skipped_ram": 0, "skipped_nvme": 30000,
                "why": "loaded RAM 12000, skipped NVMe 30000: recompute cheaper"}],
    "persisted": True,
}  # fmt: skip


def test_the_calibration_block_shows_the_fits_break_evens_and_skips(
    tmp_data_dir, client, monkeypatch
):
    stats = _stats(NK)
    stats["calibration"] = CALIB
    _db, _p, admin = _ready(client, tmp_data_dir, stats, kv_store="ram+nvme")
    _engine(monkeypatch)
    cal = client.get("/api/kv/live", headers=admin).json()["calibration"]
    assert cal["tiers"]["nvme"]["a_s"] == 0.9 and cal["tiers"]["nvme"]["fitted"] is True
    assert (
        cal["tiers"]["nvme"]["tokens_per_s"] == 2703
        and cal["tiers"]["nvme"]["break_even_tokens"] is None
    )
    assert (
        cal["tiers"]["ram"]["break_even_tokens"] == 213 and cal["tiers"]["ram"]["fitted"] is False
    )
    assert cal["tiers"]["compute"]["samples"] == 30
    assert cal["skipped"]["nvme"] == {"decisions": 3, "tokens": 90_000}
    assert cal["recent"][0]["why"].startswith("loaded RAM 12000")


def test_no_calibration_from_an_older_daemon(tmp_data_dir, client, monkeypatch):
    _db, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)
    assert client.get("/api/kv/live", headers=admin).json()["calibration"] is None


def test_cursor_pages_in_steps_and_loses_nothing(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)
    now = time.time()
    _rows(db_path, MAX_EVENTS + 50, now)
    first = client.get("/api/kv/live", headers=admin).json()
    # no cursor: the newest page, oldest first
    assert len(first["events"]) == MAX_EVENTS
    assert first["events"][0]["request_id"].startswith("0050")
    assert first["events"][-1]["request_id"].startswith(f"{MAX_EVENTS + 49:04d}")
    again = client.get("/api/kv/live", params={"after": first["cursor"]}, headers=admin).json()
    assert again["events"] == []
    # new rows arrive: the next call has only those, then nothing
    _rows(db_path, 3, now, first=MAX_EVENTS + 50)
    nxt = client.get("/api/kv/live", params={"after": first["cursor"]}, headers=admin).json()
    assert [e["request_id"][:4] for e in nxt["events"]] == ["0250", "0251", "0252"]
    done = client.get("/api/kv/live", params={"after": nxt["cursor"]}, headers=admin).json()
    assert done["events"] == [] and done["cursor"].split(":")[1] == nxt["cursor"].split(":")[1]
    # a burst bigger than a page is read in steps from the cursor
    _rows(db_path, MAX_EVENTS + 5, now, first=1000)
    p1 = client.get("/api/kv/live", params={"after": done["cursor"]}, headers=admin).json()
    p2 = client.get("/api/kv/live", params={"after": p1["cursor"]}, headers=admin).json()
    assert len(p1["events"]) == MAX_EVENTS and len(p2["events"]) == 5
    assert p2["events"][0]["request_id"].startswith(f"{1000 + MAX_EVENTS:04d}")


def test_first_call_is_the_recent_window_and_a_bad_cursor_is_a_first_call(
    tmp_data_dir, client, monkeypatch
):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)
    now = time.time()
    _history(
        db_path,
        [
            {"id": "old" + "0" * 29, "finished_at": now - 3600, "prompt_tokens": 5},
            {"id": "new" + "0" * 29, "finished_at": now - 5, "prompt_tokens": 5},
        ],
    )
    for after in (None, "garbage", "1:99999999", ":", "1:-4"):
        params = {} if after is None else {"after": after}
        ev = client.get("/api/kv/live", params=params, headers=admin).json()["events"]
        assert [e["request_id"][:3] for e in ev] == ["new"], after
    assert parse_cursor("1795930000.123:48211") == 48211
    assert parse_cursor("x") is None and parse_cursor(None) is None


def test_session_without_a_ref_is_the_request_prefix_and_no_prompt_text(
    tmp_data_dir, client, monkeypatch
):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)
    _history(
        db_path,
        [
            {
                "id": "abcdef0123456789" * 2,
                "finished_at": time.time() - 2,
                "prompt_tokens": 10,
                "session_key": "RAW-HARNESS-SESSION",
                "kvsig_session": "RAW-KVSIG",
                **_tiers(1, 1, 1),
            }
        ],
    )
    r = client.get("/api/kv/live", headers=admin)
    (ev,) = r.json()["events"]
    assert ev["session"] == "req:abcdef01"
    assert "RAW-" not in r.text


def test_tiers_not_recorded_are_computed_and_flagged(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)
    now = time.time()
    _history(
        db_path,
        [
            {
                "id": "u" * 32,
                "finished_at": now - 3,
                "prompt_tokens": 700,
                **_tiers(None, None, None),
            },
            {"id": "p" * 32, "finished_at": now - 2, "prompt_tokens": 700, **_tiers(10, None, 5)},
            {"id": "k" * 32, "finished_at": now - 1, "prompt_tokens": 700, **_tiers(0, 0, 0)},
        ],
    )
    ev = {e["request_id"][0]: e for e in client.get("/api/kv/live", headers=admin).json()["events"]}
    zero = {"gpu": 0, "ram": 0, "disk": 0, "computed": 700}
    assert ev["u"]["served"] == zero and ev["u"]["served_known"] is False
    # a partly recorded row is known: the missing part counts as 0
    assert (
        ev["p"]["served"] == {"gpu": 10, "ram": 0, "disk": 5, "computed": 685}
        and ev["p"]["served_known"] is True
    )
    assert ev["k"]["served"] == zero and ev["k"]["served_known"] is True


def test_served_never_passes_the_prompt():
    s, known = served_of(100, 80, 50, 40)
    assert known and s.gpu + s.ram + s.disk + s.computed == 100 and s.computed == 0
    assert (s.gpu, s.ram, s.disk) == (80, 20, 0)
    assert served_of(0, 5, 5, 5)[0].model_dump() == {"gpu": 0, "ram": 0, "disk": 0, "computed": 0}


def test_a_request_without_a_first_token_has_null_first_token(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)
    _history(db_path, [{"id": "n" * 32, "finished_at": time.time() - 1, "ttft_s": None}])
    (ev,) = client.get("/api/kv/live", headers=admin).json()["events"]
    assert ev["first_token"] is None


def test_store_off_has_zero_tiers_and_no_keys(tmp_data_dir, client, monkeypatch):
    _db, _p, admin = _ready(client, tmp_data_dir)  # the model's kv_store is "off"
    _engine(monkeypatch)
    b = client.get("/api/kv/live", headers=admin).json()
    assert b["capacity"]["store"] == "off"
    assert b["capacity"]["ram_bytes"] == 0 and b["capacity"]["disk_bytes"] == 0
    assert b["capacity"]["gpu_kv_tokens"] == 315_645  # the GPU tier is still drawn
    assert b["tiers"]["ram"] == {"used": 0, "dead": 0}
    assert b["tiers"]["disk"] == {"used": 0, "dead": 0} and b["tiers"]["by_key"] == []
    assert all(v is None for v in b["counters"].values())


def test_store_on_but_the_daemon_silent_is_null_not_zero(tmp_data_dir, client, monkeypatch):
    _db, _p, admin = _ready(client, tmp_data_dir, None, kv_store="ram+nvme")
    _engine(monkeypatch)
    b = client.get("/api/kv/live", headers=admin).json()
    assert b["capacity"]["store"] == "ram+nvme"
    assert b["capacity"]["ram_bytes"] == 0 and b["capacity"]["disk_bytes"] == 0
    assert b["tiers"]["ram"] == {"used": None, "dead": None}
    assert b["tiers"]["disk"] == {"used": None, "dead": None} and b["tiers"]["by_key"] == []


def test_no_model_loaded_never_fails(tmp_data_dir, client):
    db_path, _p, admin = _ready_key(client, tmp_data_dir)  # a model row, but no runtime row
    client.app.state.kv_store = _Sup(_Client(_stats(NK)))
    b = client.get("/api/kv/live", headers=admin).json()
    assert b["capacity"] == {
        "gpu_kv_tokens": None, "gpu_kv_bytes": None, "gpus": 0, "max_running": None,
        "ram_bytes": 0, "disk_bytes": 0, "bytes_per_token": None, "store_bytes_per_token": None, "model": None, "store": "off",
    }  # fmt: skip
    assert b["tiers"]["gpu_used_tokens"] is None
    assert b["running"] == [] and b["events"] == []


def test_loaded_but_the_engine_does_not_answer_has_null_gpu_figures(tmp_data_dir, client):
    _db, _p, admin = _ready(client, tmp_data_dir, kv_store="ram", tensor_parallel_size=2)
    b = client.get("/api/kv/live", headers=admin).json()  # no engine behind port 8001
    cap = b["capacity"]
    assert cap["gpus"] == 2 and cap["model"] == "qwen"
    assert cap["gpu_kv_tokens"] is None and cap["gpu_kv_bytes"] is None
    assert cap["bytes_per_token"] is None and b["tiers"]["gpu_used_tokens"] is None


def test_running_requests_are_the_ones_the_engine_holds(tmp_data_dir, client, monkeypatch):
    _db, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    _engine(monkeypatch)

    def req(rid: str, phase: str, age: float, ref: str | None, **kw: Any) -> LiveRequest:
        return LiveRequest(
            id=rid, token_id="tok1", token_name="test", client_ip=None, model="qwen",
            model_row_id="qwen", path="/v1/chat/completions", prompt_tokens=44_628,
            max_model_len=4096, started_monotonic=time.monotonic() - age, started_iso="",
            phase=phase, kvsig_sess_ref=ref, **kw,
        )  # fmt: skip

    reqs = [
        req("r-decode", "answering", 9.0, REF, first_token_monotonic=1.0),
        req("r-prefill", "prefill", 3.0, None),
        req("r-queued", "queued", 1.0, None),
        req("r-nostream", "running_no_stream", 5.0, REF),
    ]
    client.app.state.request_registry = SimpleNamespace(snapshot=lambda: reqs)
    now = time.time()
    run = client.get("/api/kv/live", headers=admin).json()["running"]
    assert [(r["request_id"], r["phase"]) for r in run] == [
        ("r-decode", "decode"), ("r-nostream", "prefill"), ("r-prefill", "prefill"),
    ]  # fmt: skip
    assert run[0]["session"] == REF and run[2]["session"] == "req:r-prefil"
    assert run[0]["key"] == "test" and run[0]["token_id"] == "tok1"
    assert run[0]["prompt_tokens"] == 44_628
    assert run[0]["started"] == pytest.approx(now - 9.0, abs=2.0)


def test_admin_only(tmp_data_dir, client):
    plaintext, _admin = _ready_key(client, tmp_data_dir)[1:]
    holder = _forest_login(client, plaintext)
    assert client.get("/api/kv/live", headers=holder).status_code == 401
    assert (
        client.get("/api/kv/live", headers={"Authorization": f"Bearer {plaintext}"}).status_code
        == 401
    )
    assert client.get("/api/kv/live").status_code == 401


def test_the_route_has_a_typed_response(client):
    body = client.app.openapi()["paths"]["/api/kv/live"]["get"]["responses"]["200"]
    assert body["content"]["application/json"]["schema"] == {"$ref": "#/components/schemas/KvLive"}


def test_pool_bytes_come_from_the_engine_log_once_per_run(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "m1.log").write_text(
        "INFO x\nINFO worker.py Available KV cache memory: 12.5 GiB\nINFO GPU KV cache size: 1 tokens\n"
    )
    state = SimpleNamespace(settings=SimpleNamespace(data_dir=str(tmp_path)))
    model = SimpleNamespace(id="m1", tensor_parallel_size=4, data_parallel_size=1)

    import asyncio

    got = asyncio.run(live_mod._pool_bytes(state, model, "e1"))
    assert got == int(12.5 * 2**30 * 4)
    (logs / "m1.log").write_text("rotated, no line")
    assert asyncio.run(live_mod._pool_bytes(state, model, "e1")) == got  # cached for the run
    assert asyncio.run(live_mod._pool_bytes(state, model, "e2")) is None  # another run, no line
    gone = SimpleNamespace(id="nolog", tensor_parallel_size=1, data_parallel_size=1)
    assert asyncio.run(live_mod._pool_bytes(state, gone, "e1")) is None


def test_max_running_reads_the_launched_flag(monkeypatch):
    from app.runtime import variants

    def variant(args: list[str], seqs: int | None = None):
        return SimpleNamespace(descriptor={"extra_args": args, "max_num_seqs": seqs})

    model = SimpleNamespace(id="m", extra_args=[], data_parallel_size=2)
    monkeypatch.setattr(variants, "running_variant", lambda s, m: variant(["--max-num-seqs", "8"]))
    assert live_mod._max_running(None, model) == 16  # 8 per rank, two ranks
    monkeypatch.setattr(variants, "running_variant", lambda s, m: variant([], 4))
    assert live_mod._max_running(None, model) == 8
    monkeypatch.setattr(variants, "running_variant", lambda s, m: variant([]))
    assert live_mod._max_running(None, model) is None  # the engine's default is not assumed


def test_unused_names_keep_importing():
    assert MODEL and json


def test_store_off_rows_use_the_engines_cached_tokens(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir)
    _engine(monkeypatch)
    now = time.time()
    _history(
        db_path,
        [
            {
                "id": "c" * 32,
                "finished_at": now - 3,
                "prompt_tokens": 700,
                "cached_tokens": 600,
                **_tiers(None, None, None),
            },
            {
                "id": "d" * 32,
                "finished_at": now - 2,
                "prompt_tokens": 700,
                "cached_tokens": 900,
                **_tiers(None, None, None),
            },
            {
                "id": "e" * 32,
                "finished_at": now - 1,
                "prompt_tokens": 700,
                **_tiers(None, None, None),
            },
        ],
    )
    ev = {e["request_id"][0]: e for e in client.get("/api/kv/live", headers=admin).json()["events"]}
    assert ev["c"]["served"] == {"gpu": 600, "ram": 0, "disk": 0, "computed": 100}
    assert ev["c"]["served_known"] is True
    assert ev["d"]["served"] == {"gpu": 700, "ram": 0, "disk": 0, "computed": 0}
    assert ev["e"]["served_known"] is False and ev["e"]["served"]["computed"] == 700


def test_pool_tokens_come_from_the_engine_log_and_handle_thousands_separators(tmp_path):
    import asyncio

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "m1.log").write_text(
        "INFO [kv_cache_utils.py] GPU KV cache size: 315,645 tokens\n"
        "INFO Available KV cache memory: 9.76 GiB\n"
    )
    assert live_mod._kv_tokens_from_log(logs / "m1.log") == 315645
    assert live_mod._kv_tokens_from_log(logs / "missing.log") is None
    state = SimpleNamespace(settings=SimpleNamespace(data_dir=str(tmp_path)))
    model = SimpleNamespace(id="m1")
    assert asyncio.run(live_mod._pool_tokens(state, model, "e1")) == 315645


def test_store_bytes_per_token_is_measured_from_charged_positions():
    from app.kv.live import _store_bytes_per_token

    stats = _stats(NK)
    assert _store_bytes_per_token(stats) is None  # no positions, no block size: unknown
    ns = {"model": MODEL, "block_size": 64}
    stats["by_namespace"] = {"aa" * 32: ns, "bb" * 32: dict(ns)}
    m = stats["by_model"][MODEL]
    m["ram_bytes"], m["nvme_bytes"] = 640_000, 2_700_000
    pos = lambda r, n: {"charged": {"positions": {"ram": r, "nvme": n}}}  # noqa: E731
    m["reuse"] = {"t1": pos(3, 10), "t2": pos(7, 0)}
    # RAM: 10 positions for 640 kB; disk: 10 positions for 2.7 MB; 64 tokens each
    assert _store_bytes_per_token(stats) == round((640_000 + 2_700_000) / (20 * 64))
    m["reuse"] = {"t1": pos(1, 2)}  # too few positions to trust
    assert _store_bytes_per_token(stats) is None


def test_a_hybrid_models_mixed_block_sizes_cut_the_position_at_the_largest():
    """Inkling: window groups carry 4-token blocks, full attention 64 (packed kinds too): a position is the 64."""
    from app.kv.live import _store_bytes_per_token
    from app.kv.usage import _block_tokens

    stats = _stats(NK)
    stats["by_namespace"] = {
        "01" * 32: {"model": MODEL, "role": "attention", "rank": 0, "block_size": 64},
        "02" * 32: {"model": MODEL, "role": "attention", "rank": 0, "block_size": 4},
        "03" * 32: {"model": MODEL, "role": "attention", "rank": 1, "block_size": 16},
    }
    assert _block_tokens(stats) == {MODEL: 64}
    m = stats["by_model"][MODEL]
    m["ram_bytes"], m["nvme_bytes"] = 0, 2_700_000 * 10
    m["reuse"] = {"t1": {"charged": {"positions": {"ram": 0, "nvme": 10}}}}
    assert _store_bytes_per_token(stats) == round(2_700_000 / 64)  # about 42k bytes per token
    stats["by_namespace"]["04" * 32] = {"model": MODEL, "block_size": 48}  # does not pack into 64
    assert _block_tokens(stats) == {}
    assert _store_bytes_per_token(stats) is None
    assert _store_bytes_per_token(stats, 64) == round(
        2_700_000 / 64
    )  # the launch's --block-size as a fallback


def test_a_daemon_without_block_sizes_falls_back_to_the_launch_flag_or_null():
    from app.kv.live import _store_bytes_per_token

    stats = _stats(NK)  # by_namespace {}: what daemons before the block_size field send
    m = stats["by_model"][MODEL]
    m["ram_bytes"], m["nvme_bytes"] = 0, 640_000
    m["reuse"] = {"t1": {"charged": {"positions": {"ram": 0, "nvme": 10}}}}
    assert _store_bytes_per_token(stats) is None
    assert _store_bytes_per_token(stats, 64) == 1000


def test_a_first_call_lists_the_recent_sessions_and_a_cursor_call_does_not(
    tmp_data_dir, client, monkeypatch
):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram+nvme")
    _engine(monkeypatch)
    now = time.time()
    other = "b" * 32
    _history(
        db_path,
        [
            {"id": "a1" + "0" * 30, "finished_at": now - 600, "prompt_tokens": 30_000, "completion_tokens": 200,
             "ttft_s": 0.5, "duration_s": 2.0, "kvsig_sess_ref": REF, **_tiers(30_000, 0, 0)},
            {"id": "a2" + "0" * 30, "finished_at": now - 300, "prompt_tokens": 32_000, "completion_tokens": 400,
             "ttft_s": 0.5, "duration_s": 2.0, "kvsig_sess_ref": REF, **_tiers(31_000, 500, 0)},
            {"id": "b1" + "0" * 30, "finished_at": now - 120, "prompt_tokens": 5_000, "completion_tokens": 50,
             "ttft_s": 0.5, "duration_s": 1.0, "kvsig_sess_ref": other, **_tiers(0, 0, 0)},
            {"id": "c1" + "0" * 30, "finished_at": now - 100, "prompt_tokens": 900, "completion_tokens": 10,
             "ttft_s": 0.5, "duration_s": 1.0, "kvsig_sess_ref": None, **_tiers(0, 0, 0)},
            {"id": "d1" + "0" * 30, "finished_at": now - 7200, "prompt_tokens": 900, "completion_tokens": 10,
             "ttft_s": 0.5, "duration_s": 1.0, "kvsig_sess_ref": "d" * 32, **_tiers(0, 0, 0)},
        ],
    )  # fmt: skip
    b = client.get("/api/kv/live", headers=admin).json()
    assert [r["session"] for r in b["recent"]] == [
        other,
        REF,
    ]  # newest first; one per session; no ref and too old left out
    mine = b["recent"][1]
    assert (
        mine["context"] == 32_400
        and mine["prompt_tokens"] == 32_000
        and mine["completion_tokens"] == 400
    )
    assert mine["served"]["gpu"] == 31_000 and mine["served_known"] is True
    assert b["engine_started"] is None  # no runtime row in this fixture
    again = client.get("/api/kv/live", params={"after": b["cursor"]}, headers=admin).json()
    assert again["recent"] == [] and again["engine_started"] is None


def test_a_first_call_says_when_the_engine_started(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram+nvme")
    _engine(monkeypatch)
    with sqlite3.connect(db_path) as db:
        db.execute(
            "UPDATE model_runtime SET started_at = '2026-11-29T10:00:00+00:00' WHERE model_id = 'qwen'"
        )
        db.commit()
    b = client.get("/api/kv/live", headers=admin).json()
    assert b["engine_started"] == 1_795_946_400.0


def test_served_of_fills_the_missing_parts_with_zero_and_is_known_when_any_part_is_recorded():
    from app.kv.live import served_of

    # the store loaded 2,240 from SSD, the engine reported no cached figure: a disk load, known
    s, known = served_of(2231, None, 0, 2240)
    assert known is True and (s.gpu, s.ram, s.disk, s.computed) == (
        0,
        0,
        2231,
        0,
    )  # clamped to the prompt
    # nothing but the GPU figure
    s, known = served_of(1000, 600, None, None)
    assert known is True and (s.gpu, s.ram, s.disk, s.computed) == (600, 0, 0, 400)
    # only the RAM figure
    s, known = served_of(1000, None, 300, None)
    assert known is True and (s.gpu, s.ram, s.disk, s.computed) == (0, 300, 0, 700)
    # none recorded: unknown, all computed
    s, known = served_of(1000, None, None, None)
    assert known is False and s.computed == 1000


def test_a_first_call_on_a_quiet_server_backfills_the_last_finished_requests(
    tmp_data_dir, client, monkeypatch
):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram+nvme")
    _engine(monkeypatch)
    now = time.time()
    rows = [
        {"id": f"{i:02d}" + "0" * 30, "finished_at": now - 1100 - i * 60, "prompt_tokens": 1000 + i, "ttft_s": 0.5, "duration_s": 2.0, "kvsig_sess_ref": REF, **_tiers(10, 0, 0)}
        for i in range(25)
    ]  # fmt: skip
    rows.append(
        {
            "id": "old" + "0" * 29,
            "finished_at": now - 3 * 86400,
            "prompt_tokens": 5,
            "ttft_s": 0.5,
            "duration_s": 1.0,
            **_tiers(0, 0, 0),
        }
    )
    _history(db_path, rows)
    b = client.get("/api/kv/live", headers=admin).json()
    assert b["events"] == []  # nothing in the short window: the server is quiet
    assert len(b["backfill"]) == 20  # the newest 20 of the last 24 h, the 3-day-old row left out
    assert all(e["backfill"] is True for e in b["backfill"])
    assert b["backfill"][0]["request_id"].startswith("00")  # newest first
    assert set(b["backfill"][0]) >= {
        "request_id",
        "session",
        "served",
        "served_known",
        "prompt_tokens",
        "ended",
        "backfill",
    }
    again = client.get("/api/kv/live", params={"after": b["cursor"]}, headers=admin).json()
    assert again["backfill"] == []  # a cursor call never backfills


def test_the_backfill_leaves_out_what_events_already_hold(tmp_data_dir, client, monkeypatch):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram+nvme")
    _engine(monkeypatch)
    _rows(db_path, 3, time.time())  # inside the first call's short window: they are `events`
    _history(db_path, [{"id": "z" * 32, "finished_at": time.time() - 3000, "prompt_tokens": 7, "ttft_s": 0.5, "duration_s": 1.0, **_tiers(0, 0, 0)}])  # fmt: skip
    b = client.get("/api/kv/live", headers=admin).json()
    ids = {e["request_id"] for e in b["events"]}
    assert len(ids) == 3 and [e["request_id"] for e in b["backfill"]] == ["z" * 32]


def test_the_daemon_block_carries_the_timings_and_is_null_for_an_older_daemon(
    tmp_data_dir, client, monkeypatch
):
    timings = {"ops": {"begin_load": {"count": 3, "run": {"p50": 0.1}}}, "gauges": {}, "slow": []}
    stats = _stats(NK)
    stats["timings"] = timings
    _db, _p, admin = _ready(client, tmp_data_dir, stats, kv_store="ram")
    _engine(monkeypatch)
    assert client.get("/api/kv/live", headers=admin).json()["daemon"] == {"timings": timings}
    client.app.state.kv_store = _Sup(_Client(_stats(NK)))  # no timings: an older daemon
    assert client.get("/api/kv/live", headers=admin).json()["daemon"] is None


def test_the_shadow_block_carries_the_resumable_token_counters(tmp_data_dir, client, monkeypatch):
    stats = _stats(NK)
    stats["shadow"] = {
        "lookups": 4,
        "lookups_missed": 1,
        "matched_tokens": 100,
        "hypothetical_tokens": 164,
        "resumable_tokens_missed": 64,
        "chunk_tokens": 256,
        "feature_on": False,
        "extra": "dropped",
    }
    _db, _p, admin = _ready(client, tmp_data_dir, stats, kv_store="ram")
    _engine(monkeypatch)
    got = client.get("/api/kv/live", headers=admin).json()["shadow"]
    assert got == {
        "lookups": 4,
        "lookups_missed": 1,
        "matched_tokens": 100,
        "hypothetical_tokens": 164,
        "resumable_tokens_missed": 64,
        "chunk_tokens": 256,
        "feature_on": False,
    }
    client.app.state.kv_store = _Sup(_Client(_stats(NK)))  # an older daemon: no shadow block
    assert client.get("/api/kv/live", headers=admin).json()["shadow"] is None


def test_the_daemon_block_carries_the_losses_and_journal_counters(
    tmp_data_dir, client, monkeypatch
):
    stats = _stats(NK)
    stats["timings"] = {"ops": {}, "gauges": {}, "slow": []}
    stats["losses"] = {"evicted_not_durable": 2, "save_refused_noslot": 1}
    stats["journal"] = {"ops_put": 5, "drain_s_max": 1.5}
    _db, _p, admin = _ready(client, tmp_data_dir, stats, kv_store="ram")
    _engine(monkeypatch)
    daemon = client.get("/api/kv/live", headers=admin).json()["daemon"]
    assert daemon["losses"] == stats["losses"] and daemon["journal"] == stats["journal"]
