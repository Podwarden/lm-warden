"""Saved environment settings: container values replace the environment's at api start;
connector values become the engine's defaults at each load."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from pathlib import Path

from app.runtime.backends.vllm.env import build_subprocess_env
from app.settings import env_overrides as eo
from tests.unit.models.test_data_parallel_argv import _row


def _db(tmp_path: Path, rows: dict[str, str]) -> Path:
    p = tmp_path / "vllm-warden.db"
    with sqlite3.connect(p) as c:
        c.execute("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT)")
        c.executemany("INSERT INTO settings VALUES (?, ?)", rows.items())
    return p


def test_saved_container_values_replace_the_environment(tmp_path: Path) -> None:
    db = _db(tmp_path, {"env:VW_REQUEST_MAX_WALL_S": "600", "env:VW_RUNAWAY_MODE": "log"})
    environ = {"VW_REQUEST_MAX_WALL_S": "0"}
    applied = eo.apply_container_overrides(db, environ)
    assert environ == {"VW_REQUEST_MAX_WALL_S": "600", "VW_RUNAWAY_MODE": "log"}
    assert applied == {"VW_REQUEST_MAX_WALL_S": "600", "VW_RUNAWAY_MODE": "log"}
    assert eo.original_value("VW_REQUEST_MAX_WALL_S") == "0"
    assert eo.original_value("VW_RUNAWAY_MODE") is None


def test_a_blank_saved_value_removes_the_variable_so_the_default_applies(tmp_path: Path) -> None:
    db = _db(tmp_path, {"env:VW_PROXY_MAX_INFLIGHT": ""})
    environ = {"VW_PROXY_MAX_INFLIGHT": "8"}
    eo.apply_container_overrides(db, environ)
    assert "VW_PROXY_MAX_INFLIGHT" not in environ


def test_locked_invalid_unknown_and_connector_rows_are_never_applied(tmp_path: Path) -> None:
    db = _db(
        tmp_path,
        {
            "env:VW_COOKIE_SECRET": "x" * 40,  # locked: never from the database
            "env:VW_DATA_DIR": "/elsewhere",
            "env:VW_REQUEST_MAX_WALL_S": "-3",  # invalid
            "env:NOT_A_SETTING": "1",
            "env:LMW_KV_PREFETCH": "0",  # connector: goes to the engine, not the api
            "kv_store_ram_gib": "8",
        },
    )
    environ = {"VW_COOKIE_SECRET": "s" * 40, "VW_DATA_DIR": "/data"}
    assert eo.apply_container_overrides(db, environ) == {}
    assert environ == {"VW_COOKIE_SECRET": "s" * 40, "VW_DATA_DIR": "/data"}


def test_a_missing_or_unreadable_database_changes_nothing(tmp_path: Path) -> None:
    environ = {"VW_RUNAWAY_MODE": "off"}
    assert eo.apply_container_overrides(tmp_path / "absent.db", environ) == {}
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database")
    assert eo.apply_container_overrides(bad, environ) == {}
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()  # no settings table yet (fresh install)
    assert eo.apply_container_overrides(empty, environ) == {}
    assert environ == {"VW_RUNAWAY_MODE": "off"}


def test_connector_defaults_are_the_valid_saved_connector_values(tmp_path: Path) -> None:
    db = _db(
        tmp_path,
        {
            "env:LMW_KV_WINDOW_CHUNK_TOKENS": "256",
            "env:LMW_KV_PREFETCH": "0",
            "env:LMW_KV_LOAD_POLICY": "sometimes",  # invalid: skipped
            "env:LMW_KV_COPY_BATCH": "",  # blank: the connector's own default
            "env:VW_RUNAWAY_MODE": "log",  # container: not for the engine
        },
    )
    assert eo.connector_defaults(db) == {
        "LMW_KV_WINDOW_CHUNK_TOKENS": "256",
        "LMW_KV_PREFETCH": "0",
    }
    assert eo.connector_defaults(tmp_path / "absent.db") == {}


# ---- wiring ---------------------------------------------------------------------------------

TUNING = {"LMW_KV_WINDOW_CHUNK_TOKENS": "256", "LMW_KV_PREFETCH": "0", "VLLM_X": "nope"}


def _env(**over):
    row = replace(_row(data_parallel_size=1, gpu_indices=[0]), **over)
    return build_subprocess_env(
        row,
        hf_token="x",
        hf_cache_dir="/hf",
        kv_key_file="/data/kvsig_network_key",
        kv_tuning_env=TUNING,
    )


def test_the_engine_gets_the_global_connector_settings_with_the_store_on() -> None:
    env = _env(kv_store="ram")
    assert env["LMW_KV_WINDOW_CHUNK_TOKENS"] == "256" and env["LMW_KV_PREFETCH"] == "0"
    assert "VLLM_X" not in env  # only the LMW_KV_* knobs pass


def test_a_models_extra_env_wins_over_the_global_setting() -> None:
    env = _env(kv_store="ram", extra_env={"LMW_KV_WINDOW_CHUNK_TOKENS": "1024"})
    assert env["LMW_KV_WINDOW_CHUNK_TOKENS"] == "1024"
    assert env["LMW_KV_PREFETCH"] == "0"


def test_no_connector_settings_with_the_store_off() -> None:
    env = _env(kv_store="off")
    assert not [k for k in env if k.startswith("LMW_KV_")]


def test_load_settings_reads_saved_container_values(tmp_path, monkeypatch) -> None:
    from app.config import load_settings

    _db(tmp_path, {"env:VW_REQUEST_MAX_WALL_S": "600", "env:VW_COOKIE_SECRET": "y" * 40})
    monkeypatch.setenv("VW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VW_COOKIE_SECRET", "s" * 40)
    monkeypatch.setenv("VW_REQUEST_MAX_WALL_S", "0")
    s = load_settings()
    assert s.request_max_wall_s == 600.0
    assert s.cookie_secret == "s" * 40  # never from the database
