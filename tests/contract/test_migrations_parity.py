"""The Rust migration runner leaves a database exactly as app/db/migrations.py does.

lmw runs the migrations against every install's real database, so this compares the two
runners on the same SQL directory: the schema (sqlite_master), the recorded files
(schema_migrations) and every row the migrations seed. Two shapes: a fresh database, and
an upgrade from 0056, which is where `temp.migration_context.fresh` matters (0057 seeds
`home_page_mode` differently for each).

Needs the helper binary: LMW_MIGRATE_BIN=/app/lmw/target/release/lmw-migrate.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from app.db import migrations
from app.db.database import open_db

SQL_DIR = migrations.SQL_DIR
LAST_BEFORE_FRESH_FLAG = "0056_auth_sessions.sql"
# Compile options that change what a migration does (recursive triggers, math functions,
# DELETE/UPDATE ... LIMIT, rowid in views, double-quoted string literals).
_BEHAVIOUR_OPTIONS = {
    "DEFAULT_RECURSIVE_TRIGGERS",
    "ENABLE_MATH_FUNCTIONS",
    "ENABLE_UPDATE_DELETE_LIMIT",
    "ALLOW_ROWID_IN_VIEW",
    "DQS",
}
# datetime('now') defaults: the two runners write these seconds apart.
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


@pytest.fixture(scope="module")
def lmw_migrate() -> str:
    path = os.environ.get("LMW_MIGRATE_BIN")
    if not path:
        pytest.skip("LMW_MIGRATE_BIN is unset")
    return path


def _python_migrate(db_path: Path, sql_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with open_db(db_path) as db:
            await migrations.apply_migrations(db)

    with monkeypatch.context() as m:
        m.setattr(migrations, "SQL_DIR", sql_dir)
        asyncio.run(run())


def _lmw_migrate(binary: str, db_path: Path, sql_dir: Path) -> list[str]:
    proc = subprocess.run(
        [binary, str(db_path), str(sql_dir)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.split()


def _subset_through(last: str, dest: Path) -> Path:
    dest.mkdir()
    for p in sorted(SQL_DIR.glob("*.sql")):
        if p.name <= last:
            shutil.copy2(p, dest / p.name)
    return dest


def _norm(value: object) -> object:
    return "<now>" if isinstance(value, str) and _TIMESTAMP.match(value) else value


def _snapshot(db_path: Path) -> dict[str, object]:
    conn = sqlite3.connect(db_path)
    try:
        schema = conn.execute(
            "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY name"
        ).fetchall()
        files = [
            r[0] for r in conn.execute("SELECT filename FROM schema_migrations ORDER BY filename")
        ]
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name != 'schema_migrations'"
                " ORDER BY name"
            )
        ]
        rows = {}
        for table in tables:
            data = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            if data:
                rows[table] = sorted((tuple(_norm(v) for v in row) for row in data), key=repr)
        return {"schema": schema, "files": files, "rows": rows}
    finally:
        conn.close()


def _setting(db_path: Path, key: str) -> str | None:
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return None if row is None else row[0]
    finally:
        conn.close()


def _behaviour_options(options: list[str]) -> set[str]:
    return {o for o in options if o.split("=", 1)[0] in _BEHAVIOUR_OPTIONS}


def test_same_sqlite_as_python(lmw_migrate: str) -> None:
    proc = subprocess.run(
        [lmw_migrate, "--sqlite-info"], capture_output=True, text=True, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    version, *options = proc.stdout.splitlines()

    conn = sqlite3.connect(":memory:")
    try:
        py_options = [r[0] for r in conn.execute("PRAGMA compile_options")]
    finally:
        conn.close()
    assert version == sqlite3.sqlite_version
    assert _behaviour_options(options) == _behaviour_options(py_options)


def test_fresh_database_matches(
    lmw_migrate: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_a, db_b = tmp_path / "a.db", tmp_path / "b.db"
    _python_migrate(db_a, SQL_DIR, monkeypatch)
    applied = _lmw_migrate(lmw_migrate, db_b, SQL_DIR)

    assert applied == sorted(p.name for p in SQL_DIR.glob("*.sql"))
    a, b = _snapshot(db_a), _snapshot(db_b)
    assert a["files"] == applied
    assert b["schema"] == a["schema"]
    assert b["files"] == a["files"]
    assert b["rows"] == a["rows"]
    assert _setting(db_b, "home_page_mode") == "builtin"


def test_upgrade_from_0056_matches(
    lmw_migrate: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upto = _subset_through(LAST_BEFORE_FRESH_FLAG, tmp_path / "sql_upto_0056")
    db_a, db_c, db_d = tmp_path / "a.db", tmp_path / "c.db", tmp_path / "d.db"
    _python_migrate(db_a, SQL_DIR, monkeypatch)

    _python_migrate(db_c, upto, monkeypatch)
    applied = _lmw_migrate(lmw_migrate, db_c, SQL_DIR)
    _python_migrate(db_d, upto, monkeypatch)
    _python_migrate(db_d, SQL_DIR, monkeypatch)

    assert applied[0] == "0057_home_page_mode.sql"
    assert applied == sorted(
        p.name for p in SQL_DIR.glob("*.sql") if p.name > LAST_BEFORE_FRESH_FLAG
    )
    c, d = _snapshot(db_c), _snapshot(db_d)
    assert c["schema"] == d["schema"]
    assert c["files"] == d["files"]
    assert c["rows"] == d["rows"]
    # 0057 read fresh = 0: an upgraded install keeps its site off; a fresh one gets builtin.
    assert _setting(db_c, "home_page_mode") == "off"
    assert _setting(db_a, "home_page_mode") == "builtin"
    assert c["rows"] != _snapshot(db_a)["rows"]


def test_python_migrated_database_needs_nothing(
    lmw_migrate: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "a.db"
    _python_migrate(db, SQL_DIR, monkeypatch)
    before = _snapshot(db)
    assert _lmw_migrate(lmw_migrate, db, SQL_DIR) == []
    assert _snapshot(db) == before
