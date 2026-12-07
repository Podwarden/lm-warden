"""Migration 0072: the identity layer's columns, index and table take the kvsig name, keeping every value."""

import shutil
import sqlite3

from app.db import migrations
from app.db.database import open_db
from app.db.migrations import apply_migrations

_RENAMED = [
    "head",
    "node",
    "parent_node",
    "edge",
    "reply_msg",
    "compaction_request",
    "divergence_cause",
    "divergence_cause_own",
    "session",
    "conv",
    "shape",
    "parent_req",
    "sess_ref",
    "toolset",
]
_OLD = (
    "co" + "bs2_"
)  # the pre-kvsig prefix, spelled apart so the tree's name check stays meaningful


def _row_values(c: sqlite3.Connection, prefix: str) -> dict[str, object]:
    """A request_history row with every NOT NULL column filled and each renamed column set."""
    cols = {r[1]: r for r in c.execute("PRAGMA table_info(request_history)")}
    row: dict[str, object] = {}
    for name, (_, _, typ, notnull, default, pk) in cols.items():
        if notnull and default is None and not pk:
            row[name] = 0 if typ.upper() in ("INTEGER", "REAL") else "x"
    row["id"] = "r1"
    for i, n in enumerate(_RENAMED):
        row[prefix + n] = i if n == "compaction_request" else f"v-{n}"
    return row


async def test_upgrade_renames_and_keeps_every_value(tmp_data_dir, tmp_path, monkeypatch):
    # An install at 0071: every migration up to it, none after.
    old_dir = tmp_path / "sql-0071"
    old_dir.mkdir()
    for p in migrations.SQL_DIR.glob("*.sql"):
        if p.name < "0072":
            shutil.copy(p, old_dir / p.name)
    real_dir = migrations.SQL_DIR
    path = tmp_data_dir / "vllm-warden.db"

    monkeypatch.setattr(migrations, "SQL_DIR", old_dir)
    async with open_db(path) as db:
        await apply_migrations(db)
    with sqlite3.connect(path) as c:
        row = _row_values(c, _OLD)
        c.execute(
            f"INSERT INTO request_history({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
            list(row.values()),
        )
        c.execute(f"INSERT INTO {_OLD}toolsets(digest, tools, last_seen) VALUES ('d', '[]', 1.5)")

    monkeypatch.setattr(migrations, "SQL_DIR", real_dir)
    async with open_db(path) as db:
        await apply_migrations(db)

    with sqlite3.connect(path) as c:
        got = c.execute(
            f"SELECT {', '.join('kvsig_' + n for n in _RENAMED)} FROM request_history WHERE id='r1'"
        ).fetchone()
        assert list(got) == [row[_OLD + n] for n in _RENAMED]
        assert c.execute("SELECT digest, tools, last_seen FROM kvsig_toolsets").fetchall() == [
            ("d", "[]", 1.5)
        ]
        schema = " ".join(sql or "" for (sql,) in c.execute("SELECT sql FROM sqlite_master"))
        names = [n for (n,) in c.execute("SELECT name FROM sqlite_master")]
        assert _OLD.rstrip("_") not in schema
        assert not any(_OLD.rstrip("_") in n for n in names)
        assert "idx_request_history_kvsig_session" in names
        plan = c.execute(
            "EXPLAIN QUERY PLAN SELECT id FROM request_history WHERE token_id='t' AND kvsig_session='s'"
        ).fetchall()
        assert any("idx_request_history_kvsig_session" in str(p) for p in plan)


async def test_fresh_install_has_only_kvsig_names(tmp_data_dir):
    path = tmp_data_dir / "vllm-warden.db"
    async with open_db(path) as db:
        await apply_migrations(db)
    with sqlite3.connect(path) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(request_history)")]
        assert [f"kvsig_{n}" for n in _RENAMED if f"kvsig_{n}" not in cols] == []
        names = [n for (n,) in c.execute("SELECT name FROM sqlite_master")]
        assert "kvsig_toolsets" in names
        assert not any(_OLD.rstrip("_") in n for n in names + cols)
