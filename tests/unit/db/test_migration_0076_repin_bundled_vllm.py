"""Migration 0076: models pinned to the removed bundled vLLM build move to its replacement."""

import shutil
import sqlite3

from app.db import migrations
from app.db.database import open_db
from app.db.migrations import apply_migrations

_OLD = "0.34.0rc1.dev1202-pr69165"
_NEW = "0.34.1rc1.dev248-g8c102bebd"


def _insert_model(c: sqlite3.Connection, model_id: str, pin: str | None) -> None:
    cols = {r[1]: r for r in c.execute("PRAGMA table_info(models)")}
    row: dict[str, object] = {}
    for name, (_, _, typ, notnull, default, pk) in cols.items():
        if notnull and default is None and not pk:
            row[name] = 0 if typ.upper() in ("INTEGER", "REAL") else f"{name}-{model_id}"
    row["id"] = model_id
    row["engine_vllm_version"] = pin
    c.execute(
        f"INSERT INTO models({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
        list(row.values()),
    )


async def test_rows_on_the_removed_build_move_to_its_replacement(
    tmp_data_dir, tmp_path, monkeypatch
):
    old_dir = tmp_path / "sql-0075"
    old_dir.mkdir()
    for p in migrations.SQL_DIR.glob("*.sql"):
        if p.name < "0076":
            shutil.copy(p, old_dir / p.name)
    real_dir = migrations.SQL_DIR
    path = tmp_data_dir / "vllm-warden.db"

    monkeypatch.setattr(migrations, "SQL_DIR", old_dir)
    async with open_db(path) as db:
        await apply_migrations(db)
    with sqlite3.connect(path) as c:
        _insert_model(c, "old", _OLD)
        _insert_model(c, "other", "qwen4")
        _insert_model(c, "none", None)

    monkeypatch.setattr(migrations, "SQL_DIR", real_dir)
    async with open_db(path) as db:
        await apply_migrations(db)

    with sqlite3.connect(path) as c:
        got = dict(c.execute("SELECT id, engine_vllm_version FROM models"))
    assert got == {"old": _NEW, "other": "qwen4", "none": None}
