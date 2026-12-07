"""verify_migrations: under lmw (VW_MIGRATIONS_BY_LMW=1) Python checks the migrations, it does not run them."""

import shutil

import pytest
from fastapi.testclient import TestClient

from app.db.database import open_db
from app.db.migrations import apply_migrations, verify_migrations


async def test_fully_migrated_database_passes(tmp_data_dir):
    async with open_db(tmp_data_dir / "vllm-warden.db") as db:
        await apply_migrations(db)
        await verify_migrations(db)


async def test_missing_migration_is_named(tmp_data_dir):
    async with open_db(tmp_data_dir / "vllm-warden.db") as db:
        await apply_migrations(db)
        await db.execute("DELETE FROM schema_migrations WHERE filename = '0072_kvsig_names.sql'")
        await db.commit()
        with pytest.raises(RuntimeError, match="0072_kvsig_names.sql"):
            await verify_migrations(db)


async def test_every_missing_migration_is_named_and_none_is_applied(tmp_data_dir):
    async with open_db(tmp_data_dir / "vllm-warden.db") as db:
        await apply_migrations(db)
        await db.execute(
            "DELETE FROM schema_migrations"
            " WHERE filename IN ('0071_prompt_shaping.sql', '0072_kvsig_names.sql')"
        )
        await db.commit()
        with pytest.raises(RuntimeError) as err:
            await verify_migrations(db)
        assert "0071_prompt_shaping.sql" in str(err.value)
        assert "0072_kvsig_names.sql" in str(err.value)
        cur = await db.execute("SELECT count(*) FROM schema_migrations")
        assert (await cur.fetchone())[0] == len(list(_sql_names())) - 2


async def test_empty_database_fails_without_creating_anything(tmp_data_dir):
    async with open_db(tmp_data_dir / "vllm-warden.db") as db:
        with pytest.raises(RuntimeError, match="0001_users.sql"):
            await verify_migrations(db)
        cur = await db.execute("SELECT count(*) FROM sqlite_master")
        assert (await cur.fetchone())[0] == 0


def test_lifespan_under_lmw_verifies_instead_of_migrating(
    tmp_data_dir, migrated_db_template, monkeypatch
):
    from app.main import build_app

    monkeypatch.setenv("VW_MIGRATIONS_BY_LMW", "1")
    # Unmigrated: the app refuses to start rather than migrating behind lmw's back.
    with pytest.raises(RuntimeError, match="0001_users.sql"):
        with TestClient(build_app()):
            pass
    # Migrated (as lmw leaves it): the app starts.
    shutil.copyfile(migrated_db_template, tmp_data_dir / "vllm-warden.db")
    with TestClient(build_app()) as c:
        assert c.get("/healthz").status_code == 200


def _sql_names():
    from app.db.migrations import SQL_DIR

    return (p.name for p in SQL_DIR.glob("*.sql"))
