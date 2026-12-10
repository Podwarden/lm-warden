"""A model can pin its engine module version (``engine_module_version``, migration 0075).

The pin must work: a version that is not installed is refused on write and before a load
claims GPUs, never stored and ignored. A prerelease (a nightly) is used only when pinned.
"""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.db.database import open_db
from app.db.migrations import apply_migrations
from app.db.repos.models import ModelRepo, ModelRow
from app.runtime.backends import registry
from tests.conftest import csrf_header, jwt_login, seed_admin_user
from tests.unit.runtime.module_fixtures import FakeModules, entry, install, use_listing

BODY = {"served_model_name": "x", "hf_repo": "o/r", "gpu_indices": [0]}
NIGHTLY = "1.3.0-nightly.20261207"


@pytest.fixture
def db_path(client: TestClient, tmp_data_dir: Path) -> Path:
    client.get("/healthz")
    p = tmp_data_dir / "vllm-warden.db"
    seed_admin_user(p, allowed_gpu_indices=[0, 1])
    return p


@pytest.fixture
def auth(client: TestClient) -> dict[str, str]:
    return {**jwt_login(client), **csrf_header(client)}


@pytest.fixture
def fake(monkeypatch) -> FakeModules:
    f = FakeModules(
        [
            entry("strata-like", "1.2.0"),
            entry("strata-like", "1.0.0"),
            entry("strata-like", NIGHTLY, prerelease=True),
            entry("other-mod", "2.0.0"),
            entry("nightly-only", "0.1.0-nightly.1", prerelease=True),
        ]
    )
    use_listing(monkeypatch, f)
    monkeypatch.setattr(registry, "_INVALID_MODULES", [])
    install(monkeypatch, f)
    return f


def _rows(db_path: Path) -> list[ModelRow]:
    async def _go():
        async with open_db(str(db_path)) as db:
            return await ModelRepo(db).list_all()

    return asyncio.run(_go())


def _seed(db_path: Path, **over) -> None:
    base = dict(
        id="m1",
        served_model_name="x",
        hf_repo="a/b",
        hf_revision="main",
        gpu_indices=[0],
        tensor_parallel_size=1,
        dtype=None,
        max_model_len=2048,
        gpu_memory_utilization=0.9,
        trust_remote_code=False,
        extra_args=[],
        status="pulled",
        pulled_bytes=0,
        pulled_total=None,
        last_error=None,
        extra_env={},
    )
    base.update(over)

    async def _go():
        async with open_db(str(db_path)) as db:
            await ModelRepo(db).insert(ModelRow(**base))

    asyncio.run(_go())


def _create(client, auth, **extra):
    return client.post(
        "/api/models", json={**BODY, "backend": "strata-like", **extra}, headers=auth
    )


@pytest.mark.asyncio
async def test_migration_0075_adds_nullable_column(tmp_path):
    async with open_db(str(tmp_path / "t.db")) as db:
        await apply_migrations(db)
        cols = {r[1]: r for r in await (await db.execute("PRAGMA table_info(models)")).fetchall()}
    assert cols["engine_module_version"][3] == 0  # notnull
    assert cols["engine_module_version"][4] is None  # no default


def test_unpinned_uses_the_newest_release(db_path, auth, client, fake):
    r = _create(client, auth)
    assert r.status_code == 201, r.text
    assert _rows(db_path)[0].engine_module_version is None
    assert fake.requests[-1][1] == "modules/strata-like/validate-settings?version=1.2.0"
    got = client.get(f"/api/models/{r.json()['id']}", headers=auth).json()
    assert got["engine_module_version"] is None
    assert got["engine_error"] is None


@pytest.mark.parametrize("version", ["1.0.0", NIGHTLY])
def test_a_pin_is_stored_and_settings_are_checked_against_it(db_path, auth, client, fake, version):
    r = _create(client, auth, engine_module_version=version, engine_settings={"slots": 2})
    assert r.status_code == 201, r.text
    assert _rows(db_path)[0].engine_module_version == version
    assert fake.requests[-1][1] == f"modules/strata-like/validate-settings?version={version}"
    got = client.get(f"/api/models/{r.json()['id']}", headers=auth).json()
    assert got["engine_module_version"] == version


def test_a_pin_to_a_version_that_is_not_installed_is_refused(db_path, auth, client, fake):
    r = _create(client, auth, engine_module_version="9.9.9")
    assert r.status_code == 422
    assert "engine module 'strata-like' version '9.9.9' is not installed" in r.text
    assert _rows(db_path) == []


@pytest.mark.parametrize(
    "version", ["1.2", "1.2.0+build.5", "V1.2.0", "1.2.0-Nightly", "01.2.0", "1.2.0\n", ""]
)
def test_a_malformed_pin_is_refused(db_path, auth, client, fake, version):
    r = _create(client, auth, engine_module_version=version)
    assert r.status_code == 422
    assert "invalid engine_module_version" in r.text
    assert _rows(db_path) == []


def test_a_pin_longer_than_a_mount_name_allows_is_refused(db_path, auth, client, fake):
    version = "1.0.0-" + "a" * 60
    r = _create(client, auth, engine_module_version=version)
    assert r.status_code == 422
    assert "invalid engine_module_version" in r.text


def test_a_builtin_engine_takes_no_module_pin(db_path, auth, client, fake):
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "vllm", "engine_module_version": "1.2.0"},
        headers=auth,
    )
    assert r.status_code == 422
    assert "takes no engine_module_version" in r.text


def test_a_nightly_only_module_needs_a_pin(db_path, auth, client, fake):
    r = client.post("/api/models", json={**BODY, "backend": "nightly-only"}, headers=auth)
    assert r.status_code == 422
    assert "has no released version; pin one with engine_module_version" in r.text
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "nightly-only", "engine_module_version": "0.1.0-nightly.1"},
        headers=auth,
    )
    assert r.status_code == 201, r.text


def test_patch_sets_and_clears_the_pin(db_path, auth, client, fake):
    _seed(db_path, backend="strata-like")
    r = client.patch(
        "/api/models/m1/settings", json={"engine_module_version": "8.0.0"}, headers=auth
    )
    assert r.status_code == 422
    assert _rows(db_path)[0].engine_module_version is None
    r = client.patch(
        "/api/models/m1/settings", json={"engine_module_version": NIGHTLY}, headers=auth
    )
    assert r.status_code == 200, r.text
    assert _rows(db_path)[0].engine_module_version == NIGHTLY
    r = client.patch("/api/models/m1/settings", json={"engine_module_version": None}, headers=auth)
    assert r.status_code == 200, r.text
    assert _rows(db_path)[0].engine_module_version is None


def test_a_move_to_another_engine_drops_the_pin(db_path, auth, client, fake):
    _seed(db_path, backend="strata-like", engine_module_version="1.0.0")
    r = client.patch("/api/models/m1/settings", json={"backend": "other-mod"}, headers=auth)
    assert r.status_code == 200, r.text
    assert _rows(db_path)[0].engine_module_version is None
    assert fake.requests[-1][1] == "modules/other-mod/validate-settings?version=2.0.0"
    _seed(
        db_path,
        id="m2",
        served_model_name="y",
        backend="strata-like",
        engine_module_version="1.0.0",
    )
    r = client.patch("/api/models/m2/settings", json={"backend": "vllm"}, headers=auth)
    assert r.status_code == 200, r.text
    assert _rows(db_path)[1].engine_module_version is None


def test_naming_the_same_engine_again_keeps_the_pin(db_path, auth, client, fake):
    _seed(db_path, backend="strata-like", engine_module_version="1.0.0")
    r = client.patch("/api/models/m1/settings", json={"backend": "strata-like"}, headers=auth)
    assert r.status_code == 200, r.text
    assert _rows(db_path)[0].engine_module_version == "1.0.0"


def test_the_plan_renders_the_pinned_version(db_path, auth, client, fake):
    _seed(db_path, backend="strata-like", engine_module_version=NIGHTLY)
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 200, r.text
    plans = [p for _, p, _ in fake.requests if "/plan" in p]
    assert plans == [f"modules/strata-like/plan?version={NIGHTLY}"]


def test_a_pinned_version_that_went_away_is_shown_and_refused_before_the_claim(
    db_path, auth, client, fake, monkeypatch
):
    _seed(db_path, backend="strata-like", engine_module_version="1.0.0")
    fake.valid = [e for e in fake.valid if e["version"] != "1.0.0"]
    use_listing(monkeypatch, fake)
    got = client.get("/api/models/m1", headers=auth).json()
    assert got["engine_error"] == "engine module 'strata-like' version '1.0.0' is not installed"
    sup = client.app.state.supervisor
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 422, r.text
    assert "version '1.0.0' is not installed" in r.text
    assert sup.gpus.all_claims() == {}
    assert _rows(db_path)[0].status == "pulled"
    assert not [p for _, p, _ in fake.requests if "/plan" in p]


def test_the_supervisor_refuses_a_missing_pin_itself(monkeypatch, fake):
    """Defence in depth: the shared pre-claim check, not only the HTTP route."""
    from types import SimpleNamespace

    from app.runtime.supervisor import require_installed_engine

    model = SimpleNamespace(backend="strata-like", engine_module_version="7.0.0")
    with pytest.raises(registry.UnknownBackendError, match="version '7.0.0' is not installed"):
        require_installed_engine(model, "local")
    unpinned = SimpleNamespace(backend="nightly-only", engine_module_version=None)
    with pytest.raises(registry.UnknownBackendError, match="no released version"):
        require_installed_engine(unpinned, "local")
    require_installed_engine(SimpleNamespace(backend="strata-like", engine_module_version=None))


def test_capability_lookups_use_the_pin_and_never_fail(fake):
    from types import SimpleNamespace

    pinned = SimpleNamespace(backend="strata-like", engine_module_version=NIGHTLY)
    assert registry.for_model(pinned).version_string() == NIGHTLY
    gone = SimpleNamespace(backend="strata-like", engine_module_version="7.0.0")
    assert registry.for_model(gone).version_string() == "1.2.0"


def test_backends_lists_module_versions(db_path, auth, client, fake):
    r = client.get("/api/system/backends", headers=auth)
    assert r.status_code == 200, r.text
    by_name = {b["name"]: b for b in r.json()["backends"]}
    assert by_name["strata-like"]["module_versions"] == [NIGHTLY, "1.2.0", "1.0.0"]
    assert by_name["strata-like"]["has_release"] is True
    assert by_name["nightly-only"]["has_release"] is False
    assert by_name["vllm"]["module_versions"] == []
    assert by_name["vllm"]["has_release"] is True


# -- review follow-ups: every per-version capability answer uses the pinned version ----------


def _with_caps(e: dict, **caps) -> dict:
    return {**e, "capabilities": {**e["capabilities"], **caps}}


@pytest.fixture
def split_caps(monkeypatch) -> FakeModules:
    """The release isolates by cache_salt and supports DP; the nightly does neither."""
    f = FakeModules(
        [
            _with_caps(
                entry("strata-like", "1.2.0"),
                honours_cache_salt=True,
                supports_data_parallel=True,
                max_gpus=8,
            ),
            _with_caps(entry("strata-like", NIGHTLY, prerelease=True), max_gpus=8),
        ]
    )
    use_listing(monkeypatch, f)
    install(monkeypatch, f)
    return f


def test_cache_isolation_is_decided_by_the_pinned_version(split_caps):
    from types import SimpleNamespace

    from app.proxy.kv_scope import can_isolate, can_isolate_backend

    assert can_isolate_backend("strata-like") is True
    assert can_isolate_backend("strata-like", NIGHTLY) is False
    # A version that is not installed: fail closed.
    assert can_isolate_backend("strata-like", "7.0.0") is False
    assert (
        can_isolate(SimpleNamespace(backend="strata-like", engine_module_version=NIGHTLY)) is False
    )
    assert can_isolate(SimpleNamespace(backend="strata-like", engine_module_version=None)) is True


def test_the_running_variant_carries_the_launched_module_version(split_caps):
    from types import SimpleNamespace

    from app.proxy.kv_scope import can_isolate_running, running_module_version
    from app.runtime.variants import runtime_facts, variant_of

    row = SimpleNamespace(
        id="m1",
        served_model_name="x",
        backend="strata-like",
        engine_module_version=None,
        hf_repo="o/r",
        hf_revision="main",
        extra_args=[],
        trust_remote_code=False,
    )
    facts = runtime_facts(
        backend="strata-like",
        image=None,
        hf_cache_dir=None,
        hf_repo="o/r",
        revision="main",
        module_version=NIGHTLY,
    )
    launched = variant_of(row, None, facts)
    assert launched.descriptor["module_version"] == NIGHTLY
    assert launched.descriptor["engine_version"] == NIGHTLY
    # The row now says "unpinned" (newest release, which isolates): the running nightly decides.
    assert running_module_version(None, row, launched) == NIGHTLY
    assert can_isolate_running(None, row, launched) is False
    other = variant_of(
        row,
        None,
        runtime_facts(
            backend="strata-like",
            image=None,
            hf_cache_dir=None,
            hf_repo="o/r",
            revision="main",
            module_version="1.2.0",
        ),
    )
    assert other.id != launched.id


def test_builtin_variants_keep_their_ids():
    """No module_version key for a built-in engine, so recorded variant ids do not change."""
    from types import SimpleNamespace

    from app.runtime.variants import descriptor_of

    row = SimpleNamespace(id="m1", backend="vllm", hf_repo="o/r", extra_args=[])
    assert "module_version" not in descriptor_of(row)


def test_data_parallel_is_checked_against_the_pinned_version(db_path, auth, client, split_caps):
    body = {**BODY, "backend": "strata-like", "gpu_indices": [0, 1], "data_parallel_size": 2}
    r = client.post("/api/models", json=body, headers=auth)
    assert r.status_code == 201, r.text
    r = client.post(
        "/api/models",
        json={**body, "served_model_name": "y", "engine_module_version": NIGHTLY},
        headers=auth,
    )
    assert r.status_code == 422
    assert "data_parallel_size > 1" in r.text


def test_the_load_fingerprint_changes_only_with_a_pin():
    from types import SimpleNamespace

    from app.db.repos.load_history import load_fingerprint

    def row(pin):
        return SimpleNamespace(backend="strata-like", engine_module_version=pin, hf_repo="o/r")

    unpinned = load_fingerprint(row(None), None, baked_engine_version="1.2.0")
    assert unpinned == load_fingerprint(
        SimpleNamespace(backend="strata-like", hf_repo="o/r"), None, baked_engine_version="1.2.0"
    )
    assert load_fingerprint(row(NIGHTLY), None, baked_engine_version="1.2.0") != unpinned


def test_prerelease_precedence_is_numeric():
    key = registry._semver_key
    order = ["1.0.0-nightly.9", "1.0.0-nightly.10", "1.0.0-rc.1", "1.0.0", "1.0.1-alpha"]
    assert sorted(reversed(order), key=key) == order


def test_a_data_version_of_a_bundled_id_is_used_only_when_pinned(monkeypatch):
    f = FakeModules(
        [
            entry("strata-like", "1.0.0", source="bundled"),
            entry("strata-like", "2.0.0", source="data"),
        ]
    )
    use_listing(monkeypatch, f)
    assert registry.module_for("strata-like").version == "1.0.0"
    assert registry.module_for("strata-like", "2.0.0").source == "data"
    assert registry.version_refusal("strata-like", "2.0.0") is None
