"""Models accept any installed engine; ``engine_settings`` are checked with the module on write."""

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
    f = FakeModules([entry("strata-like", "1.2.0")])
    use_listing(monkeypatch, f)
    monkeypatch.setattr(registry, "_INVALID_MODULES", [])
    install(monkeypatch, f)
    return f


BODY = {"served_model_name": "x", "hf_repo": "o/r", "gpu_indices": [0]}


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


def test_create_model_unknown_backend_422(db_path, auth, client, fake):
    r = client.post("/api/models", json={**BODY, "backend": "warp"}, headers=auth)
    assert r.status_code == 422
    assert "unknown engine 'warp'" in r.text
    assert _rows(db_path) == []


def test_create_model_bad_id_422(db_path, auth, client, fake):
    r = client.post("/api/models", json={**BODY, "backend": "Strata_Like"}, headers=auth)
    assert r.status_code == 422
    assert "invalid engine id" in r.text


def test_create_on_a_module_and_engine_settings_round_trip(db_path, auth, client, fake):
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "strata-like", "engine_settings": {"slots": 8}},
        headers=auth,
    )
    assert r.status_code == 201, r.text
    mid = r.json()["id"]
    assert (mid, _rows(db_path)[0].engine_settings) == (mid, {"slots": 8})
    got = client.get(f"/api/models/{mid}", headers=auth).json()
    assert got["backend"] == "strata-like"
    assert got["engine_settings"] == {"slots": 8}
    assert got["engine_error"] is None
    assert fake.requests[-1][1].startswith("modules/strata-like/validate-settings?version=1.2.0")


def test_engine_settings_validated_on_write(db_path, auth, client, fake):
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "strata-like", "engine_settings": {"slots": "x"}},
        headers=auth,
    )
    assert r.status_code == 422
    assert r.json()["detail"]["errors"] == [{"name": "slots", "reason": "must be an integer"}]
    assert _rows(db_path) == []


def test_patch_engine_settings_validated(db_path, auth, client, fake):
    _seed(db_path, backend="strata-like")
    r = client.patch(
        "/api/models/m1/settings", json={"engine_settings": {"slots": "x"}}, headers=auth
    )
    assert r.status_code == 422, r.text
    assert _rows(db_path)[0].engine_settings is None
    r = client.patch(
        "/api/models/m1/settings", json={"engine_settings": {"slots": 2}}, headers=auth
    )
    assert r.status_code == 200, r.text
    assert _rows(db_path)[0].engine_settings == {"slots": 2}


def test_write_refused_when_lmw_is_down(db_path, auth, client, fake):
    fake.down = True
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "strata-like", "engine_settings": {"slots": 8}},
        headers=auth,
    )
    assert r.status_code == 503
    assert _rows(db_path) == []


def test_engine_settings_refused_for_builtin(db_path, auth, client, fake):
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "vllm", "engine_settings": {"a": 1}},
        headers=auth,
    )
    assert r.status_code == 422
    assert "vllm takes no engine_settings" in r.text
    assert _rows(db_path) == []


@pytest.mark.parametrize(
    "extra,field",
    [
        ({"engine_vllm_version": "0.10.0"}, "engine_vllm_version applies to vllm only"),
        ({"engine_channel": "stable"}, "engine_channel applies to vllm only"),
        ({"extra_args": ["--x"]}, "takes engine_settings, not extra_args"),
        ({"extra_env": {"A": "1"}}, "takes engine_settings, not extra_env"),
    ],
)
def test_module_refuses_what_it_would_ignore(db_path, auth, client, fake, extra, field):
    r = client.post("/api/models", json={**BODY, "backend": "strata-like", **extra}, headers=auth)
    assert r.status_code == 422, r.text
    assert field in r.text
    assert _rows(db_path) == []


def test_reserved_setting_in_engine_settings_surfaces_lmw_errors(db_path, auth, client, fake):
    # lmw refuses a reserved name in engine_settings; its errors reach the client.
    orig = fake.handler

    def handler(request):
        import httpx

        if request.url.path.endswith("validate-settings"):
            return httpx.Response(
                422,
                json={
                    "detail": "invalid engine_settings",
                    "errors": [{"name": "max_model_len", "reason": "comes from the model"}],
                },
            )
        return orig(request)

    import httpx

    from app.system import lmw_internal

    lmw_internal._transport = httpx.MockTransport(handler)
    r = client.post(
        "/api/models",
        json={**BODY, "backend": "strata-like", "engine_settings": {"max_model_len": 1}},
        headers=auth,
    )
    assert r.status_code == 422
    assert r.json()["detail"]["errors"][0]["name"] == "max_model_len"


def test_missing_module_model_lists_with_error_and_load_refused(db_path, auth, client, monkeypatch):
    _seed(db_path, backend="strata-like", engine_settings={"slots": 2})
    # not installed in this run: the registry has no such module
    monkeypatch.setattr(registry, "_MODULES", {})
    listed = client.get("/api/models", headers=auth).json()["models"]
    assert listed[0]["engine_error"] == "engine module 'strata-like' not installed"
    assert listed[0]["backend"] == "strata-like"
    sup = client.app.state.supervisor
    # Refused before the claim in lmw (the route's first lmw call) and any GPU check.
    monkeypatch.setattr(sup, "claim", lambda *a: pytest.fail("claimed a missing engine"))
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 422
    assert "engine module 'strata-like' not installed" in r.text
    assert sup.gpus.all_claims() == {}
    assert _rows(db_path)[0].status == "pulled"


def test_supervisor_load_refused_before_gpu_claim(monkeypatch):
    from types import SimpleNamespace

    from app.runtime.supervisor import require_installed_engine

    monkeypatch.setattr(registry, "_MODULES", {})
    model = SimpleNamespace(id="m1", backend="strata-like", gpu_indices=[0])
    with pytest.raises(
        registry.UnknownBackendError, match="engine module 'strata-like' not installed"
    ):
        require_installed_engine(model)


@pytest.mark.asyncio
async def test_supervisor_load_leaves_the_gpu_ledger_untouched(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from app.runtime.lmw_supervisor import LmwSupervisor

    monkeypatch.setattr(registry, "_MODULES", {})
    sup = LmwSupervisor.__new__(LmwSupervisor)
    sup._lock = asyncio.Lock()
    sup._handles = {}
    sup.settings = SimpleNamespace(engine_driver="local")

    async def _prep(model):
        return model, {}, None

    async def _no_claim(*a, **k):
        pytest.fail("reached the GPU claim for a missing engine")

    sup._prepare_kv = _prep  # type: ignore[method-assign]
    sup._ensure_admission = _no_claim  # type: ignore[method-assign]
    sup._gpu_precheck = _no_claim  # type: ignore[method-assign]
    sup._claim_body = _no_claim  # type: ignore[method-assign]
    model = SimpleNamespace(id="m1", backend="strata-like", gpu_indices=[0])
    with pytest.raises(registry.UnknownBackendError, match="not installed"):
        await sup.load(model, port=10000)


def test_backends_route_lists_modules_and_invalid(db_path, client, auth, fake):
    fake.invalid = [{"dir": "/d/x", "id": None, "code": "parse", "reason": "bad"}]
    registry._INVALID_MODULES[:] = fake.invalid
    body = client.get("/api/system/backends", headers=auth).json()
    names = [b["name"] for b in body["backends"]]
    assert "strata-like" in names
    mod = next(b for b in body["backends"] if b["name"] == "strata-like")
    assert mod["version"] == "1.2.0"
    assert mod["version_pin_available"] is False
    assert body["invalid_modules"] == fake.invalid


def test_schema_enum_lists_installed_modules(fake):
    from app.models.schemas import ModelCreate

    enum = ModelCreate.model_json_schema()["properties"]["backend"]["enum"]
    assert "strata-like" in enum
    assert enum[0] in ("vllm", "llamacpp", "mlx")


@pytest.mark.asyncio
async def test_migration_0074_adds_nullable_column(tmp_path):
    async with open_db(str(tmp_path / "t.db")) as db:
        await apply_migrations(db)
        cols = {r[1]: r for r in await (await db.execute("PRAGMA table_info(models)")).fetchall()}
    assert "engine_settings" in cols
    assert cols["engine_settings"][3] == 0  # notnull
    assert cols["engine_settings"][4] is None  # no default


@pytest.mark.asyncio
async def test_lmw_supervisor_load_leaves_the_gpu_ledger_untouched(monkeypatch):
    from types import SimpleNamespace

    from app.runtime.lmw_supervisor import LmwSupervisor

    monkeypatch.setattr(registry, "_MODULES", {})
    sup = LmwSupervisor.__new__(LmwSupervisor)
    sup._lock = asyncio.Lock()
    sup._handles = {}
    sup.settings = SimpleNamespace(engine_driver="local")
    sup.gpus = SimpleNamespace(
        claim=lambda *a, **k: pytest.fail("claimed a GPU for a missing engine"),
        release=lambda *a, **k: pytest.fail("released"),
    )

    async def _prep(model):
        return model, {}, None

    sup._prepare_kv = _prep  # type: ignore[method-assign]
    model = SimpleNamespace(id="m1", backend="strata-like", gpu_indices=[0])
    with pytest.raises(registry.UnknownBackendError, match="not installed"):
        await sup.load(model, port=10000)


@pytest.mark.parametrize(
    "extra",
    [
        {"engine_image": "x/y:1"},
        {"dtype": "float16"},
        {"max_batch_size": 4},
        {"n_gpu_layers": 10},
        {"mmproj_filename": "p.gguf"},
        {"parallelism_strategy": "tp"},
        {"cache_tier": "on"},
        {"cache_min_tokens": 2048},
        {"cache_max_gb": 5},
    ],
)
def test_module_refuses_columns_its_plan_never_reads(db_path, auth, client, fake, extra):
    r = client.post("/api/models", json={**BODY, "backend": "strata-like", **extra}, headers=auth)
    assert r.status_code == 422, r.text
    field = next(iter(extra))
    assert f"{field} does not apply to engine module 'strata-like'; use engine_settings" in r.text
    assert _rows(db_path) == []


def test_empty_engine_settings_on_a_builtin_is_stored_as_null(db_path, auth, client, fake):
    r = client.post(
        "/api/models", json={**BODY, "backend": "vllm", "engine_settings": {}}, headers=auth
    )
    assert r.status_code == 201, r.text
    assert r.json().get("engine_settings") is None
    assert _rows(db_path)[0].engine_settings is None


def test_effective_argv_of_a_missing_module_is_refused_not_500(db_path, auth, client, monkeypatch):
    _seed(db_path, backend="strata-like")
    monkeypatch.setattr(registry, "_MODULES", {})
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 422
    assert "engine module 'strata-like' not installed" in r.text


def test_effective_argv_plans_off_the_loop_and_maps_lmw_errors(
    db_path, auth, client, fake, monkeypatch
):
    import asyncio as aio

    _seed(db_path, backend="strata-like")
    seen: list[bool] = []
    real = registry.get("strata-like").plan

    def plan(*a, **k):
        try:
            aio.get_running_loop()
            seen.append(True)  # on the event loop
        except RuntimeError:
            seen.append(False)
        return real(*a, **k)

    monkeypatch.setattr(registry.get("strata-like"), "plan", plan)
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 200, r.text
    assert seen == [False]
    fake.down = True
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 503
    assert "strata-like" in r.text


def test_unrelated_patch_of_a_row_whose_module_is_gone_is_refused(
    db_path, auth, client, monkeypatch
):
    """Pinned behaviour: the row is readable, but any edit re-validates its engine, so it is
    a 422 'unknown engine' until the module is back (or the backend is changed)."""
    _seed(db_path, backend="strata-like")
    monkeypatch.setattr(registry, "_MODULES", {})
    r = client.patch("/api/models/m1/settings", json={"max_batch_size": 2}, headers=auth)
    assert r.status_code == 422
    assert "unknown engine 'strata-like'" in r.text


# --- final fix wave -------------------------------------------------------------------


@pytest.fixture
def lmw_down(monkeypatch):
    """lmw did not answer at startup: no modules, and the registry knows why."""
    monkeypatch.setattr(registry, "_MODULES", {})
    monkeypatch.setattr(registry, "_INVALID_MODULES", [])
    monkeypatch.setattr(registry, "_MODULES_UNAVAILABLE", True)


UNAVAILABLE = "engine modules unavailable (lmw not reachable)"


def test_lmw_down_rows_say_modules_unavailable(db_path, auth, client, lmw_down):
    _seed(db_path, backend="strata-like")
    listed = client.get("/api/models", headers=auth).json()["models"]
    assert listed[0]["engine_error"] == UNAVAILABLE
    sup = client.app.state.supervisor
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 503, r.text
    assert UNAVAILABLE in r.text
    assert sup.gpus.all_claims() == {}
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 503
    assert UNAVAILABLE in r.text


def test_lmw_down_writes_to_module_backends_are_503(db_path, auth, client, lmw_down):
    r = client.post("/api/models", json={**BODY, "backend": "strata-like"}, headers=auth)
    assert r.status_code == 503, r.text
    assert UNAVAILABLE in r.text
    assert _rows(db_path) == []
    _seed(db_path, backend="strata-like")
    r = client.patch("/api/models/m1/settings", json={"max_batch_size": 2}, headers=auth)
    assert r.status_code == 503, r.text
    assert UNAVAILABLE in r.text
    # Moving the row to a built-in engine is still possible.
    r = client.patch("/api/models/m1/settings", json={"backend": "vllm"}, headers=auth)
    assert r.status_code == 200, r.text
    assert _rows(db_path)[0].backend == "vllm"


def test_changing_backend_to_a_builtin_clears_engine_settings(db_path, auth, client, fake):
    _seed(db_path, backend="strata-like", engine_settings={"slots": 2})
    r = client.patch("/api/models/m1/settings", json={"backend": "vllm"}, headers=auth)
    assert r.status_code == 200, r.text
    row = _rows(db_path)[0]
    assert (row.backend, row.engine_settings) == ("vllm", None)
    # Naming engine_settings with a built-in is still refused, not silently dropped.
    _seed(
        db_path, id="m2", served_model_name="y", backend="strata-like", engine_settings={"slots": 2}
    )
    r = client.patch(
        "/api/models/m2/settings",
        json={"backend": "vllm", "engine_settings": {"slots": 2}},
        headers=auth,
    )
    assert r.status_code == 422, r.text


def test_effective_argv_plan_refusal_is_422_naming_the_setting(
    db_path, auth, client, fake, monkeypatch
):
    import httpx

    from app.system import lmw_internal

    _seed(db_path, backend="strata-like")
    orig = fake.handler

    def handler(request):
        if request.url.path.endswith("/plan"):
            return httpx.Response(
                422,
                json={
                    "detail": "invalid engine_settings",
                    "errors": [{"name": "slots", "reason": "above maximum 64"}],
                },
            )
        return orig(request)

    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(handler))
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 422, r.text
    assert "slots: above maximum 64" in r.text


def test_backends_route_says_whether_unsigned_modules_are_allowed(
    db_path, client, auth, fake, monkeypatch
):
    body = client.get("/api/system/backends", headers=auth).json()
    assert body["modules_allow_unsigned"] is False
    monkeypatch.setattr(registry, "_MODULES_ALLOW_UNSIGNED", True)
    body = client.get("/api/system/backends", headers=auth).json()
    assert body["modules_allow_unsigned"] is True


def test_backends_route_carries_module_trust_and_the_revocation_serial(
    db_path, client, auth, monkeypatch
):
    trust = {"state": "signed", "key_id": "0123456789abcdef", "key_name": "ci"}
    f = FakeModules([entry("strata-like", "1.2.0", trust=trust)])
    use_listing(monkeypatch, f)
    install(monkeypatch, f)
    monkeypatch.setattr(registry, "_REVOCATION_SERIAL", 5)
    body = client.get("/api/system/backends", headers=auth).json()
    assert body["modules_revocation_serial"] == 5
    by_name = {b["name"]: b for b in body["backends"]}
    assert by_name["strata-like"]["module_trust"] == trust
    assert by_name["vllm"]["module_trust"] is None
    monkeypatch.setattr(registry, "_REVOCATION_SERIAL", None)
    body = client.get("/api/system/backends", headers=auth).json()
    assert body["modules_revocation_serial"] is None


def test_load_of_a_module_the_driver_cannot_run_is_refused_before_the_claim(
    db_path, auth, client, monkeypatch
):
    f = FakeModules([entry("strata-like", "1.2.0", form="image")])
    use_listing(monkeypatch, f)
    install(monkeypatch, f)
    _seed(db_path, backend="strata-like")
    sup = client.app.state.supervisor
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 422, r.text
    assert "subprocess driver cannot run it" in r.text
    assert sup.gpus.all_claims() == {}
    assert _rows(db_path)[0].status == "pulled"


def test_proxy_engine_id_and_priority_of_a_missing_module_do_not_raise(monkeypatch):
    from types import SimpleNamespace

    from app.proxy import routes as proxy_routes

    monkeypatch.setattr(registry, "_MODULES", {})
    model = SimpleNamespace(backend="strata-like", served_model_name="x")
    assert proxy_routes._engine_model_id(model) == "x"
    assert proxy_routes._supports_request_priority(model) is False
    vllm_row = SimpleNamespace(backend="vllm", served_model_name="y")
    assert proxy_routes._engine_model_id(vllm_row) == "y"
