"""Template engine modules read from lmw become backends; behaviour ones keep their Python backend."""

import pytest

from app.runtime.backends import registry
from app.runtime.backends.module_backend import ModuleBackend
from app.runtime.backends.vllm import VllmBackend
from app.system import lmw_internal
from tests.unit.runtime.module_fixtures import FakeModules, entry, install


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(registry, "_MODULES", {})
    monkeypatch.setattr(registry, "_MODULE_VERSIONS", {})
    monkeypatch.setattr(registry, "_RELEASED", frozenset())
    monkeypatch.setattr(registry, "_INVALID_MODULES", [])
    monkeypatch.setattr(registry, "_MODULES_UNAVAILABLE", False)
    monkeypatch.setattr(registry, "_MODULES_ALLOW_UNSIGNED", False)
    monkeypatch.setattr(registry, "_REVOCATION_SERIAL", None)
    monkeypatch.setattr(registry, "REFRESH_RETRY_S", 0.0)


def _lmw_modules(monkeypatch, fake):
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    install(monkeypatch, fake)


def test_template_module_registered_behind_lmw(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert "strata-like" in registry.available()
    backend = registry.get("strata-like")
    assert isinstance(backend, ModuleBackend)
    assert backend.version_string() == "1.0.0"
    assert backend.capabilities.health_path == "/ping"
    assert backend.health_url("127.0.0.1", 9) == "http://127.0.0.1:9/ping"


def test_behaviour_module_keeps_python_backend(monkeypatch):
    fake = FakeModules([entry("vllm", launch="behaviour:vllm_launch"), entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert isinstance(registry.get("vllm"), VllmBackend)


def test_template_entry_cannot_take_a_builtin_id(monkeypatch):
    fake = FakeModules([entry("vllm")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert isinstance(registry.get("vllm"), VllmBackend)


def test_not_behind_lmw_no_modules(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    install(monkeypatch, fake)  # reachable, but VW_BEHIND_LMW is not set
    registry.refresh_modules()
    assert "strata-like" not in registry.available()
    assert fake.requests == []


def test_newest_release_wins_and_a_prerelease_only_id_needs_a_pin(monkeypatch):
    fake = FakeModules(
        [
            entry("strata-like", "2.0.0-rc.1", prerelease=True),
            entry("strata-like", "1.2.0"),
            entry("strata-like", "1.0.0"),
            entry("beta-only", "0.1.0-alpha.1", prerelease=True),
        ]
    )
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.get("strata-like").version_string() == "1.2.0"
    assert registry.module_versions("strata-like") == ["2.0.0-rc.1", "1.2.0", "1.0.0"]
    # A nightly is offered, but only to a model that pins it.
    assert "beta-only" in registry.available()
    assert registry.module_for("beta-only") is None
    assert "no released version" in registry.version_refusal("beta-only", None)
    assert registry.version_refusal("beta-only", "0.1.0-alpha.1") is None
    assert registry.module_for("beta-only", "0.1.0-alpha.1").version == "0.1.0-alpha.1"
    # The prerelease of an id with a release is used only when pinned.
    assert registry.module_for("strata-like", "2.0.0-rc.1").version == "2.0.0-rc.1"
    assert "is not installed" in registry.version_refusal("strata-like", "9.9.9")


def test_a_pinned_version_lmw_refused_says_so(monkeypatch):
    fake = FakeModules(
        [entry("strata-like", "1.0.0")],
        invalid=[
            {
                "dir": "/data/modules/strata-2",
                "id": "strata-like",
                "version": "2.0.0",
                "code": "revoked",
                "reason": "module strata-like 2.0.0 is revoked: bad",
            },
            {
                "dir": "/data/modules/broken",
                "id": None,
                "version": None,
                "code": "parse_error",
                "reason": "x",
            },
        ],
    )
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.version_refusal("strata-like", "2.0.0") == (
        "engine module 'strata-like' version '2.0.0' is refused by lmw (revoked)"
    )
    # Another version that lmw never saw is still just not installed.
    assert "is not installed" in registry.version_refusal("strata-like", "3.0.0")
    assert registry.invalid_modules()[0]["version"] == "2.0.0"


def test_lmw_unreachable_at_startup_fails_closed(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    fake.down = True
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()  # must not raise
    assert "strata-like" not in registry.available()
    assert "vllm" in registry.available() or "mlx" in registry.available()


def test_lmw_error_answer_fails_closed(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    import httpx

    monkeypatch.setattr(
        lmw_internal, "_transport", httpx.MockTransport(lambda r: httpx.Response(500, json={}))
    )
    registry.refresh_modules()
    assert "strata-like" not in registry.available()


def test_invalid_modules_are_kept(monkeypatch):
    bad = {"dir": "/d/x", "id": "x", "code": "parse", "reason": "bad toml"}
    fake = FakeModules([entry("strata-like")], invalid=[bad])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.invalid_modules() == [bad]


def test_plan_posts_context_and_reserved_columns(monkeypatch):
    from types import SimpleNamespace

    fake = FakeModules([entry("strata-like", "1.2.0")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    model = SimpleNamespace(
        hf_repo="org/x",
        served_model_name="x",
        gpu_indices=[1],
        engine_settings={"slots": 8},
        tensor_parallel_size=None,
        data_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.8,
    )
    monkeypatch.setenv("HOME", "/home/app")
    plan = registry.get("strata-like").plan(
        model, port=10001, bind_host="127.0.0.1", hf_token="tok", hf_cache_dir="/hf"
    )
    method, path, body = fake.requests[-1]
    assert (method, path) == ("POST", "modules/strata-like/plan?version=1.2.0")
    base_env = body["context"].pop("base_env")
    assert body["context"] == {
        "port": 10001,
        "host": "127.0.0.1",
        "model_path": None,
        "model_id": "org/x",
        "served_name": "x",
        "gpu_indices": [1],
    }
    assert base_env == {
        "HF_HUB_CACHE": "/hf",
        "HF_TOKEN": "tok",
        "HUGGING_FACE_HUB_TOKEN": "tok",
        "HOME": "/home/app",
        "PATH": "/usr/local/bin:/usr/bin:/bin",
    }
    assert body["engine_settings"] == {"slots": 8}
    assert body["model_settings"] == {
        "data_parallel_size": 1,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.8,
    }
    assert plan.argv[:3] == ["/mod/bin/serve", "--port", "10001"]
    assert plan.env == {"A": "1"}
    assert plan.gpu_indices == [1]


def test_plan_error_raises_with_the_reason(monkeypatch):
    from types import SimpleNamespace

    import httpx

    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    monkeypatch.setattr(
        lmw_internal,
        "_transport",
        httpx.MockTransport(
            lambda r: httpx.Response(422, json={"detail": "model_path has no value"})
        ),
    )
    model = SimpleNamespace(
        hf_repo="o/x", served_model_name="x", gpu_indices=[0], engine_settings=None
    )
    with pytest.raises(RuntimeError, match="model_path has no value"):
        registry.get("strata-like").plan(model, port=1, bind_host="127.0.0.1")


# --- final fix wave -------------------------------------------------------------------


def _model(**over):
    from types import SimpleNamespace

    base = dict(
        id="m1",
        backend="strata-like",
        hf_repo="o/x",
        served_model_name="x",
        gpu_indices=[0],
        engine_settings=None,
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_base_env_comes_from_the_builtin_env_helpers(monkeypatch):
    """The same values the built-in engines get, from the same helpers."""
    from app.platform_profile import PROFILE
    from app.runtime.backends.llamacpp.env import engine_path
    from app.runtime.backends.vllm.env import build_subprocess_env, hf_env

    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    monkeypatch.delenv("HOME", raising=False)
    registry.get("strata-like").plan(
        _model(), port=1, bind_host="127.0.0.1", hf_token="t", hf_cache_dir="/c"
    )
    base_env = fake.requests[-1][2]["context"]["base_env"]
    assert base_env == {**hf_env(hf_token="t", hf_cache_dir="/c"), "PATH": engine_path(PROFILE)}
    assert "HOME" not in base_env  # none to pass on
    vllm_env = build_subprocess_env(
        _model(tensor_parallel_size=1, data_parallel_size=1, extra_env={}),
        hf_token="t",
        hf_cache_dir="/c",
    )
    for key in ("HF_HUB_CACHE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PATH"):
        assert base_env[key] == vllm_env[key], key


def test_every_builtin_name_is_reserved_on_every_profile(monkeypatch):
    fake = FakeModules([entry("vllm"), entry("llamacpp"), entry("mlx"), entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert set(registry._MODULES) == {"strata-like"}
    assert set(registry.BUILTIN_BACKEND_NAMES) == {"vllm", "llamacpp", "mlx"}


def test_a_bundled_module_is_not_displaced_by_a_newer_data_version(monkeypatch):
    fake = FakeModules(
        [
            entry("strata-like", "2.0.0", source="data"),
            entry("strata-like", "1.0.0", source="bundled"),
            entry("other", "3.0.0", source="data"),
        ]
    )
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.get("strata-like").version_string() == "1.0.0"
    assert registry.get("other").version_string() == "3.0.0"


def test_plan_refusal_names_each_setting(monkeypatch):
    import httpx

    from app.runtime.backends.module_backend import ModulePlanRefused

    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    errors = [
        {"name": "slots", "reason": "above maximum 64"},
        {"name": "mode", "reason": "not one of: a, b"},
    ]
    monkeypatch.setattr(
        lmw_internal,
        "_transport",
        httpx.MockTransport(
            lambda r: httpx.Response(
                422, json={"detail": "invalid engine_settings", "errors": errors}
            )
        ),
    )
    with pytest.raises(ModulePlanRefused) as e:
        registry.get("strata-like").plan(_model(), port=1, bind_host="127.0.0.1")
    msg = str(e.value)
    assert "invalid engine_settings" in msg
    assert "slots: above maximum 64" in msg
    assert "mode: not one of: a, b" in msg
    assert isinstance(e.value, RuntimeError)


def test_plan_lmw_down_is_not_a_refusal(monkeypatch):
    from app.runtime.backends.module_backend import ModulePlanRefused

    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    fake.down = True
    with pytest.raises(RuntimeError) as e:
        registry.get("strata-like").plan(_model(), port=1, bind_host="127.0.0.1")
    assert not isinstance(e.value, ModulePlanRefused)


def _counting(fake, fail_first: int):
    import httpx

    calls = []

    def handler(request):
        calls.append(request.url.path)
        if len(calls) <= fail_first:
            raise httpx.ConnectError("refused")
        return fake.handler(request)

    return calls, httpx.MockTransport(handler)


def test_refresh_retries_once_then_reports_modules_unavailable(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    calls, transport = _counting(fake, fail_first=5)
    monkeypatch.setattr(lmw_internal, "_transport", transport)
    registry.refresh_modules()
    assert len(calls) == 2
    assert registry.modules_unavailable() is True
    assert "strata-like" not in registry.available()
    assert registry.missing_engine_reason("strata-like") == (
        "engine modules unavailable (lmw not reachable)"
    )
    assert registry.missing_engine_reason("vllm") is None
    assert registry.missing_engine_reason(None) is None


def test_refresh_retry_that_succeeds_loads_the_modules(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    calls, transport = _counting(fake, fail_first=1)
    monkeypatch.setattr(lmw_internal, "_transport", transport)
    registry.refresh_modules()
    assert len(calls) == 2
    assert registry.modules_unavailable() is False
    assert "strata-like" in registry.available()
    assert registry.missing_engine_reason("nope") == "engine module 'nope' not installed"


def test_allow_unsigned_is_read_from_the_listing(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    fake.allow_unsigned = True
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.modules_allow_unsigned() is True
    fake.allow_unsigned = False
    registry.refresh_modules()
    assert registry.modules_allow_unsigned() is False
    fake.down = True
    registry.refresh_modules()
    assert registry.modules_allow_unsigned() is False


@pytest.mark.parametrize(
    "form,driver,refusal",
    [
        ("folder", "local", None),
        (
            "folder",
            "docker",
            "engine module 'strata-like' has no image; the docker driver cannot run it",
        ),
        ("image", "docker", None),
        (
            "image",
            "local",
            "engine module 'strata-like' is image-only; the subprocess driver cannot run it",
        ),
        (None, "local", "engine module 'strata-like' does not say which driver can run it"),
    ],
)
def test_load_refusal_names_the_driver(monkeypatch, form, driver, refusal):
    fake = FakeModules([entry("strata-like", form=form)])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.load_refusal("strata-like", driver) == refusal
    assert registry.load_refusal("vllm", driver) is None


@pytest.mark.asyncio
async def test_supervisor_refuses_a_driver_mismatch_before_the_claim(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from app.runtime.lmw_supervisor import LmwSupervisor

    fake = FakeModules([entry("strata-like", form="folder")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    sup = LmwSupervisor.__new__(LmwSupervisor)
    sup._lock = asyncio.Lock()
    sup._handles = {}
    sup.settings = SimpleNamespace(engine_driver="docker")

    async def _prep(model):
        return model, {}, None

    async def _no_claim(*a, **k):
        pytest.fail("reached the claim for a launch the driver cannot run")

    sup._prepare_kv = _prep  # type: ignore[method-assign]
    sup._ensure_admission = _no_claim  # type: ignore[method-assign]
    sup._gpu_precheck = _no_claim  # type: ignore[method-assign]
    sup._claim_body = _no_claim  # type: ignore[method-assign]
    with pytest.raises(registry.EngineDriverMismatch, match="docker driver cannot run it"):
        await sup.load(_model(), port=10000)


def test_validate_engine_settings(monkeypatch):
    fake = FakeModules([entry("strata-like", "1.2.0")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.validate_engine_settings("strata-like", {}) == {"slots": 4}
    assert fake.requests[-1][1] == "modules/strata-like/validate-settings?version=1.2.0"
    with pytest.raises(registry.EngineSettingsError) as e:
        registry.validate_engine_settings("strata-like", {"slots": "x"})
    assert e.value.errors == [{"name": "slots", "reason": "must be an integer"}]
    fake.down = True
    with pytest.raises(registry.ModulesUnavailable):
        registry.validate_engine_settings("strata-like", {})
    with pytest.raises(registry.UnknownBackendError):
        registry.validate_engine_settings("nope", {})


@pytest.mark.parametrize("bad", ["Strata", "a", "x" * 33, "strata--like", "strata-", "strata\n"])
def test_bad_ids_are_refused_before_the_lookup(bad):
    from app.runtime.backends.module_backend import valid_module_id

    assert not valid_module_id(bad)


def test_newest_release_is_chosen_by_semver_not_listing_order(monkeypatch):
    fake = FakeModules(
        [
            entry("strata-like", "1.0.0"),
            entry("strata-like", "1.2.0"),
            entry("strata-like", "1.10.0"),
            entry("strata-like", "1.9.9"),
            entry("strata-like", "2.0.0-rc.1", prerelease=True),
        ]
    )
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.get("strata-like").version_string() == "1.10.0"


def test_malformed_entry_is_skipped_and_reported(monkeypatch):
    bad = entry("broken-one")
    bad["capabilities"] = "not a dict"
    fake = FakeModules([bad, entry("strata-like")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()  # must not raise
    assert "broken-one" not in registry.available()
    assert "strata-like" in registry.available()
    inv = registry.invalid_modules()
    assert [(i["id"], i["code"]) for i in inv] == [("broken-one", "parse_error")]
    assert inv[0]["reason"]


@pytest.mark.parametrize(
    "bundled",
    [
        entry("strata-like", "1.0.0-rc.1", prerelease=True, source="bundled"),
        entry("strata-like", "1.0.0", launch="behaviour:vllm_launch", source="bundled"),
    ],
)
def test_a_bundled_module_of_any_kind_holds_its_id(monkeypatch, bundled):
    """lmw resolves an id with any valid bundled module to the bundled one; a data release
    of that id is never offered unpinned."""
    fake = FakeModules([bundled, entry("strata-like", "2.0.0", source="data")])
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    # Unpinned, the data release is never used.
    assert registry.module_for("strata-like") is None


SIGNED = {"state": "signed", "key_id": "0123456789abcdef", "key_name": "ci"}


def test_listing_with_trust_revocation_and_a_bad_signature_is_read(monkeypatch):
    bad = {
        "dir": "/d/x",
        "id": "evil",
        "code": "bad_signature",
        "reason": "signature does not verify",
    }
    revoked = {"dir": "/d/y", "id": "old", "code": "revoked", "reason": "key revoked"}
    nolist = {"dir": "", "id": None, "code": "bad_signature", "reason": "revocation list"}
    fake = FakeModules(
        [entry("strata-like", "1.0.0", trust=SIGNED), entry("other", "1.0.0")],
        invalid=[bad, revoked, nolist],
    )
    fake.revocation = {"serial": 7, "source": "data"}
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert "strata-like" in registry.available()
    assert registry.module_trust("strata-like") == SIGNED
    assert registry.module_trust("strata-like", "1.0.0") == SIGNED
    assert registry.module_trust("other") == {"state": "unsigned", "key_id": None, "key_name": None}
    assert registry.module_trust("strata-like", "9.9.9") is None
    assert registry.module_trust("vllm") is None
    assert registry.module_trust(None) is None
    assert registry.invalid_modules() == [bad, revoked, nolist]
    assert registry.modules_revocation_serial() == 7


def test_revocation_serial_is_none_when_lmw_is_unavailable(monkeypatch):
    fake = FakeModules([entry("strata-like")])
    fake.revocation = {"serial": 3, "source": "bundled"}
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.modules_revocation_serial() == 3
    fake.down = True
    registry.refresh_modules()
    assert registry.modules_revocation_serial() is None


def test_an_older_lmw_without_trust_or_revocation_still_reads(monkeypatch):
    e = entry("strata-like")
    del e["trust"]
    fake = FakeModules([e])
    fake.listing = lambda: {"generation": 1, "valid": [e], "invalid": []}  # type: ignore[method-assign]
    _lmw_modules(monkeypatch, fake)
    registry.refresh_modules()
    assert registry.module_trust("strata-like") is None
    assert registry.modules_revocation_serial() is None
