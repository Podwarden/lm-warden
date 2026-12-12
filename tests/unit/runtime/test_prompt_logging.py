"""Under memory-only, engines never write prompt text to their logs.

The built-in engines start with request logging off (vLLM before 0.10.1 needs
``--disable-log-requests``; from 0.10.1 it is off unless asked for), and every operator
setting that turns it back on is refused: at save (422), at load (422) and before the
supervisor claims anything. Under ``stored`` nothing changes.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.db.repos.models import ModelRow
from app.lens import text_policy
from app.runtime.backends.llamacpp.args import build_llamacpp_args
from app.runtime.backends.paths import ResolvedModelPaths
from app.runtime.backends.prompt_logging import (
    ENGINE_LOGGING_REFUSED,
    LLAMACPP_ENV_PREFIX,
    LLAMACPP_FLAGS,
    LLAMACPP_VERBOSITY_FLAGS,
    SETTINGS_FILE_REFUSED,
    VLLM_FLAGS,
    VLLM_LEVEL_FLAGS,
    VLLM_OPT_IN_FROM,
    VLLM_VERSION_REQUIRED,
    VLLM_VERSION_REQUIRED_DOCKER,
    VLLM_VERSION_UNKNOWN,
    PromptLoggingRefused,
    load_refusal,
    prompt_logging_refusal,
    vllm_quiet_args,
)
from app.runtime.backends.vllm.args import (
    build_vllm_args,
    image_tag_vllm_version,
    vllm_version_for_logging,
)
from app.runtime.lmw_supervisor import LmwSupervisor
from app.system import lmw_internal
from tests.conftest import csrf_header, jwt_login, seed_admin_user
from tests.unit.runtime.fake_lmw import FakeLmw
from tests.unit.runtime.lmw_sup import Row, make_supervisor, stop_watchers

MEMORY = "holder-memory:900"
SECRET = "7a" * 32


def _args(field: str, what: str) -> str:
    return ENGINE_LOGGING_REFUSED.format(what=what, field=field)


# ---- vllm_quiet_args ---------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ((0, 9, 2), ["--disable-log-requests"]),
        ((0, 10, 0), ["--disable-log-requests"]),
        ((0, 10, 1), []),
        ((0, 11, 0), []),
        ((0, 32, 0), []),
    ],
)
def test_vllm_quiet_args_by_version(version, expected):
    assert vllm_quiet_args(version) == expected


def test_vllm_quiet_args_needs_the_version():
    assert VLLM_OPT_IN_FROM == (0, 10, 1)
    with pytest.raises(ValueError) as exc:
        vllm_quiet_args(None)
    assert str(exc.value) == VLLM_VERSION_REQUIRED


# ---- prompt_logging_refusal: the cases shared with lmw -----------------------

#: Read by lmw's tests too (lmw/src/engine/prompt_logging.rs), so both refuse the same set.
CASES = json.loads(
    (Path(__file__).resolve().parents[2] / "fixtures" / "prompt_logging" / "cases.json").read_text()
)
TEXTS = {"logging": ENGINE_LOGGING_REFUSED, "settings": SETTINGS_FILE_REFUSED}


def _case_id(c: dict[str, Any]) -> str:
    return f"{c['backend']}:{' '.join(c['args'])}:{c['env']}"


def test_the_shared_texts_are_ours():
    assert CASES["texts"] == TEXTS


@pytest.mark.parametrize("case", CASES["refused"], ids=_case_id)
def test_refusals(case):
    expected = TEXTS[case["text"]].format(what=case["what"], field=case["field"])
    assert prompt_logging_refusal(case["backend"], case["args"], case["env"]) == expected


@pytest.mark.parametrize("case", CASES["allowed"], ids=_case_id)
def test_allowed(case):
    assert prompt_logging_refusal(case["backend"], case["args"], case["env"]) is None


def test_every_refused_flag_has_a_case():
    """Each flag and env rule is exercised by at least one shared case."""
    whats = " ".join(c["what"] for c in CASES["refused"])
    for flag in [*VLLM_FLAGS, *VLLM_LEVEL_FLAGS, *LLAMACPP_FLAGS, *LLAMACPP_VERBOSITY_FLAGS]:
        assert flag in whats, flag
    assert LLAMACPP_ENV_PREFIX in whats


def test_other_backends_are_not_checked():
    assert prompt_logging_refusal("mlx", ["-v"], {}) is None
    assert prompt_logging_refusal("mlx", ["--enable-log-requests"], {}) is None


# ---- llama.cpp's LLAMA_ARG_LOG_* env twins never reach the engine -------------

#: LLAMA_ARG_LOG_FILE is refused outright by the general _FILE deny rule.
LLAMA_LOG_ENV = {"LLAMA_ARG_LOG_VERBOSITY": "9", "LLAMA_ARG_LOG_COLORS": "off"}


@pytest.mark.parametrize("policy", [None, MEMORY])
def test_llama_log_env_is_dropped_from_the_engine_env(monkeypatch, policy):
    """The llama.cpp env allowlist is GGML_ only (the bundled manifest says the same), so the
    engine's environment never carries LLAMA_ARG_LOG_*, whatever the policy. lmw refuses
    them at spawn under memory-only too (the shared cases)."""
    import tomllib

    from app.runtime.backends.llamacpp import LlamaCppBackend

    if policy is None:
        monkeypatch.delenv(text_policy.ENV, raising=False)
    else:
        monkeypatch.setenv(text_policy.ENV, policy)
    repo = Path(__file__).resolve().parents[3]
    manifest = tomllib.loads((repo / "modules/bundled/llamacpp/engine.toml").read_text())
    prefixes = manifest["capabilities"]["env_prefixes"]
    assert not any(LLAMACPP_ENV_PREFIX.startswith(p) for p in prefixes), prefixes
    backend = LlamaCppBackend()
    assert not any(LLAMACPP_ENV_PREFIX.startswith(p) for p in backend.capabilities.env_prefixes)
    row = _LlamaRow(
        hf_repo="org/repo",
        hf_revision="main",
        filename="m.gguf",
        mmproj_filename=None,
        tensor_parallel_size=1,
        parallelism_strategy="auto",
        extra_env={**LLAMA_LOG_ENV, "GGML_CUDA_P2P": "1"},
    )
    if policy is not None:
        # Under memory-only the row does not get this far: the build refuses it.
        with pytest.raises(ValueError) as exc:
            _llama(row)
        assert str(exc.value) == _args("extra_env", "LLAMA_ARG_LOG_VERBOSITY")
        row.extra_env = {"GGML_CUDA_P2P": "1"}
        assert prompt_logging_refusal("llamacpp", [], LLAMA_LOG_ENV) is not None
        return
    plan = backend.plan(
        row,
        port=10001,
        bind_host="127.0.0.1",
        resolved=ResolvedModelPaths(model_path="/snap/m.gguf", snapshot_dir="/snap"),
    )
    assert plan.env.get("GGML_CUDA_P2P") == "1"
    assert not [k for k in plan.env if k.upper().startswith(LLAMACPP_ENV_PREFIX)], plan.env


def test_llama_log_env_is_refused_at_save_for_llamacpp(client, auth):
    """Not on the llama.cpp allowlist: a write naming one is refused under any policy."""
    r = client.post(
        "/api/models",
        json={
            "served_model_name": "m",
            "hf_repo": "o/r",
            "gpu_indices": [0],
            "backend": "llamacpp",
            "filename": "m.gguf",
            "extra_env": {"LLAMA_ARG_LOG_VERBOSITY": "9"},
        },
        headers=auth,
    )
    assert r.status_code == 422, r.text
    assert "LLAMA_ARG_LOG_VERBOSITY" in r.text


# ---- the builders ------------------------------------------------------------


def _vrow(**over: Any) -> ModelRow:
    base: dict[str, Any] = dict(
        id="qwen",
        served_model_name="qwen3.5-9b",
        hf_repo="Qwen/Qwen3.5-9B",
        hf_revision=None,
        gpu_indices=[0],
        tensor_parallel_size=1,
        dtype=None,
        max_model_len=None,
        gpu_memory_utilization=0.90,
        trust_remote_code=False,
        extra_args=["--max-log-len", "100"],
        extra_env={},
        status="pulled",
        pulled_bytes=0,
        pulled_total=None,
        last_error=None,
    )
    base.update(over)
    return ModelRow(**base)


class _LlamaRow:
    def __init__(self, **kw: Any) -> None:
        self.id = "m1"
        self.served_model_name = "qwen"
        self.max_model_len = None
        self.max_num_seqs = None
        self.n_gpu_layers = None
        self.gpu_indices = [0]
        self.extra_args: list[str] = []
        self.extra_env: dict[str, str] = {}
        for k, v in kw.items():
            setattr(self, k, v)


def _llama(row: Any) -> list[str]:
    return build_llamacpp_args(
        row,
        port=10001,
        bind_host="127.0.0.1",
        resolved=ResolvedModelPaths(model_path="/snap/model.gguf", snapshot_dir="/snap"),
    )


def _rows() -> dict[str, Any]:
    return {
        "old": _vrow(engine_vllm_version="v0.10.0"),
        "new": _vrow(engine_vllm_version="v0.32.0"),
        "llama": _LlamaRow(extra_args=["--log-colors", "off"]),
    }


def _argvs() -> dict[str, list[str]]:
    rows = _rows()
    return {
        "old": build_vllm_args(rows["old"], port=10001),
        "new": build_vllm_args(rows["new"], port=10001),
        "llama": _llama(rows["llama"]),
    }


def test_builders_under_memory_only(monkeypatch):
    monkeypatch.setenv(text_policy.ENV, MEMORY)
    old = build_vllm_args(_vrow(engine_vllm_version="v0.10.0"), port=10001)
    assert "--disable-log-requests" in old
    assert old.index("--disable-log-requests") < old.index("--max-log-len")
    assert old[-2:] == ["--max-log-len", "100"]

    new = build_vllm_args(_vrow(engine_vllm_version="v0.32.0"), port=10001)
    assert "--disable-log-requests" not in new
    assert "--enable-log-requests" not in new

    with pytest.raises(ValueError) as exc:
        build_vllm_args(_vrow(engine_image="registry.example/vllm:custom"), port=10001)
    assert str(exc.value) == VLLM_VERSION_REQUIRED

    with pytest.raises(ValueError) as exc:
        build_vllm_args(
            _vrow(engine_vllm_version="v0.32.0", extra_env={"VLLM_LOGGING_LEVEL": "DEBUG"}),
            port=10001,
        )
    assert str(exc.value) == _args("extra_env", "VLLM_LOGGING_LEVEL")

    with pytest.raises(ValueError) as exc:
        _llama(_LlamaRow(extra_args=["-v"]))
    assert str(exc.value) == _args("extra_args", "-v")


def test_builders_under_stored_are_unchanged(monkeypatch):
    monkeypatch.delenv(text_policy.ENV, raising=False)
    unset = _argvs()
    monkeypatch.setenv(text_policy.ENV, "stored")
    assert _argvs() == unset
    assert "--disable-log-requests" not in unset["old"]
    # An unpinned custom image and a logging flag still build under stored.
    build_vllm_args(_vrow(engine_image="registry.example/vllm:custom"), port=10001)
    assert _llama(_LlamaRow(extra_args=["-v"]))[-1] == "-v"


# ---- the vLLM version that really runs, by engine driver ---------------------

QUIET = "--disable-log-requests"
OLD_IMAGE = "vllm/vllm-openai:v0.9.2"
NEW_IMAGE = "vllm/vllm-openai:v0.32.0"
#: Default images whose tag names no vLLM version.
UNTAGGED_IMAGES = (
    "vllm/vllm-openai:latest",
    "vllm/vllm-openai@sha256:" + "ab" * 32,
    "vllm/vllm-openai",
    "registry.example:5000/vllm-openai",
)


@pytest.mark.parametrize(
    ("image", "version"),
    [
        (OLD_IMAGE, (0, 9, 2)),
        (NEW_IMAGE, (0, 32, 0)),
        ("vllm/vllm-openai:0.10", (0, 10, 0)),
        ("registry.example:5000/vllm/vllm-openai:v0.10.1@sha256:" + "cd" * 32, (0, 10, 1)),
        ("registry.example:5000/team/vllm:0.11.0-cu128", (0, 11, 0)),
        *((image, None) for image in UNTAGGED_IMAGES),
        ("vllm/vllm-openai:nightly-0.32.0", None),
        ("", None),
        (None, None),
    ],
)
def test_image_tag_vllm_version(image, version):
    assert image_tag_vllm_version(image) == version


def _baked(monkeypatch, version: str | None) -> None:
    from app.runtime import variants

    monkeypatch.setattr(variants, "baked_engine_version", lambda backend: version)


#: (row, driver, VLLM_ENGINE_IMAGE, baked vLLM) -> the version the engine runs, or the refusal.
#: Under docker a row with no pin or image runs VLLM_ENGINE_IMAGE, and so does a bare bundled
#: pin (``vllm.plan`` runs a bundled install only under the local driver).
DRIVER_CASES: list[tuple[str, dict[str, Any], str, str | None, str, tuple | str]] = [
    ("docker default, old tag", {}, "docker", OLD_IMAGE, "0.32.0", (0, 9, 2)),
    ("docker default, new tag", {}, "docker", NEW_IMAGE, "0.9.2", (0, 32, 0)),
    *(
        (f"docker default, {image}", {}, "docker", image, "0.32.0", VLLM_VERSION_REQUIRED_DOCKER)
        for image in UNTAGGED_IMAGES
    ),
    ("docker default, no image", {}, "docker", None, "0.32.0", VLLM_VERSION_REQUIRED_DOCKER),
    (
        "docker, bare pin, old tag",
        {"engine_vllm_version": "0.32.0"},
        "docker",
        OLD_IMAGE,
        "0.32.0",
        (0, 9, 2),
    ),
    (
        "docker, bare pin, untagged image",
        {"engine_vllm_version": "0.32.0"},
        "docker",
        "vllm/vllm-openai:latest",
        "0.32.0",
        VLLM_VERSION_REQUIRED_DOCKER,
    ),
    (
        "docker, channel and pin",
        {"engine_channel": "upstream", "engine_vllm_version": "v0.9.2"},
        "docker",
        NEW_IMAGE,
        "0.32.0",
        (0, 9, 2),
    ),
    (
        "docker, channel only",
        {"engine_channel": "upstream"},
        "docker",
        OLD_IMAGE,
        "0.32.0",
        (0, 9, 2),
    ),
    (
        "docker, channel and a pin that names no version",
        {"engine_channel": "upstream", "engine_vllm_version": "nightly"},
        "docker",
        NEW_IMAGE,
        "0.32.0",
        VLLM_VERSION_UNKNOWN,
    ),
    (
        "docker, custom image and pin",
        {"engine_image": "registry.example/vllm:custom", "engine_vllm_version": "0.9.2"},
        "docker",
        NEW_IMAGE,
        "0.32.0",
        (0, 9, 2),
    ),
    (
        "docker, custom image, no pin",
        {"engine_image": "registry.example/vllm:v0.32.0"},
        "docker",
        NEW_IMAGE,
        "0.32.0",
        VLLM_VERSION_REQUIRED,
    ),
    ("local, baked old", {}, "local", NEW_IMAGE, "0.9.2", (0, 9, 2)),
    ("local, baked new", {}, "local", OLD_IMAGE, "0.32.0", (0, 32, 0)),
    ("local, baked unreadable", {}, "local", NEW_IMAGE, None, VLLM_VERSION_UNKNOWN),
    (
        "local, bare pin",
        {"engine_vllm_version": "0.9.2"},
        "local",
        NEW_IMAGE,
        "0.32.0",
        (0, 9, 2),
    ),
    (
        "local, bare pin that names no version",
        {"engine_vllm_version": "contract-v1"},
        "local",
        NEW_IMAGE,
        "0.32.0",
        VLLM_VERSION_UNKNOWN,
    ),
    (
        "local, custom image, no pin",
        {"engine_image": "registry.example/vllm:custom"},
        "local",
        NEW_IMAGE,
        "0.32.0",
        VLLM_VERSION_REQUIRED,
    ),
]


def _driver_case(monkeypatch, image: str | None, baked: str | None) -> None:
    if image is None:
        monkeypatch.delenv("VLLM_ENGINE_IMAGE", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENGINE_IMAGE", image)
    _baked(monkeypatch, baked)


@pytest.mark.parametrize(
    ("row", "driver", "image", "baked", "want"),
    [case[1:] for case in DRIVER_CASES],
    ids=[case[0] for case in DRIVER_CASES],
)
def test_memory_only_quiet_flag_follows_the_running_vllm(
    monkeypatch, row, driver, image, baked, want
):
    monkeypatch.setenv(text_policy.ENV, MEMORY)
    _driver_case(monkeypatch, image, baked)
    model = _vrow(**row)
    if isinstance(want, str):
        assert vllm_version_for_logging(model, driver) is None
        with pytest.raises(PromptLoggingRefused) as exc:
            build_vllm_args(model, port=10001, driver=driver)
        assert str(exc.value) == want
        assert load_refusal(model, driver) == want
        return
    assert vllm_version_for_logging(model, driver) == want
    argv = build_vllm_args(model, port=10001, driver=driver)
    assert (QUIET in argv) is (want < VLLM_OPT_IN_FROM)
    assert load_refusal(model, driver) is None


@pytest.mark.parametrize(
    ("row", "driver", "image", "baked"),
    [case[1:5] for case in DRIVER_CASES],
    ids=[case[0] for case in DRIVER_CASES],
)
def test_stored_argv_is_unchanged_under_every_driver(monkeypatch, row, driver, image, baked):
    """Under stored the default image plays no part: the argv is the same with or without
    ``VLLM_ENGINE_IMAGE``, policy unset or ``stored``, and never gets the quiet flag."""
    _driver_case(monkeypatch, None, baked)
    monkeypatch.delenv(text_policy.ENV, raising=False)
    unset = build_vllm_args(_vrow(**row), port=10001, driver=driver)
    _driver_case(monkeypatch, image, baked)
    monkeypatch.setenv(text_policy.ENV, "stored")
    model = _vrow(**row)
    assert build_vllm_args(model, port=10001, driver=driver) == unset
    assert QUIET not in unset
    assert load_refusal(model, driver) is None


# ---- the model API -----------------------------------------------------------


@pytest.fixture
def memory_only(monkeypatch) -> None:
    monkeypatch.setenv(text_policy.ENV, MEMORY)


@pytest.fixture
def auth(client: TestClient, tmp_data_dir: Path) -> dict[str, str]:
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0, 1])
    return {**jwt_login(client), **csrf_header(client)}


@pytest.fixture
def lmw(client, monkeypatch) -> FakeLmw:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, "http://127.0.0.1:9")
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()
    fake = FakeLmw(secret=SECRET)
    monkeypatch.setattr(lmw_internal, "_transport", fake.transport())
    return fake


def _insert_row(
    db_path: Path,
    *,
    backend: str | None = None,
    extra_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
    engine_image: str | None = None,
    model_id: str = "m1",
) -> None:
    """A row as an earlier version stored it, bypassing today's write checks."""
    with sqlite3.connect(db_path) as db:
        db.execute(
            "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, "
            "gpu_indices, tensor_parallel_size, dtype, max_model_len, "
            "gpu_memory_utilization, trust_remote_code, extra_args, extra_env, status, "
            "pulled_bytes, pulled_total, last_error, backend, engine_image) "
            "VALUES (?, ?, 'o/r', 'main', '[0]', 1, NULL, NULL, 0.9, 0, ?, ?, 'pulled', "
            "0, NULL, NULL, ?, ?)",
            (
                model_id,
                model_id,
                json.dumps(extra_args or []),
                json.dumps(extra_env or {}),
                backend,
                engine_image,
            ),
        )
        db.commit()


def test_model_api_refuses_logging_flags(memory_only, client, auth, tmp_data_dir):
    r = client.post(
        "/api/models",
        json={
            "served_model_name": "m",
            "hf_repo": "o/r",
            "gpu_indices": [0],
            "extra_args": ["--enable-log-requests"],
        },
        headers=auth,
    )
    assert r.status_code == 422, r.text
    assert _args("extra_args", "--enable-log-requests") in r.text

    db = tmp_data_dir / "vllm-warden.db"
    _insert_row(db, extra_args=["--enable-log-requests"])
    r = client.patch(
        "/api/models/m1/settings",
        json={"extra_env": {"VLLM_LOGGING_LEVEL": "DEBUG"}},
        headers=auth,
    )
    assert r.status_code == 422, r.text
    assert _args("extra_env", "VLLM_LOGGING_LEVEL") in r.text

    # A write that does not touch extra_args/extra_env keeps the row editable.
    r = client.patch("/api/models/m1/settings", json={"gpu_memory_utilization": 0.8}, headers=auth)
    assert r.status_code == 200, r.text
    # ...and so does the write that removes the flag.
    r = client.patch("/api/models/m1/settings", json={"extra_args": []}, headers=auth)
    assert r.status_code == 200, r.text


def test_model_api_under_stored_accepts_logging_flags(client, auth):
    r = client.post(
        "/api/models",
        json={
            "served_model_name": "m",
            "hf_repo": "o/r",
            "gpu_indices": [0],
            "extra_args": ["--enable-log-requests"],
            "extra_env": {"VLLM_LOGGING_LEVEL": "DEBUG"},
        },
        headers=auth,
    )
    assert r.status_code == 201, r.text


def _status(db_path: Path, model_id: str = "m1") -> str:
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT status FROM models WHERE id = ?", (model_id,)).fetchone()[0]


def _sup_settings(tmp_path: Path) -> Any:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "hf-token").write_text("hf_xxx")
    return SimpleNamespace(
        load_max_s=7200.0,
        engine_driver="local",
        data_dir=str(tmp_path),
        hf_token_path=str(tmp_path / "hf-token"),
        hf_cache_dir=str(tmp_path / "hf"),
    )


async def test_stored_row_with_logging_flag_is_refused_at_load(
    memory_only, client, auth, tmp_data_dir, lmw, tmp_path, monkeypatch
):
    db = tmp_data_dir / "vllm-warden.db"
    _insert_row(db, backend="llamacpp", extra_args=["--verbose"])
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 422, r.text
    assert r.json()["detail"] == _args("extra_args", "--verbose")
    assert not any(p.endswith(("/claim", "/load")) for p in lmw.paths()), lmw.paths()
    assert lmw.claims == {}
    assert _status(db) == "pulled"

    # The supervisor refuses it too, before any claim.
    sup, fake = make_supervisor(_sup_settings(tmp_path / "sup"), monkeypatch)
    row = Row("m1", [0])
    row.backend = "llamacpp"  # type: ignore[attr-defined]
    row.extra_args = ["--verbose"]  # type: ignore[attr-defined]
    try:
        with pytest.raises(ValueError) as exc:
            await LmwSupervisor.load(sup, row, port=10001)
        assert str(exc.value) == _args("extra_args", "--verbose")
        assert fake.requests == []
        assert sup._driver.spawned == []
    finally:
        await stop_watchers()


def test_unpinned_custom_vllm_image_is_refused_at_load(
    memory_only, client, auth, tmp_data_dir, lmw
):
    db = tmp_data_dir / "vllm-warden.db"
    _insert_row(db, engine_image="registry.example/vllm:custom")
    r = client.post("/api/models/m1/load", headers=auth)
    assert r.status_code == 422, r.text
    assert r.json()["detail"] == VLLM_VERSION_REQUIRED
    assert not any(p.endswith(("/claim", "/load")) for p in lmw.paths()), lmw.paths()
    assert _status(db) == "pulled"


def test_effective_argv_answers_422_for_an_unpinned_custom_image(
    memory_only, client, auth, tmp_data_dir
):
    _insert_row(tmp_data_dir / "vllm-warden.db", engine_image="registry.example/vllm:custom")
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 422, r.text
    assert r.json()["detail"] == VLLM_VERSION_REQUIRED


def test_effective_argv_under_stored_previews_an_unpinned_custom_image(client, auth, tmp_data_dir):
    _insert_row(tmp_data_dir / "vllm-warden.db", engine_image="registry.example/vllm:custom")
    r = client.get("/api/models/m1/effective-argv", headers=auth)
    assert r.status_code == 200, r.text
