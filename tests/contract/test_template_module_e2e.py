"""A template engine module, end to end (lmw target only).

An engine module installed under the data root (``<data>/modules/fake-template/engine.toml``,
tests/fixtures/modules/fake-template) whose program, ``bin/vllm`` inside the module dir, is the
fake engine behind its shim. With
``VW_MODULES_ALLOW_UNSIGNED=1`` lmw offers it, a model on it is created with
``engine_settings``, loaded through the plan lmw renders, and served through the front door.
Without the flag lmw refuses the module and the app says so.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import (
    REPO,
    EngineServer,
    contract_target,
    start_engine_server,
)
from tests.contract.fake_engine_shim import set_knobs, write_shim
from tests.contract.test_engine_spawn import Engines, FakeModel, _fake_snapshot, _wait

MODULE_ID = "fake-template"
FIXTURE = REPO / "tests" / "fixtures" / "modules" / MODULE_ID / "engine.toml"
TIMEOUT_S = 60.0


def _install(es_data_dir: Path) -> tuple[Path, Path]:
    """The fixture as an unsigned module under the data root, with the shim as its program
    inside the module dir (a program outside it is refused). Returns the shim's path and its
    knob file."""
    modules = es_data_dir / "modules"
    shim, knobs = write_shim(modules, MODULE_ID)
    assert shim == modules / MODULE_ID / "bin" / "vllm"
    (modules / MODULE_ID / "engine.toml").write_text(FIXTURE.read_text())
    return shim, knobs


@pytest.fixture
def module_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Callable[..., tuple[EngineServer, Path, Path]]]:
    """``module_server(**extra_env)``: a fresh engine server on lmw whose data root holds
    the fake template module; also the shim's path and its knob file."""
    if contract_target() != "lmw":
        pytest.skip("lmw target only")
    with ExitStack() as stack:

        def start(**extra_env: str) -> tuple[EngineServer, Path, Path]:
            # The data dir is chosen by start_server; lmw scans <data>/modules at boot,
            # so the module must be there before lmw starts. Hence VW_DATA_DIR is ours.
            data_dir = tmp_path_factory.mktemp("moddata").resolve()
            shim, knobs = _install(data_dir)
            es = stack.enter_context(
                start_engine_server(
                    "lmw", tmp_path_factory, {"VW_DATA_DIR": str(data_dir), **extra_env}
                )
            )
            return es, shim, knobs

        yield start


def test_template_module_loads_and_serves(
    module_server: Callable[..., tuple[EngineServer, Path, Path]],
    tmp_path: Path,
) -> None:
    es, _shim, knobs = module_server(VW_MODULES_ALLOW_UNSIGNED="1")
    env_dump = tmp_path / "env.json"
    set_knobs(knobs, env_dump=str(env_dump))
    engines = Engines(es)
    base = es.server.base_url

    name = f"fake-{secrets.token_hex(5)}"
    repo = f"contract/{name}"
    _fake_snapshot(es.hf_cache, repo)
    r = httpx.post(
        f"{base}/api/models",
        headers=es.headers,
        timeout=TIMEOUT_S,
        json={
            "served_model_name": name,
            "hf_repo": repo,
            "gpu_indices": [0],
            "backend": MODULE_ID,
            "engine_settings": {"slots": 4},
        },
    )
    assert r.status_code == 201, (r.status_code, r.text)
    m = FakeModel(r.json()["id"], name, None, None)
    engines.models.append(m)
    assert engines.row(m)["engine_settings"] == {"slots": 4}
    try:
        r = httpx.post(
            f"{base}/api/models/{m.id}/pull",
            headers=es.headers,
            params={"force": "true"},
            timeout=TIMEOUT_S,
        )
        assert r.status_code == 202, (r.status_code, r.text)
        engines.wait_status(m, "pulled")
        engines.load(m)

        dump = json.loads(_wait(lambda: env_dump.exists() and env_dump.read_text(), "env dump", 10))
        argv = [
            a.decode() for a in Path(f"/proc/{dump['pid']}/cmdline").read_bytes().split(b"\0") if a
        ]
        assert argv[argv.index("--slots") + 1] == "4", argv
        assert "--slots 4" in " ".join(argv), argv
        # GPU isolation and the base env, set by lmw after the manifest's env.
        env = dump["env"]
        gpus = engines.row(m)["gpu_indices"]
        assert env["CUDA_VISIBLE_DEVICES"] == ",".join(str(g) for g in gpus), env
        assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", env
        assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin", env
        assert env["HF_HUB_CACHE"], env

        r = httpx.post(f"{base}/api/tokens", headers=es.headers, json={"name": "e2e"}, timeout=30.0)
        assert r.status_code == 201, (r.status_code, r.text)
        key = {"Authorization": f"Bearer {r.json()['plaintext']}"}
        r = httpx.post(
            f"{base}/v1/chat/completions",
            headers=key,
            timeout=TIMEOUT_S,
            json={"model": name, "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r.status_code == 200, (r.status_code, r.text)

        engines.unload(m)
        engines.wait_status(m, "pulled")
    finally:
        engines.cleanup()


def test_template_module_refused_without_allow_unsigned(
    module_server: Callable[..., tuple[EngineServer, Path, Path]],
) -> None:
    es, _shim, _knobs = module_server()
    base = es.server.base_url
    r = httpx.post(
        f"{base}/api/models",
        headers=es.headers,
        timeout=TIMEOUT_S,
        json={
            "served_model_name": "fake-unsigned",
            "hf_repo": "contract/fake-unsigned",
            "gpu_indices": [0],
            "backend": MODULE_ID,
            "engine_settings": {"slots": 4},
        },
    )
    assert r.status_code == 422, (r.status_code, r.text)
    assert f"unknown engine '{MODULE_ID}'" in r.text

    r = httpx.get(f"{base}/api/system/backends", headers=es.headers, timeout=TIMEOUT_S)
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    (bad,) = [i for i in body["invalid_modules"] if i["id"] == MODULE_ID]
    assert bad["code"] == "unsigned"
    assert bad["reason"] == "unsigned modules need VW_MODULES_ALLOW_UNSIGNED=1"
    assert MODULE_ID not in [b["name"] for b in body["backends"]]
