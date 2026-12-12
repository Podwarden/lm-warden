"""``extra_env`` keys that are refused even when a backend's allowlist admits them.

A per-model ``extra_env`` may tune the engine. It may not name a plugin, a path, a
directory or a configuration file for the engine to load, nor turn on the engine's
development switches. These names are refused ahead of the prefix allowlist, at
launch (``filter_extra_env``) and before a load claims anything (``LmwSupervisor.load``).
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from app.runtime.backends.vllm.env import (
    ALLOWED_ENV_EXACT,
    HARD_LOCKED_ENV_KEYS,
    LMW_KV_TUNING_ENV,
    extra_env_refusal,
    filter_extra_env,
    is_denied_env_key,
)
from app.runtime.lmw_supervisor import LmwSupervisor
from tests.unit.runtime.lmw_sup import Row, make_supervisor, stop_watchers

REPO = Path(__file__).resolve().parents[3]

#: Each would pass the vLLM prefix allowlist (VLLM_, TRITON_, NCCL_, ...) on its own.
DENIED = [
    "NCCL_NET_PLUGIN",
    "NCCL_TUNER_PLUGIN",
    "NCCL_PROFILER_PLUGIN",
    "TRITON_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "VLLM_LOGGING_CONFIG_PATH",
    "VLLM_CONFIG_ROOT",
    "NCCL_TOPO_FILE_PATH",
    "VLLM_SERVER_DEV_MODE",
    "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    "VLLM_PLUGINS",
    "VLLM_ALLOW_INSECURE_SERIALIZATION",
    "NCCL_DEBUG_FILE",
    "TORCH_HOME",
    "TRITON_HOME",
    "VLLM_CACHE_ROOT",
    # Takes only 0 or 1, but the CONFIG rule has no exceptions (see env.py).
    "VLLM_CONFIGURE_LOGGING",
]

#: Keys that are not a plain environment variable name: each could carry its own ``=``
#: or line break into the engine's ``KEY=value`` environment.
BAD_NAMES = ["VLLM_PLUGINS=a,", "A\nB", "A\x00B", "9LIVES", "", "NCCL_DÉBUG"]

#: Ordinary tuning keys that stay allowed.
ALLOWED = [
    "NCCL_DEBUG",
    "NCCL_P2P_DISABLE",
    "VLLM_LOGGING_LEVEL",
    "VLLM_USE_V1",
    "PYTORCH_CUDA_ALLOC_CONF",
    "OMP_NUM_THREADS",
    "TRITON_PRINT_AUTOTUNING",
]


@pytest.mark.parametrize("key", DENIED)
def test_a_denied_key_is_denied_although_its_prefix_is_allowed(key):
    assert is_denied_env_key(key)
    with pytest.raises(ValueError, match=f"'{key}'"):
        filter_extra_env({key: "x"})


@pytest.mark.parametrize("key", DENIED)
def test_a_denied_key_is_denied_in_any_case(key):
    assert is_denied_env_key(key.lower())


@pytest.mark.parametrize("key", ALLOWED)
def test_an_ordinary_key_still_passes(key):
    assert not is_denied_env_key(key)
    assert extra_env_refusal({key: "1"}) is None
    assert filter_extra_env({key: "1"}) == {key: "1"}


@pytest.mark.parametrize("key", BAD_NAMES)
def test_a_key_that_is_not_an_env_name_is_refused_and_named_escaped(key):
    why = extra_env_refusal({"NCCL_DEBUG": "INFO", key: "x"})
    assert why is not None and repr(key) in why
    with pytest.raises(ValueError) as exc:
        filter_extra_env({key: "x"})
    assert repr(key) in str(exc.value)


def test_a_value_with_a_nul_is_refused():
    why = extra_env_refusal({"NCCL_DEBUG": "IN\x00FO"})
    assert why is not None and "'NCCL_DEBUG'" in why and "NUL" in why
    with pytest.raises(ValueError, match="NUL"):
        filter_extra_env({"NCCL_DEBUG": "IN\x00FO"})


def test_the_denial_names_the_key_and_says_why():
    why = extra_env_refusal({"NCCL_DEBUG": "INFO", "NCCL_NET_PLUGIN": "x"})
    assert why is not None
    assert "'NCCL_NET_PLUGIN'" in why
    assert "remove it" in why


def test_a_hard_locked_key_is_refused_too():
    why = extra_env_refusal({"LD_PRELOAD": "/x.so"})
    assert why is not None and "'LD_PRELOAD'" in why and "hard-locked" in why


def test_no_allowlisted_exact_key_is_denied():
    """The deny rule wins over the allowlist; no key the allowlists name exactly is
    caught by it (the built-in lists and the bundled engine modules' manifests)."""
    exact = set(ALLOWED_ENV_EXACT) | set(LMW_KV_TUNING_ENV)
    for manifest in sorted((REPO / "modules" / "bundled").glob("*/engine.toml")):
        caps = tomllib.loads(manifest.read_text()).get("capabilities", {})
        exact |= set(caps.get("env_exact", []))
    assert exact
    assert sorted(k for k in exact if is_denied_env_key(k)) == []
    assert not (exact & HARD_LOCKED_ENV_KEYS)


def test_the_config_rule_has_no_exceptions():
    from app.runtime.backends.vllm.env import DENIED_ENV_SUBSTRING_EXCEPTIONS

    assert DENIED_ENV_SUBSTRING_EXCEPTIONS == frozenset()


def test_no_shipped_template_carries_a_denied_key():
    from app.templates.registry import list_builtin_templates

    templates = list_builtin_templates()
    assert templates
    for t in templates:
        assert extra_env_refusal(t.extra_env) is None, t.id


# ---- the load refuses before anything is claimed ----------------------------


def _settings(tmp_path: Path) -> Any:
    (tmp_path / "hf-token").write_text("hf_xxx")
    return SimpleNamespace(
        load_max_s=7200.0,
        engine_driver="local",
        data_dir=str(tmp_path),
        hf_token_path=str(tmp_path / "hf-token"),
        hf_cache_dir=str(tmp_path / "hf"),
    )


@pytest.mark.parametrize(
    "key",
    [
        "NCCL_NET_PLUGIN",
        "VLLM_PLUGINS",
        "VLLM_ALLOW_INSECURE_SERIALIZATION",
        "VLLM_CACHE_ROOT",
        *BAD_NAMES,
    ],
)
async def test_a_stored_denied_key_is_refused_before_the_load_claims(tmp_path, monkeypatch, key):
    sup, fake = make_supervisor(_settings(tmp_path), monkeypatch)
    row = Row("m1", [0])
    row.extra_env = {"NCCL_DEBUG": "INFO", key: "1"}
    try:
        with pytest.raises(ValueError) as exc:
            await LmwSupervisor.load(sup, row, port=10001)
        assert repr(key) in str(exc.value)
        # Nothing reached lmw: no load (which takes the GPU claim), no admission.
        assert fake.requests == []
        assert sup._driver.spawned == []
    finally:
        await stop_watchers()


async def test_an_allowed_key_still_loads(tmp_path, monkeypatch):
    sup, fake = make_supervisor(_settings(tmp_path), monkeypatch)
    row = Row("m1", [0])
    row.extra_env = {"NCCL_DEBUG": "INFO"}
    try:
        await sup.load(row, port=10001)
        [body] = fake.bodies("models/m1/load")
        assert body["spawn"]["env"]["NCCL_DEBUG"] == "INFO"
    finally:
        await stop_watchers()
