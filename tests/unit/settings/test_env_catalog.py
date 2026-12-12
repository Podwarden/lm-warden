"""The environment-settings catalogue: every LMW_KV_* connector knob and every VW_* container
variable described once, with its type, bounds, when it applies and whether it may be edited."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.runtime.backends.vllm.env import LMW_KV_TUNING_ENV
from app.settings import env_catalog as ec

REPO = Path(__file__).resolve().parents[3]


def test_every_connector_knob_the_engine_accepts_is_in_the_catalogue() -> None:
    kv = {s.name for s in ec.CATALOGUE if s.group == ec.GROUP_KV}
    assert kv == set(LMW_KV_TUNING_ENV)
    assert all(s.applies == ec.APPLIES_MODEL_LOAD and s.editable for s in ec.kv_settings())


def test_every_variable_in_env_example_is_in_the_catalogue() -> None:
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    names = set(re.findall(r"^(?:# )?([A-Z_][A-Z0-9_]*)=", text, re.M)) - {"COMPOSE_PROJECT_NAME"}
    assert names <= ec.BY_NAME.keys(), sorted(names - ec.BY_NAME.keys())


def test_every_variable_config_reads_is_in_the_catalogue() -> None:
    text = (REPO / "app" / "config.py").read_text(encoding="utf-8")
    names = set(re.findall(r'"((?:VW|LM)_[A-Z0-9_]*[A-Z0-9])"', text))
    names -= {"VW_GODMODE"}  # the removed prefix the config only warns about
    assert names <= ec.BY_NAME.keys(), sorted(names - ec.BY_NAME.keys())


def test_secrets_paths_and_security_boundaries_are_never_editable() -> None:
    for name in (
        "VW_COOKIE_SECRET",
        "VW_JWT_SECRET",
        "LM_SETUP_CODE",
        "LM_SETUP_CODE_WHERE",
        "LM_BOOTSTRAP_ADMIN_PASSWORD",
        "VW_DATA_DIR",
        "VW_HF_CACHE_DIR",
        "VW_KV_DIR",
        "VW_TRUSTED_PROXIES",
        "VW_FRONTEND_ORIGIN",
        "VW_CONTENT_LOG_ENABLED",
        "VW_CONTENT_LOG_TOKENS",
        "HF_HUB_OFFLINE",
    ):
        s = ec.BY_NAME[name]
        assert not s.editable and s.locked_reason, name
    for name in (
        "VW_COOKIE_SECRET",
        "VW_JWT_SECRET",
        "LM_SETUP_CODE",
        "LM_BOOTSTRAP_ADMIN_PASSWORD",
    ):
        assert ec.BY_NAME[name].secret


def test_variables_with_their_own_setting_point_at_it() -> None:
    assert ec.BY_NAME["VW_PROMPT_LENS_ENABLED"].managed_by == "prompt_lens_enabled"
    assert ec.BY_NAME["VW_WATCHDOG_INTERVAL_S"].managed_by == "watchdog_interval_s"
    assert not ec.BY_NAME["VW_PROMPT_LENS_ENABLED"].editable


@pytest.mark.parametrize(
    ("name", "raw", "want"),
    [
        ("LMW_KV_WINDOW_CHUNK_TOKENS", "256", "256"),
        ("LMW_KV_WINDOW_CHUNK_TOKENS", 1024, "1024"),
        ("LMW_KV_PREFETCH", False, "0"),
        ("LMW_KV_PREFETCH", "true", "1"),
        ("LMW_KV_LOAD_POLICY", "Always", "always"),
        ("LMW_KV_LOOKUP_TIMEOUT_S", "0.5", "0.5"),
        ("VW_REQUEST_MAX_WALL_S", 600, "600"),
        ("VW_RUNAWAY_MODE", "log", "log"),
        ("VW_GPU_PROBE", "nvidia-smi", "nvidia-smi"),
        ("VW_REMOTE_MEDIA_ALLOWED_DOMAINS", " a.example , b.example ", "a.example,b.example"),
    ],
)
def test_values_are_normalised_to_the_string_the_process_reads(name, raw, want) -> None:
    assert ec.coerce(ec.BY_NAME[name], raw) == want


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("LMW_KV_WINDOW_CHUNK_TOKENS", "-1"),
        ("LMW_KV_WINDOW_CHUNK_TOKENS", "abc"),
        ("LMW_KV_LOAD_POLICY", "sometimes"),
        ("LMW_KV_PREFETCH", "maybe"),
        ("VW_REQUEST_MAX_WALL_S", "-5"),
        ("VW_RUNAWAY_MODE", "kill"),
        ("VW_MAX_REQUEST_BODY_MB", "0"),
    ],
)
def test_values_out_of_range_or_type_are_refused(name, raw) -> None:
    with pytest.raises(ValueError):
        ec.coerce(ec.BY_NAME[name], raw)


def test_a_locked_variable_is_refused_whatever_the_value() -> None:
    with pytest.raises(ValueError, match="cannot be changed"):
        ec.coerce(ec.BY_NAME["VW_COOKIE_SECRET"], "x" * 40)


def test_storage_keys_round_trip() -> None:
    assert ec.storage_key("LMW_KV_PREFETCH") == "env:LMW_KV_PREFETCH"
    assert ec.name_of("env:LMW_KV_PREFETCH") == "LMW_KV_PREFETCH"
    assert ec.name_of("kv_store_ram_gib") is None


def test_the_public_compliance_summary_path_is_an_install_setting() -> None:
    # The file it names is served to anyone (issue #376): only the installation may choose it.
    s = ec.BY_NAME["LM_COMPLIANCE_SUMMARY_PATH"]
    assert s.group == ec.GROUP_INSTALL
    assert not s.editable and s.locked_reason == ec._LOCK_INSTALL
    assert s.default == "/usr/share/doc/lm-warden-os/compliance/public/summary.json"
    assert not s.secret


def test_setup_code_where_sits_next_to_the_setup_code() -> None:
    names = [s.name for s in ec.CATALOGUE]
    where = ec.BY_NAME["LM_SETUP_CODE_WHERE"]
    assert where.group == ec.GROUP_INSTALL
    assert not where.editable and not where.secret
    assert names.index("LM_SETUP_CODE_WHERE") == names.index("LM_SETUP_CODE") + 1
