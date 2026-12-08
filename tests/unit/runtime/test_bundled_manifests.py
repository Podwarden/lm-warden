"""The bundled engine manifests declare exactly what the Python backends advertise.

A capability added to Python only makes these tests fail.
"""

from __future__ import annotations

import dataclasses
import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from app.models.model_id_flags import _SHORT_ALIASES, MODEL_ID_FLAGS
from app.runtime.backends.llamacpp import LlamaCppBackend
from app.runtime.backends.mlx import MlxBackend
from app.runtime.backends.vllm import VllmBackend

ROOT = Path(__file__).resolve().parents[3] / "modules"

BACKENDS: dict[str, Any] = {
    "vllm": VllmBackend,
    "llamacpp": LlamaCppBackend,
    "mlx": MlxBackend,
}

# Where each engine runs: (accelerator, arch) targets.
TARGETS = {
    "vllm": [("nvidia", "x86_64")],
    "llamacpp": [("nvidia", "x86_64"), ("apple", "aarch64")],
    "mlx": [("apple", "aarch64")],
}
ENGINES = sorted(TARGETS)

BEHAVIOURS = {
    "vllm": {
        "kv_store_connector",
        "image_channels",
        "reasoning_budget:vllm",
        "session_replay:vllm",
        "vllm_diagnose",
    },
    "llamacpp": {
        "slot_cache",
        "reasoning_budget:llamacpp",
        "session_replay:llamacpp",
        "llamacpp_diagnose",
    },
    "mlx": {"session_replay:mlx", "mlx_diagnose"},
}
METRICS = {"vllm": "vllm_prometheus", "llamacpp": "llamacpp_prometheus", "mlx": "none"}


def load(engine: str) -> dict[str, Any]:
    with (ROOT / "bundled" / engine / "engine.toml").open("rb") as f:
        return tomllib.load(f)


def expected_capabilities(engine: str) -> dict[str, Any]:
    """The Python capabilities as TOML holds them: sets as sorted lists, no nulls."""
    out: dict[str, Any] = {}
    for key, value in dataclasses.asdict(BACKENDS[engine]().capabilities).items():
        if value is None:
            continue  # TOML has no null; the manifest leaves the key out
        if isinstance(value, frozenset | set | tuple | list):
            value = sorted(value)
        out[key] = value
    return out


@pytest.mark.parametrize("engine", ENGINES)
def test_manifest_capabilities_match_python(engine: str) -> None:
    manifest = load(engine)
    caps = {
        k: (sorted(v) if isinstance(v, list) else v) for k, v in manifest["capabilities"].items()
    }
    assert caps == expected_capabilities(engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_manifest_identity_compat_and_launch(engine: str) -> None:
    manifest = load(engine)
    assert manifest["format_version"] == 1
    module = manifest["module"]
    assert module["id"] == engine == BACKENDS[engine]().capabilities.name
    assert re.fullmatch(r"[a-z][a-z0-9]*(-[a-z0-9]+)*", module["id"])
    assert module["display_name"] == BACKENDS[engine]().capabilities.display_name
    # The manifest's own revision. The engine's version is whatever the image ships, so the
    # optional upstream fields stay out.
    assert module["version"] == "1.0.0"
    assert "upstream_version" not in module and "upstream_source" not in module
    assert manifest["compat"] == {
        "targets": [{"accelerator": a, "arch": r} for a, r in TARGETS[engine]]
    }
    assert manifest["launch"] == {"behaviour": f"{engine}_launch"}
    assert manifest["settings"] == []
    assert manifest["metrics"] == {"dialect": METRICS[engine]}


@pytest.mark.parametrize("engine", ENGINES)
def test_manifest_behaviours_match_python(engine: str) -> None:
    behaviours = load(engine)["behaviours"]
    flags = MODEL_ID_FLAGS[engine] | _SHORT_ALIASES[engine]
    expected = BEHAVIOURS[engine] | {f"model_id_flag:{f}" for f in flags}
    assert len(behaviours) == len(set(behaviours))
    assert set(behaviours) == expected


def test_every_engine_has_a_manifest() -> None:
    found = sorted(p.parent.name for p in (ROOT / "bundled").glob("*/engine.toml"))
    assert found == sorted(BACKENDS)
