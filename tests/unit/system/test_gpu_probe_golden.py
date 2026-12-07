"""The GPU probe and system facts still answer what the golden vectors say.

``tests/fixtures/gpu_probe/`` holds fixed inputs (``cases/``) and the outputs
recorded from this Python implementation (``expected/``). The Rust port in
``lmw`` is held to the same files, so a Python change that moves an answer
must regenerate them (``python tests/fixtures/gpu_probe/generate.py``) and the
Rust side must follow in the same MR.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_GENERATE = Path(__file__).resolve().parents[2] / "fixtures" / "gpu_probe" / "generate.py"
_spec = importlib.util.spec_from_file_location("gpu_probe_generate", _GENERATE)
assert _spec is not None and _spec.loader is not None
generate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate)


@pytest.fixture(autouse=True)
def _hermetic_nvidia_smi() -> None:
    """Overrides tests/conftest.py's fixture of the same name, which replaces
    ``gpu._run_nvidia_smi`` with an always-absent stub: here the real function
    runs against the generator's fake subprocess, which is the point."""


@pytest.fixture(autouse=True)
def _hermetic_nvml() -> None:
    """Overrides tests/conftest.py's fixture of the same name; the generator
    resets the NVML probe itself and installs each case's fake extension."""


@pytest.mark.parametrize("name", generate.case_names())
def test_golden_vectors_match_python(name: str) -> None:
    expected = (generate.EXPECTED / f"{name}.json").read_text()
    # Compared as values, so a formatting-only difference is not a failure.
    assert json.loads(generate.render(name)) == json.loads(expected)
    assert generate.render(name) == expected


def test_every_expected_file_has_a_case() -> None:
    assert sorted(p.stem for p in generate.EXPECTED.glob("*.json")) == generate.case_names()


def test_check_mode_passes() -> None:
    assert generate.main(["--check"]) == 0
