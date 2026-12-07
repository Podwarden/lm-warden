"""The sentinel `lmw` writes must be the one the Python reader recognises."""

import shutil
import subprocess
from pathlib import Path

import pytest

from app.runtime.engine.run_marker import is_run_sentinel, tail_since_last_run

_MANIFEST = Path(__file__).resolve().parents[4] / "lmw" / "Cargo.toml"


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo is not installed")
def test_rust_sentinel_is_recognised():
    out = subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "-q",
            "--manifest-path",
            str(_MANIFEST),
            "print_sentinel_for_parity",
            "--",
            "--nocapture",
            "--ignored",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    lines = [ln for ln in out.splitlines() if ln.startswith("===== vllm-warden run ")]
    assert len(lines) == 1
    line = lines[0]
    assert is_run_sentinel(line)
    text = f"old\n{line}\nnew1\nnew2\n"
    assert tail_since_last_run(text, max_lines=10) == "new1\nnew2"
