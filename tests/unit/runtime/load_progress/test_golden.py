"""The load-progress golden vectors still match the Python they came from.

``tests/fixtures/load_progress/expected/`` is what the Rust port (lmw
``engine/load``) is proven equal to. If the Python load-progress or diagnosis
code changes, those files must be regenerated in the same change, so the Rust
side is told about the behaviour change instead of silently drifting.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
GENERATOR = REPO / "tests" / "fixtures" / "load_progress" / "generate.py"


def test_golden_vectors_match_the_python() -> None:
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(GENERATOR), "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        "tests/fixtures/load_progress/expected/ is out of date with the Python "
        "load-progress / diagnosis code. Regenerate it from the repo root with "
        "`python tests/fixtures/load_progress/generate.py` (in the repo's test "
        "image), review the diff, and update the Rust port to match.\n"
        f"--- generator stdout ---\n{proc.stdout}\n--- generator stderr ---\n{proc.stderr}"
    )
