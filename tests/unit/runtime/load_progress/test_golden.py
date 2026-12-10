"""The diagnosis golden vectors still match the Python they came from.

``tests/fixtures/load_progress/expected/`` is what the Rust port (lmw
``engine/load``) is proven equal to. The diagnosis section (``expected/diagnose/``
and ``expected/tail/``) is still generated from the Python diagnosis code, which
stays Python until slice 3: if that code changes, those files must be
regenerated in the same change, so the Rust side is told about the behaviour
change instead of silently drifting. The other sections were recorded from the
deleted Python load runner and are fixed inputs (``load_progress_golden.rs``).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
GENERATOR = REPO / "tests" / "fixtures" / "load_progress" / "generate.py"


def test_diagnosis_vectors_match_the_python() -> None:
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(GENERATOR), "--check"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, (
        "tests/fixtures/load_progress/expected/{diagnose,tail}/ is out of date with "
        "the Python diagnosis code. Regenerate it from the repo root with "
        "`python tests/fixtures/load_progress/generate.py` (in the repo's test "
        "image), review the diff, and update the Rust port to match.\n"
        f"--- generator stdout ---\n{proc.stdout}\n--- generator stderr ---\n{proc.stderr}"
    )
