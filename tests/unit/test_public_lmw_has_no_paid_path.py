"""Guard: the public ``lmw`` crate never reaches into the paid trees.

``ee/`` and ``site/`` are stripped from the community snapshot. A Cargo path
dependency or a ``include_*!`` / ``#[path]`` that points at them would build on
the full tree and fail (or worse, silently pull paid code) on the public one.
This test reads ``lmw/Cargo.toml`` and ``lmw/src/**/*.rs`` and reports any
path that leaves the crate for ``ee/`` or ``site/``.
"""

from __future__ import annotations

import re
from pathlib import Path

LMW = Path(__file__).resolve().parents[2] / "lmw"

# "ee/" or "site/" as a path segment: at the start of a quoted string or after
# a "/" ("../ee/paidcrate", "../../site/x"). A word that merely ends in ee
# ("agree/") does not match.
PAID_PATH = re.compile(r"""(?:^|[\s"'=(]|/)(?:ee|site)/""")


def paid_path_hits(crate: Path) -> list[str]:
    files = [crate / "Cargo.toml", *sorted((crate / "src").rglob("*.rs"))]
    hits: list[str] = []
    for f in files:
        if not f.is_file():
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if PAID_PATH.search(line):
                hits.append(f"{f.relative_to(crate)}:{n}: {line.strip()}")
    return hits


def test_public_lmw_has_no_paid_path(tmp_path: Path) -> None:
    # The scan sees a planted path dependency.
    crate = tmp_path / "lmw"
    (crate / "src").mkdir(parents=True)
    (crate / "Cargo.toml").write_text('[dependencies]\npaidcrate = { path = "../ee/paidcrate" }\n')
    (crate / "src" / "lib.rs").write_text('const A: &str = include_str!("../../site/x.txt");\n')
    planted = paid_path_hits(crate)
    assert len(planted) == 2, planted

    # The real tree has none.
    assert paid_path_hits(LMW) == []
