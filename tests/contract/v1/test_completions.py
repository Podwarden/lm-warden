"""/v1/completions (the legacy path), pinned against today's Python.

The route (``routes.py:4271-4286``) forwards like chat; a stream's text frames carry
``choices[0].text`` (``_parse_sse_text``), and a non-stream reply passes through verbatim.
"""

from __future__ import annotations

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import DataPlane, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]


@pytest.mark.parametrize("case", case_names("completions"))
def test_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)
