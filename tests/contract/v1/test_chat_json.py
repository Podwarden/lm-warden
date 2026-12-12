"""/v1/chat/completions without a client stream, pinned against today's Python.

The ``chat_`` cases that are not ``chat_stream_`` ones: the non-stream pass-through
(``routes.py:4225-4234``), the tokenizer fallback when the engine's usage is null or missing
(``4067-4100``), engine 4xx/5xx bodies passed through verbatim (``4169-4195``), the alias rewrite of a
non-ASCII body (``2543-2545``: ``json.dumps`` defaults), a reasoning budget that forces the engine
to stream and re-aggregates the reply (``2051-2058``, ``3875-4052``), and the one retry of a send
that fails before a head (``3328-3357``).
"""

from __future__ import annotations

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import DataPlane, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

CASES = [c for c in case_names("chat_") if not c.startswith("chat_stream_")]


@pytest.mark.parametrize("case", CASES)
def test_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)
