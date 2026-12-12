"""The data-plane harness end to end: one golden case played and compared."""

from __future__ import annotations

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import compare, load_case
from tests.contract.v1.harness import DataPlane, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

#: The one case this module plays; test_chat_stream.py imports it and leaves it to this test.
CASE = "chat_stream_basic"


def test_chat_stream_basic(dp: DataPlane) -> None:
    case = CASE
    diffs = compare(case, normalise(recorded_case(dp, case), load_case(case)))
    assert diffs == [], "\n".join(diffs)
