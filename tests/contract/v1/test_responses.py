"""/v1/responses (the OpenAI Responses shape), pinned against today's Python.

The route (``app/proxy/routes_responses.py:121-220``) translates the Responses body into a chat
body (``responses_translate.py:382-459``; a stream asks for ``include_usage`` and
``continuous_usage_stats``, ``441``), runs it through the chat ``_forward`` and translates the
answer back: a ``response`` object (``622-639``) or the Responses event sequence
(``ResponsesStreamTranslator``) with ``sse_headers()``. An engine error on a stream becomes one
JSON body (``routes_responses.py:185-191``), and every refusal answers in the OpenAI envelope
(``65-78``, ``responses_translate.py:940-945``), including a body that is not a JSON object
(``110-112``). The ``resp_``/``msg_``/``rs_``/``fc_``/``call_`` ids and ``created_at`` are
Python's (``467-468``, ``631``, ``664``) and are normalised.
"""

from __future__ import annotations

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import DataPlane, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]


@pytest.mark.parametrize("case", case_names("responses_"))
def test_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    assert not spec.models, f"{case} needs extra models {spec.models}; this test loads none"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)
