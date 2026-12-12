"""/v1/messages (the Anthropic shape), pinned against today's Python.

The route (``app/proxy/routes_messages.py:141-252``) translates the Anthropic body into a chat
body (``messages_translate.py:237-340``; a stream asks the engine for ``include_usage`` and
``continuous_usage_stats``, ``315``), runs it through the chat ``_forward``, and translates the
answer back: a JSON ``message`` (``448-481``) or the Anthropic event sequence
(``AnthropicStreamTranslator``, ``488-682``) with ``sse_headers()`` (``app/utils/sse.py:16``). An
engine error on a stream becomes one JSON body (``routes_messages.py:203-209``), and every
refusal answers in the Anthropic envelope (``82-95``, ``messages_translate.py:701-704``). The key
may come as ``x-api-key`` on these routes (``app/proxy/auth.py:85-90``).
"""

from __future__ import annotations

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import DataPlane, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]


@pytest.mark.parametrize("case", case_names("messages_"))
def test_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    assert not spec.models, f"{case} needs extra models {spec.models}; this test loads none"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)
