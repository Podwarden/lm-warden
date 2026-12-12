"""Prompt Lens whole sections, as the key holder reads them right after the request.

The hub feeds every published event into the in-memory section store
(``app/proxy/prompt_lens.py:298-301``, ``app/proxy/prompt_lens_sections.py``), and
``request_start`` hands it the wide prompt capture (``app/proxy/routes.py:2227-2232``). The key
holder reads one section with ``GET /api/me/prompt-lens/requests/{req_id}/section/{kind}``
(``app/tokens/routes_me_prompt_lens.py:231-256``: ``section_body(key_holder=True)``, so ``seq``
is null and the key id is never in it). Each ``lens_sections`` case records every kind's answer
in ``sections.json`` right after its ``request_end`` (``harness._record_lens``), well inside
the store's 600 s TTL.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import SECTION_KINDS, DataPlane, Recorded, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

CASES = [c for c in case_names("lens_") if load_case(c).lens_sections]
#: Delta channel -> the section it fills (prompt_lens_sections.py ``_TEXT_KINDS``, and
#: ``tool_call`` deltas fill ``tool_calls``).
CHANNEL_KIND = {"reasoning": "thinking", "content": "reply", "tool_call": "tool_calls"}


def test_the_stream_case_records_sections() -> None:
    assert "lens_chat_stream" in CASES, CASES


def _listed(rec: Recorded) -> set[str]:
    """The kinds the holder's capture lists: ``prompt`` (every request_start has one),
    ``tool_results`` when the prompt holds a tool message, and each delta channel's kind."""
    holder = [line["event"] for line in rec.lens if line["view"] == "holder"]
    kinds = {"prompt"}
    for e in holder:
        if e.get("type") == "delta" and e.get("text") is not None:
            kinds.add(CHANNEL_KIND[e["channel"]])
        if e.get("type") == "request_start":
            msgs = (e.get("prompt_parts") or {}).get("messages") or []
            if any(m.get("role") in ("tool", "function") for m in msgs):
                kinds.add("tool_results")
    return kinds


@pytest.mark.parametrize("case", CASES)
def test_sections_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    diffs = compare(case, normalise(recorded_case(dp, case), spec), only={"sections.json"})
    assert diffs == [], "\n".join(diffs)


@pytest.mark.parametrize("case", CASES)
def test_listed_sections_hold_the_capture(dp: DataPlane, case: str) -> None:
    """Every kind is answered (200, an empty section when the request had none); each kind
    the capture lists is non-empty and is exactly what the stream carried."""
    rec = recorded_case(dp, case)
    assert rec.sections is not None
    assert sorted(rec.sections) == sorted(SECTION_KINDS)
    for kind, reply in rec.sections.items():
        assert reply["status"] == 200, (case, kind, reply)
        body: dict[str, Any] = reply["body"]
        assert body["kind"] == kind and body["seq"] is None and "token_id" not in body, body
    holder = [line["event"] for line in rec.lens if line["view"] == "holder"]
    for kind in _listed(rec):
        body = rec.sections[kind]["body"]
        if kind in ("thinking", "reply"):
            channel = {"thinking": "reasoning", "reply": "content"}[kind]
            text = "".join(
                e["text"] for e in holder if e.get("type") == "delta" and e["channel"] == channel
            )
            assert body["text"] == text and text, (case, kind, body)
        elif kind == "tool_calls":
            assert body["calls"], (case, body)
        else:
            assert body["messages"], (case, kind, json.dumps(body))
