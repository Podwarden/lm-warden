"""The usage counters (``counters``), pinned against today's Python.

The ledger adds ``+1 request`` and the request's token sums to the ``(model, key)`` row and
flushes every 1 s (``app/proxy/ledger.py:320-345``). The prompt sum is the engine's
``usage.prompt_tokens`` once any usage carries it, else the proxy's own count
(``routes.py:2707-2715``); the completion sum is the engine's ``usage.completion_tokens``, else
the tokenizer's count of content plus reasoning plus tool-call text (``431-503``, ``3727-3732``,
``3469-3474``). An unavailable answer is not counted.

Every case runs on a fresh key, so its counters are the case's own: the deltas are the values.
Each read polls (30 s) and reports the last value it saw.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import load_case
from tests.contract.v1.harness import (
    CLIENT_TIMEOUT_S,
    MODEL_NAME,
    DataPlane,
    engine_script,
    make_key,
    recorded_case,
    send_step,
    token_counters,
    tokenizer,
    wait_counters,
)

pytestmark = [pytest.mark.contract, needs_lmw]


def _events(case: str) -> list[dict[str, Any]]:
    """The JSON events of the case's scripted SSE writes, in order."""
    out: list[dict[str, Any]] = []
    for line in load_case(case).script.splitlines():
        if not line.startswith("{") or '"write"' not in line:
            continue
        for frame in json.loads(line)["write"].split("\n\n"):
            payload = frame.removeprefix("data: ").strip()
            if payload.startswith("{"):
                out.append(json.loads(payload))
    return out


def _tokens(text: str) -> int:
    return len(tokenizer().encode(text).ids)


def test_stream_counts_engine_usage(dp: DataPlane) -> None:
    """Review Focus 5: vLLM's ``"usage": null`` on every token frame, then a real usage frame.
    The engine's counts win over the tokenizer's."""
    case = "chat_stream_vllm_usage_null"
    (usage,) = [e["usage"] for e in _events(case) if isinstance(e.get("usage"), dict)]
    rec = recorded_case(dp, case)
    assert rec.model_id and rec.key_id
    wait_counters(
        dp, rec.model_id, rec.key_id, (1, usage["prompt_tokens"], usage["completion_tokens"])
    )


def test_tokenizer_fallback_counts(dp: DataPlane) -> None:
    """No usage frame at all: the prompt is the proxy's WordLevel count of the prompt text, and
    the completion its count of the reasoning plus tool-call name and argument text, joined in
    frame order (``_parse_sse_frame``'s ``extra``)."""
    case = "chat_stream_reasoning_tools"
    events = _events(case)
    assert not any("usage" in e for e in events), "the case must have no usage"
    text = ""
    for e in events:
        for choice in e.get("choices", [])[:1]:
            delta = choice.get("delta", {})
            text += delta.get("content") or ""
            text += delta.get("reasoning_content") or ""
            for tc in delta.get("tool_calls") or []:
                fn = tc.get("function", {})
                text += (fn.get("name") or "") + (fn.get("arguments") or "")
    prompt = load_case(case).steps[0]["body"]["messages"][0]["content"]
    want = (1, _tokens(prompt), _tokens(text))
    rec = recorded_case(dp, case)
    assert rec.model_id and rec.key_id
    wait_counters(dp, rec.model_id, rec.key_id, want)


def test_unavailable_not_counted(dp: DataPlane) -> None:
    """A 404 for a model nobody serves adds no request. A served request on the same key after
    it is the barrier: once its count is flushed, so is anything the 404 added before it."""
    key = make_key(dp, "usage unavailable not counted")
    base = load_case("chat_json_basic")
    missing = {
        "method": "POST",
        "path": "/v1/chat/completions",
        "body": {
            "model": "contract-v1-nobody",
            "messages": [{"role": "user", "content": "case usage_unavailable: anyone"}],
        },
    }
    served = {
        **base.steps[0],
        "body": {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "case usage_unavailable: say hi"}],
        },
    }
    (body,) = [
        json.loads(json.loads(line)["write"])
        for line in base.script.splitlines()
        if line.startswith('{"write"')
    ]
    p, c = body["usage"]["prompt_tokens"], body["usage"]["completion_tokens"]
    engine_script(dp, base.script)
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as client:
        r = send_step(client, key, missing)
        assert r.status == 404, (r.status, r.body)
        ok = send_step(client, key, served)
        assert ok.status == 200, (ok.status, ok.body)
    wait_counters(dp, dp.model.id, key.id, (1, p, c))
    rows = token_counters(dp, key.id)
    assert rows == [
        {"model_id": dp.model.id, "requests": 1, "prompt_tokens": p, "completion_tokens": c}
    ], rows
