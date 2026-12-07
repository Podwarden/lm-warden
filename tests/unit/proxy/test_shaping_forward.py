"""Characterisation of the engine body the forward path sends (#363).

36 cases = token thinking policy {client, off, on} x alias params {none, set}
x prompt diet {none, set} x client body {plain chat, chat with tools, plain chat with an
explicit client enable_thinking=false}. Each
posts through /v1/chat/completions and pins the exact bytes the engine
receives, plus the live request's ``thinking_forced_off`` flag, against
tests/fixtures/shaping/engine_bodies.json.

The fixture was generated once on unmodified develop, before the shaping
refactor. Never regenerate it after the refactor starts: it is the proof that
the refactor changes no bytes. (Regenerate: ``SHAPING_REGEN=1 pytest <this file>``.)
"""

from __future__ import annotations

import base64
import itertools
import json
import os
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from tests.unit.proxy.test_dp_routing_forward import AUTH, _ready, _resp, _sender

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "shaping" / "engine_bodies.json"
REGEN = os.environ.get("SHAPING_REGEN") == "1"

ALIAS_PARAMS = {"temperature": 0.2}
DIET = {"strip_tools": ["ls"], "strip_reasoning": "before_last_user"}


def _fn(name: str) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": f"{name} tool", "parameters": {}},
    }


PLAIN = {
    "model": "qwen",
    "messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "hi"},
    ],
}
TOOLS = {
    "model": "qwen",
    "tools": [_fn("ls"), _fn("cat")],
    "messages": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "list files"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "I should call ls first.",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
        {"role": "user", "content": "now read it"},
    ],
}
EXPLICIT = {
    **PLAIN,
    "chat_template_kwargs": {"enable_thinking": False},
}
BODIES = {"plain": PLAIN, "tools": TOOLS, "explicit": EXPLICIT}


def _cases() -> list[dict]:
    out = []
    for policy, params, diet, body in itertools.product(
        ("client", "off", "on"), (None, ALIAS_PARAMS), (None, DIET), ("plain", "tools", "explicit")
    ):
        cid = (
            f"think-{policy}_params-{'set' if params else 'none'}"
            f"_diet-{'set' if diet else 'none'}_body-{body}"
        )
        out.append(
            {"id": cid, "body": BODIES[body], "thinking": policy, "params": params, "diet": diet}
        )
    return out


CASES = _cases()


def _configure(tmp_data_dir, case: dict) -> str:
    """Set token policy / diet and (for params) an alias; return the model name to post."""
    with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
        db.execute(
            "UPDATE api_tokens SET thinking_policy = ?, prompt_diet = ?",
            (case["thinking"], json.dumps(case["diet"]) if case["diet"] else None),
        )
        if case["params"]:
            db.execute(
                "INSERT INTO model_aliases(id, name, targets, enabled, guard, thinking_policy, "
                "params) VALUES ('a1','smart',?,1,'inherit','inherit',?)",
                (json.dumps(["qwen"]), json.dumps(case["params"])),
            )
        db.commit()
    return "smart" if case["params"] else "qwen"


def _run(client, tmp_data_dir, case: dict) -> tuple[bytes, bool]:
    _ready(client, tmp_data_dir)
    model = _configure(tmp_data_dir, case)
    body = {**json.loads(json.dumps(case["body"])), "model": model}
    send, seen = _sender(_resp())
    live: list[bool] = []

    async def _peek(request, *, stream=False, **kw):
        live.extend(r.thinking_forced_off for r in client.app.state.request_registry.snapshot())
        return await send(request, stream=stream, **kw)

    with patch("httpx.AsyncClient.send", new=AsyncMock(side_effect=_peek)):
        r = client.post("/v1/chat/completions", headers=AUTH, json=body)
    assert r.status_code == 200, r.text
    assert len(live) == 1
    return seen[0].content, live[0]


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_engine_body_matches_pin(tmp_data_dir, client, case):
    content, forced_off = _run(client, tmp_data_dir, case)
    if REGEN:
        pins = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
        pins[case["id"]] = {
            "body_b64": base64.b64encode(content).decode(),
            "thinking_forced_off": forced_off,
            # "priority" is injected on every body; ignore it so the count is real rewrites.
            "differs_from_client": {k: v for k, v in json.loads(content).items() if k != "priority"}
            != {**case["body"], "model": "qwen"},
        }
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(dict(sorted(pins.items())), indent=1) + "\n")
        pytest.skip("SHAPING_REGEN=1: fixture entry written, nothing asserted")
    pin = json.loads(FIXTURE.read_text())[case["id"]]
    assert content == base64.b64decode(pin["body_b64"])
    assert forced_off is pin["thinking_forced_off"]


DIFFERS = {
    "think-client_params-none_diet-set_body-tools",
    "think-client_params-set_diet-none_body-explicit",
    "think-client_params-set_diet-none_body-plain",
    "think-client_params-set_diet-none_body-tools",
    "think-client_params-set_diet-set_body-explicit",
    "think-client_params-set_diet-set_body-plain",
    "think-client_params-set_diet-set_body-tools",
    "think-off_params-none_diet-none_body-plain",
    "think-off_params-none_diet-none_body-tools",
    "think-off_params-none_diet-set_body-plain",
    "think-off_params-none_diet-set_body-tools",
    "think-off_params-set_diet-none_body-explicit",
    "think-off_params-set_diet-none_body-plain",
    "think-off_params-set_diet-none_body-tools",
    "think-off_params-set_diet-set_body-explicit",
    "think-off_params-set_diet-set_body-plain",
    "think-off_params-set_diet-set_body-tools",
    "think-on_params-none_diet-set_body-tools",
    "think-on_params-set_diet-none_body-explicit",
    "think-on_params-set_diet-none_body-plain",
    "think-on_params-set_diet-none_body-tools",
    "think-on_params-set_diet-set_body-explicit",
    "think-on_params-set_diet-set_body-plain",
    "think-on_params-set_diet-set_body-tools",
}


def test_fixture_covers_every_case_and_pins_real_rewrites():
    pins = json.loads(FIXTURE.read_text())
    assert set(pins) == {c["id"] for c in CASES} and len(CASES) == 36
    assert {k for k, p in pins.items() if p["differs_from_client"]} == DIFFERS


# -- the response header (Task 3) -------------------------------------------------

_MSGS = {"model": "qwen", "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}
_RESP = {"model": "qwen", "input": [{"role": "user", "content": "hi"}], "max_output_tokens": 20}
_CHAT = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize(
    "path,body",
    [("/v1/chat/completions", _CHAT), ("/v1/messages", _MSGS), ("/v1/responses", _RESP)],
)
def test_header_on_chat_and_translated_routes(tmp_data_dir, client, path, body):
    from tests.unit.proxy.test_messages import _json_upstream
    from tests.unit.proxy.test_thinking_policy import OK

    _ready(client, tmp_data_dir)
    for extra, want in (({}, "none"), ({"X-LMW-Prompt-Shaping": "off"}, "off:request")):
        send = AsyncMock(return_value=_json_upstream(OK))
        with patch("httpx.AsyncClient.send", new=send):
            r = client.post(path, headers={**AUTH, **extra}, json=body)
        assert r.status_code == 200, r.text
        assert r.headers["X-LMW-Request-Id"]
        assert r.headers["X-LMW-Prompt-Shaping"] == want


def test_header_on_a_streaming_chat_response(tmp_data_dir, client):
    from tests.unit.proxy.test_dp_routing_forward import _sse_resp

    _ready(client, tmp_data_dir)
    for extra, want in (({}, "none"), ({"X-LMW-Prompt-Shaping": "off"}, "off:request")):
        send, _ = _sender(
            _sse_resp([b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b"data: [DONE]\n\n"])
        )
        with patch("httpx.AsyncClient.send", new=send):
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={**AUTH, **extra},
                json={**_CHAT, "stream": True},
            ) as r:
                b"".join(r.iter_bytes())
        assert r.headers["X-LMW-Request-Id"]
        assert r.headers["X-LMW-Prompt-Shaping"] == want


def test_header_on_the_guard_block_reply(tmp_data_dir, client):
    from tests.unit.proxy.test_guard_forward import BLOCK, _chat, _go, _set_guard

    _ready(client, tmp_data_dir)
    _set_guard(tmp_data_dir / "vllm-warden.db", BLOCK)
    r, send = _go(client, _chat())
    assert send.call_count == 0 and r.headers["x-lmwarden-guard"].startswith("blocked")
    assert r.headers["X-LMW-Request-Id"]
    assert r.headers["X-LMW-Prompt-Shaping"] == "none"


def test_header_lists_an_applied_cache_rule_and_opt_out_skips_it(tmp_data_dir, client, monkeypatch):
    from app.proxy import shaping

    def _add(bj, ctx):
        bj["top_k"] = 7
        return shaping.RuleOutcome(True)

    rule = shaping.Rule("test-cache/1", 1, "cache", _add, touches_chain=False)
    monkeypatch.setattr(shaping, "RULES", (*shaping.RULES, rule))
    # shape()'s default is bound at def time, so patch the default tuple it actually uses.
    monkeypatch.setattr(shaping.shape, "__defaults__", (shaping.RULES,))

    _ready(client, tmp_data_dir)
    from tests.unit.proxy.test_messages import _json_upstream
    from tests.unit.proxy.test_thinking_policy import OK

    def _post_it(extra):
        send = AsyncMock(return_value=_json_upstream(OK))
        with patch("httpx.AsyncClient.send", new=send):
            r = client.post("/v1/chat/completions", headers={**AUTH, **extra}, json=_CHAT)
        assert r.status_code == 200, r.text
        return r, json.loads(send.call_args.args[0].content)

    r, sent = _post_it({})
    assert r.headers["X-LMW-Prompt-Shaping"] == "test-cache/1" and sent["top_k"] == 7
    r, sent = _post_it({"X-LMW-Prompt-Shaping": "off"})
    assert r.headers["X-LMW-Prompt-Shaping"] == "off:request" and "top_k" not in sent


# -- the header on post-stage error replies ------------------------------------------


@pytest.mark.parametrize(
    "exc,status",
    [(httpx.ConnectError("refused"), 502), (TimeoutError(), 504)],
)
@pytest.mark.parametrize(
    "path,body",
    [("/v1/chat/completions", _CHAT), ("/v1/messages", _MSGS), ("/v1/responses", _RESP)],
)
def test_header_on_upstream_error_replies(tmp_data_dir, client, path, body, exc, status):
    _ready(client, tmp_data_dir)
    for extra, want in (({}, "none"), ({"X-LMW-Prompt-Shaping": "off"}, "off:request")):
        with patch("httpx.AsyncClient.send", new=AsyncMock(side_effect=exc)):
            r = client.post(path, headers={**AUTH, **extra}, json=body)
        assert r.status_code == status, r.text
        assert r.headers["X-LMW-Prompt-Shaping"] == want


def test_header_on_the_guard_failed_reply(tmp_data_dir, client):
    from app.guard.proxy import GuardFailed
    from tests.unit.proxy.test_guard_forward import BLOCK, _chat, _go, _set_guard

    _ready(client, tmp_data_dir)
    _set_guard(tmp_data_dir / "vllm-warden.db", BLOCK)
    with patch(
        "app.proxy.routes._guard_inspect", new=AsyncMock(side_effect=GuardFailed("timeout"))
    ):
        r, send = _go(client, _chat())
    assert r.status_code == 422 and send.call_count == 0
    assert r.headers["x-lmwarden-guard"].startswith("failed")
    assert r.headers["X-LMW-Prompt-Shaping"] == "none"
