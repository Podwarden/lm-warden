"""/v1 request and response headers, pinned against today's Python.

Engine-bound: the client's headers pass except ``host``, ``authorization``, ``content-length``,
``x-api-key``, ``x-lmwarden-key``, the chat-as header and ``cookie``
(``app/proxy/routes.py:3273-3291``); ``X-data-parallel-rank`` is added only when a DP rank was
chosen (``3292-3293``), never for a single engine. Client-bound: every proxied answer carries
``X-LMW-Request-Id`` (``app/proxy/request_id.py:9``), the id of its history row (a uuid4 hex,
``routes.py:2097``), and nothing compresses a stream (no compression layer in
Python or in lmw, ``lmw/src/webui.rs:8``).
"""

from __future__ import annotations

import json
import re

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.harness import (
    MODEL_NAME,
    DataPlane,
    call,
    engine_requests,
    engine_script,
    history_row,
    json_script,
    make_key,
)

pytestmark = [pytest.mark.contract, needs_lmw]

#: app/proxy/auth.py:15, 22; app/proxy/dp_affinity.py:37 (lower-cased: header names).
LMWARDEN_KEY = "x-lmwarden-key"
CHAT_AS = "x-lmw-chat-as"
RANK = "x-data-parallel-rank"
#: Never on the engine (routes.py:3281-3290). No test here sends x-lmw-chat-as (it needs the
#: in-process chat-as secret), so its place in this tuple asserts nothing today.
CREDENTIALS = ("authorization", "x-api-key", LMWARDEN_KEY, CHAT_AS, "cookie")
REQUEST_ID = re.compile(r"[0-9a-f]{32}")


def _chat(case: str, *, stream: bool = False) -> dict[str, object]:
    body: dict[str, object] = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": f"case {case}: hi"}],
    }
    if stream:
        body["stream"] = True
    return body


def _engine_header_names(dp: DataPlane) -> set[str]:
    got = engine_requests(dp, clear=True)
    assert len(got) == 1, got
    return {k.lower() for k, _ in got[0].headers}


def test_engine_never_gets_credentials(dp: DataPlane) -> None:
    key = make_key(dp, "headers credentials")
    engine_requests(dp, clear=True)
    engine_script(dp, json_script())
    r = call(
        dp,
        "POST",
        "/v1/chat/completions",
        headers={
            **key.headers,
            # The same key in its dedicated header (#287), so Authorization is the client's
            # upstream credential; and the rest of what may carry a secret.
            "X-LMWarden-Key": key.secret,
            "x-api-key": "sk-ant-upstream-junk",
            "Cookie": "lmw_session=not-for-the-engine",
            "X-Client-Trace": "trace-123",
        },
        body=_chat("headers_credentials"),
    )
    assert r.status_code == 200, (r.status_code, r.text)
    names = _engine_header_names(dp)
    assert not names & set(CREDENTIALS), sorted(names)
    assert "x-client-trace" in names, sorted(names)


def test_no_dp_rank_header_single_engine(dp: DataPlane) -> None:
    key = make_key(dp, "headers dp rank")
    engine_requests(dp, clear=True)
    engine_script(dp, json_script())
    r = call(dp, "POST", "/v1/chat/completions", headers=key.headers, body=_chat("headers_rank"))
    assert r.status_code == 200, (r.status_code, r.text)
    assert RANK not in _engine_header_names(dp)


def test_request_id_is_history_id(dp: DataPlane) -> None:
    key = make_key(dp, "headers request id")
    engine_script(dp, json_script())
    r = call(dp, "POST", "/v1/chat/completions", headers=key.headers, body=_chat("headers_rid"))
    assert r.status_code == 200, (r.status_code, r.text)
    engine_requests(dp, clear=True)
    rid = r.headers["x-lmw-request-id"]
    assert REQUEST_ID.fullmatch(rid), rid
    row = history_row(dp, rid)
    assert (row["id"], row["token_id"], row["model"]) == (rid, key.id, MODEL_NAME), row


def _sse_script(n_frames: int) -> str:
    """A stream long enough (> 1 KiB) that a compression layer would not skip it as small."""
    head = {"status": 200, "headers": [["content-type", "text/event-stream; charset=utf-8"]]}
    lines = [json.dumps(head)]
    for i in range(n_frames):
        ev = {
            "id": "chatcmpl-fake-gzip",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": MODEL_NAME,
            "choices": [{"index": 0, "delta": {"content": f"word{i} "}, "finish_reason": None}],
        }
        lines.append(json.dumps({"write": "data: " + json.dumps(ev) + "\n\n"}))
    lines.append(json.dumps({"write": "data: [DONE]\n\n"}))
    return "\n".join(lines) + "\n"


def test_sse_not_compressed(dp: DataPlane) -> None:
    key = make_key(dp, "headers sse gzip")
    engine_script(dp, _sse_script(16))
    r = call(
        dp,
        "POST",
        "/v1/chat/completions",
        headers={**key.headers, "Accept-Encoding": "gzip"},
        body=_chat("headers_gzip", stream=True),
    )
    engine_requests(dp, clear=True)
    assert r.status_code == 200, (r.status_code, r.text)
    assert "content-encoding" not in r.headers, r.headers
    assert r.headers["content-type"] == "text/event-stream; charset=utf-8", r.headers
    assert len(r.content) > 1024 and r.content.endswith(b"data: [DONE]\n\n"), r.content[-64:]
