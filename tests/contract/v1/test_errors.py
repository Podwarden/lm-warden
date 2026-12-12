"""/v1 request errors and the router's own answers, pinned against today's Python.

The OpenAI routes parse the body with a bare ``json.loads`` (``app/proxy/routes.py:4238``,
``4273``): an invalid body is an uncaught exception, so Starlette's plain-text **500** (pinned as
it is: the overview's §6 correction; a 400 is a separate fix). The translating routes answer a
400 in their envelopes (``routes_messages.py:108``, ``routes_responses.py:110``). A missing
``model`` is ``400 {"detail": ...}`` (``routes.py:4242``, ``4277``) and a remote media URL a 400
in the OpenAI shape (``4245-4257``, ``remote_media.py:44-45``).

The /v1 catch-all (``routes_messages.py:306-385``) answers before the key check: 405 with
``Allow`` on a path the warden owns, the 307 trailing-slash redirect (``306-338``), and a plain
404 for an unknown verb (``359-364``). With the router off, an unknown path is
``404 {"detail":"Not Found"}`` once the key passes (``377``); without a key it is the key
check's answer in the Anthropic envelope (the catch-all's route class, ``82-95``).
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.harness import (
    DEADLINE_S,
    MODEL_NAME,
    UNHANDLED_500,
    DataPlane,
    call,
    engine_requests,
    make_key,
    wire,
)

pytestmark = [pytest.mark.contract, needs_lmw]

#: app/proxy/routes.py:4242, 4277
MISSING_MODEL = {"detail": "missing 'model' field"}
#: app/proxy/routes_messages.py:108, routes_responses.py:110
NOT_JSON = "request body is not valid JSON"
#: app/proxy/remote_media.py:45 (no VW_REMOTE_MEDIA_ALLOWED_DOMAINS: start_server drops VW_*)
REMOTE_MEDIA = "remote media URLs are not accepted; send the media as a data: URL"
#: app/proxy/routes_messages.py:324
METHOD_NOT_ALLOWED = {"detail": "Method Not Allowed"}
#: app/proxy/routes_messages.py:359, 377
NOT_FOUND = {"detail": "Not Found"}
#: app/proxy/auth.py:92 in the Anthropic envelope (messages_translate.py:688-704)
MISSING_KEY_ANTHROPIC = {
    "type": "error",
    "error": {"type": "authentication_error", "message": "missing bearer token"},
}


def _chat(case: str) -> dict[str, Any]:
    return {"model": MODEL_NAME, "messages": [{"role": "user", "content": f"case {case}: hi"}]}


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_missing_model_400(dp: DataPlane, path: str) -> None:
    key = make_key(dp, "errors missing model")
    body = {"messages": [{"role": "user", "content": "case missing_model: hi"}], "prompt": "x"}
    r = call(dp, "POST", path, headers=key.headers, body=body)
    assert (r.status_code, r.content) == (400, wire(MISSING_MODEL)), (r.status_code, r.text)
    assert r.headers["content-type"] == "application/json", r.headers


#: path -> (status, body bytes, content-type)
INVALID_JSON: dict[str, tuple[int, bytes, str]] = {
    # Uncaught json.loads error: Starlette's ServerErrorMiddleware answer.
    "/v1/chat/completions": (500, UNHANDLED_500, "text/plain; charset=utf-8"),
    "/v1/completions": (500, UNHANDLED_500, "text/plain; charset=utf-8"),
    "/v1/messages": (
        400,
        wire({"type": "error", "error": {"type": "invalid_request_error", "message": NOT_JSON}}),
        "application/json",
    ),
    "/v1/responses": (
        400,
        wire(
            {
                "error": {
                    "message": NOT_JSON,
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                }
            }
        ),
        "application/json",
    ),
}


@pytest.mark.parametrize("path", list(INVALID_JSON))
def test_invalid_json_body(dp: DataPlane, path: str) -> None:
    key = make_key(dp, "errors invalid json")
    r = call(
        dp,
        "POST",
        path,
        headers={**key.headers, "Content-Type": "application/json"},
        content=b'{"model": "contract-v1", "messages": [',
    )
    status, content, ctype = INVALID_JSON[path]
    assert (r.status_code, r.content) == (status, content), (r.status_code, r.text)
    assert r.headers["content-type"] == ctype, r.headers
    if r.content == UNHANDLED_500:
        # !855 (lmw never reuses an upstream connection after a 5xx): the next request through
        # lmw is served on the first try, not answered 502 off the connection uvicorn closed.
        after = httpx.get(f"{dp.base}/api/tokens", headers=dp.admin, timeout=DEADLINE_S)
        assert after.status_code == 200, (after.status_code, after.text)


def test_remote_media_400(dp: DataPlane) -> None:
    key = make_key(dp, "errors remote media")
    body = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "case remote_media: what is this"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
                ],
            }
        ],
    }
    engine_requests(dp, clear=True)
    r = call(dp, "POST", "/v1/chat/completions", headers=key.headers, body=body)
    want = {
        "error": {
            "message": REMOTE_MEDIA,
            "type": "invalid_request_error",
            "param": "messages",
            "code": "remote_media_not_allowed",
        }
    }
    assert (r.status_code, r.content) == (400, wire(want)), (r.status_code, r.text)
    assert engine_requests(dp, clear=True) == []


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("with_key", [True, False], ids=["key", "nokey"])
def test_get_chat_405_allow(dp: DataPlane, path: str, with_key: bool) -> None:
    headers = make_key(dp, "errors 405").headers if with_key else {}
    r = call(dp, "GET", path, headers=headers)
    assert (r.status_code, r.content) == (405, wire(METHOD_NOT_ALLOWED)), (r.status_code, r.text)
    assert r.headers["allow"] == "POST", r.headers


@pytest.mark.parametrize("with_key", [True, False], ids=["key", "nokey"])
def test_trailing_slash_307(dp: DataPlane, with_key: bool) -> None:
    headers = make_key(dp, "errors 307").headers if with_key else {}
    r = call(dp, "POST", "/v1/chat/completions/", headers=headers, body=_chat("slash"))
    assert r.status_code == 307, (r.status_code, r.text)
    assert r.content == b"", r.content
    assert r.headers["location"] == f"{dp.base}/v1/chat/completions", r.headers


def test_unknown_v1_path_404(dp: DataPlane) -> None:
    key = make_key(dp, "errors unknown path")
    r = call(dp, "POST", "/v1/no-such-route", headers=key.headers, body={})
    assert (r.status_code, r.content) == (404, wire(NOT_FOUND)), (r.status_code, r.text)
    r = call(dp, "GET", "/v1/no-such-route", headers=key.headers)
    assert (r.status_code, r.content) == (404, wire(NOT_FOUND)), (r.status_code, r.text)
    # Without a key: the key check's answer, in the catch-all's Anthropic envelope.
    r = call(dp, "POST", "/v1/no-such-route", body={})
    assert (r.status_code, r.content) == (401, wire(MISSING_KEY_ANTHROPIC)), (
        r.status_code,
        r.text,
    )


def test_options_unknown_path_404(dp: DataPlane) -> None:
    # OPTIONS is not a catch-all verb: answered 404 before the key check, never relayed.
    for headers in ({}, make_key(dp, "errors options").headers):
        r = call(dp, "OPTIONS", "/v1/no-such-route", headers=headers)
        assert (r.status_code, r.content) == (404, wire(NOT_FOUND)), (r.status_code, r.text)
