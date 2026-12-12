"""/v1 key checks, pinned against today's Python.

``require_bearer`` (``app/proxy/auth.py:63-134``) reads the key from ``X-LMWarden-Key`` when it is
present, else from ``Authorization: Bearer``, and on the Anthropic routes only from ``x-api-key``
too (``85-90``). Its refusals (``92``, ``94``, ``121``) and the expired/revoked/paused ladder
(``app/auth/deps.py:203-227``) are HTTPExceptions, so each route answers in its own envelope:
FastAPI's ``{"detail": ...}`` on the OpenAI routes, the Anthropic one on ``/v1/messages``
(``routes_messages.py:82-95``, ``messages_translate.py:688-704``) and the OpenAI one on
``/v1/responses`` (``routes_responses.py:66-81``, ``responses_translate.py:929-945``). An
address that presents 20 secrets matching no key is locked for 30 s (``app/auth/throttle.py:114``,
``123``, ``297-304``).
"""

from __future__ import annotations

import secrets
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.contract.conftest import Server, contract_target, needs_lmw, start_server
from tests.contract.v1.harness import (
    DEADLINE_S,
    MODEL_NAME,
    DataPlane,
    call,
    engine_requests,
    engine_script,
    json_script,
    make_key,
    wire,
)

pytestmark = [pytest.mark.contract, needs_lmw]

#: app/proxy/auth.py:92
MISSING = "missing bearer token"
#: app/proxy/auth.py:94
BAD_FORMAT = "invalid token format"
#: app/proxy/auth.py:121
UNKNOWN = "unknown token"
#: app/auth/deps.py:224
REVOKED = "token revoked"
#: app/auth/deps.py:226
PAUSED = "token paused"
#: app/auth/throttle.py:123
THROTTLED = "too many requests with unknown tokens; retry later"
#: app/auth/throttle.py:114 (BEARER_IP_POLICY): the failure that starts the lock, and its length.
LOCK_THRESHOLD = 20
LOCK_S = 30

#: Anthropic's error types (app/proxy/messages_translate.py:688-696).
ANTHROPIC_TYPES = {401: "authentication_error", 403: "permission_error"}
#: OpenAI's (app/proxy/responses_translate.py:929-937).
OPENAI_TYPES = {401: "authentication_error", 403: "permission_error"}

ROUTES = ("/v1/chat/completions", "/v1/messages", "/v1/responses")


def _body(path: str, case: str) -> dict[str, Any]:
    text = f"case {case}: hello"
    if path == "/v1/messages":
        return {
            "model": MODEL_NAME,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": text}],
        }
    if path == "/v1/responses":
        return {"model": MODEL_NAME, "input": text}
    return {"model": MODEL_NAME, "messages": [{"role": "user", "content": text}]}


def refusal(path: str, status: int, message: str) -> bytes:
    """The bytes route ``path`` answers for an HTTPException(status, message)."""
    if path == "/v1/messages":
        error = {"type": ANTHROPIC_TYPES[status], "message": message}
        return wire({"type": "error", "error": error})
    if path == "/v1/responses":
        return wire(
            {
                "error": {
                    "message": message,
                    "type": OPENAI_TYPES[status],
                    "param": None,
                    "code": None,
                }
            }
        )
    return wire({"detail": message})


def _assert_refused(r: httpx.Response, path: str, status: int, message: str) -> None:
    assert (r.status_code, r.content) == (status, refusal(path, status, message)), (
        path,
        r.status_code,
        r.text,
    )
    assert r.headers["content-type"] == "application/json", r.headers
    # Refused in the dependency: no history row, so no request id.
    assert "x-lmw-request-id" not in r.headers, r.headers


def _bearer(secret: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {secret}"}


@pytest.mark.parametrize("path", ROUTES)
def test_missing_bearer(dp: DataPlane, path: str) -> None:
    r = call(dp, "POST", path, body=_body(path, "auth_missing"))
    _assert_refused(r, path, 401, MISSING)


def _admin_token(dp: DataPlane) -> str:
    r = httpx.post(
        f"{dp.base}/api/admin-tokens",
        json={"name": "contract v1 admin token", "expires_in_days": None},
        headers=dp.admin,
        timeout=DEADLINE_S,
    )
    assert r.status_code == 201, (r.status_code, r.text)
    secret = str(r.json()["plaintext"])
    assert secret.startswith("vwa_"), secret[:4]
    return secret


@pytest.mark.parametrize("path", ROUTES)
def test_bad_prefix(dp: DataPlane, path: str) -> None:
    # A secret that is not a vw_ one never reaches the lookup -- an admin token's vwa_ neither.
    for secret in ("sk-not-a-warden-key", _admin_token(dp)):
        r = call(dp, "POST", path, headers=_bearer(secret), body=_body(path, "auth_bad_prefix"))
        _assert_refused(r, path, 401, BAD_FORMAT)


@pytest.mark.parametrize("path", ROUTES)
def test_unknown_token(dp: DataPlane, path: str) -> None:
    # Never counted toward a lock: a loopback client with no X-Forwarded-For is
    # "unattributable" (app/auth/throttle.py:368-371, 403-404), never locked.
    secret = "vw_" + secrets.token_hex(24)
    r = call(dp, "POST", path, headers=_bearer(secret), body=_body(path, "auth_unknown"))
    _assert_refused(r, path, 401, UNKNOWN)


def test_deleted_is_unknown(dp: DataPlane) -> None:
    # DELETE /api/tokens/{id} removes the row (app/db/repos/tokens.py:739): the key is then
    # unknown, not revoked.
    key = make_key(dp, "auth deleted")
    r = httpx.delete(f"{dp.base}/api/tokens/{key.id}", headers=dp.admin, timeout=DEADLINE_S)
    assert r.status_code == 204, (r.status_code, r.text)
    for path in ROUTES:
        r = call(dp, "POST", path, headers=key.headers, body=_body(path, "auth_deleted"))
        _assert_refused(r, path, 401, UNKNOWN)


def test_revoked(dp: DataPlane) -> None:
    # An inference key is revoked by a rotation with no grace: the old row's revoked_at is the
    # rotation's second (app/db/repos/tokens.py:473), and token_refusal compares with <=.
    key = make_key(dp, "auth revoked")
    r = httpx.post(
        f"{dp.base}/api/tokens/{key.id}/rotate",
        json={"grace_hours": 0},
        headers=dp.admin,
        timeout=DEADLINE_S,
    )
    assert r.status_code == 201, (r.status_code, r.text)
    for path in ROUTES:
        r = call(dp, "POST", path, headers=key.headers, body=_body(path, "auth_revoked"))
        _assert_refused(r, path, 401, REVOKED)


def test_paused(dp: DataPlane) -> None:
    key = make_key(dp, "auth paused", paused=True)
    for path in ROUTES:
        r = call(dp, "POST", path, headers=key.headers, body=_body(path, "auth_paused"))
        _assert_refused(r, path, 403, PAUSED)
    # The Anthropic header carries the same key, with the same answer.
    r = call(
        dp,
        "POST",
        "/v1/messages",
        headers={"x-api-key": key.secret},
        body=_body("/v1/messages", "auth_paused"),
    )
    _assert_refused(r, "/v1/messages", 403, PAUSED)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_x_api_key_ignored_on_chat(dp: DataPlane, path: str) -> None:
    # x-api-key is read on the Anthropic routes only (app/proxy/auth.py:173-180).
    key = make_key(dp, "auth x-api-key")
    r = call(dp, "POST", path, headers={"x-api-key": key.secret}, body=_body(path, "auth_xak"))
    _assert_refused(r, path, 401, MISSING)


def test_lmwarden_key_header_wins(dp: DataPlane) -> None:
    # #287: a non-empty X-LMWarden-Key IS the credential; Authorization then belongs to the
    # client's upstream account and is not validated (app/proxy/auth.py:75-84). Neither goes
    # to the engine (routes.py:3273-3291).
    key = make_key(dp, "auth lmwarden header")
    engine_requests(dp, clear=True)
    engine_script(dp, json_script())
    r = call(
        dp,
        "POST",
        "/v1/chat/completions",
        headers={"X-LMWarden-Key": key.secret, "Authorization": "Bearer sk-ant-upstream-junk"},
        body=_body("/v1/chat/completions", "auth_lmwarden_header"),
    )
    assert r.status_code == 200, (r.status_code, r.text)
    got = engine_requests(dp, clear=True)
    assert len(got) == 1, got
    names = {k.lower() for k, _ in got[0].headers}
    assert not names & {"authorization", "x-lmwarden-key"}, sorted(names)


@pytest.fixture(scope="module")
def plain_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    """A plain lmw (no engine, no setup): its own throttle, so the shared server's address is
    never locked. Not a data-plane server, so it holds no engine port."""
    if contract_target() != "lmw":
        pytest.skip("lmw target only")
    with start_server("lmw", tmp_path_factory) as server:
        yield server


def test_unknown_secret_throttle(plain_server: Server) -> None:
    # One public address the loopback proxy vouches for (X-Forwarded-For), as
    # tests/contract/auth_parity does for the admin doors.
    base = plain_server.base_url
    path = "/v1/chat/completions"
    xff = {"X-Forwarded-For": "192.0.2.55"}
    body = _body(path, "auth_throttle")
    with httpx.Client(base_url=base, timeout=DEADLINE_S) as c:
        for i in range(LOCK_THRESHOLD):
            r = c.post(path, json=body, headers={**_bearer(f"vw_{i:048d}"), **xff})
            assert (r.status_code, r.content) == (401, refusal(path, 401, UNKNOWN)), (i, r.text)
        r = c.post(path, json=body, headers={**_bearer("vw_" + "f" * 48), **xff})
    assert (r.status_code, r.content) == (429, wire({"detail": THROTTLED})), (r.status_code, r.text)
    # A whole number of seconds, never 0 (throttle.py:297-299); at most the first lock's length.
    retry = r.headers["retry-after"]
    assert retry.isdigit() and 1 <= int(retry) <= LOCK_S, retry
