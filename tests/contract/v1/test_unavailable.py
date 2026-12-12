"""The "model unavailable" answers (#349), pinned against today's Python.

A name a key cannot be served is explained by ``app/proxy/unavailable.py``: the state
(``_STATES``, ``61-71``), a message (``explain``, ``263-343``; ``_compose``, ``252-260``) that
suggests a name only for an unknown name or an alias with no target (``357-360``), a
``Retry-After`` for the states that pass (``55-58``, ``405-406``), an ``lmw`` object with the
state and what the key may call (``88-90``, ``142-173``), ``X-LMW-Prompt-Shaping: none`` and
the request id (``404-408``), in the OpenAI or the Anthropic envelope (``409-426``), and a
history row with ``finish_reason="model_unavailable"`` (``366-393``). A name the key may not
call is answered exactly as an unknown one (``285-286``).

Each state is a real row on the main server, named ``contract-state-<state>``, on GPU 1 (GPU 0
serves ``contract-v1``); a state that holds GPU 1 is ended (force-unload) before the next.
Every key is restricted to ``contract-v1`` and the name it asks for (``allow_models``), so what
it "can call" is fixed: ``contract-v1``, and ``contract-alias`` through its target (an alias is
listed when the key may call its target, ``171``). ``contract-v1-notok`` and every other
unloaded row are never listed (``161``).
"""

from __future__ import annotations

import re
import secrets
import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.test_engine_spawn import UNLOAD_GRACE_S, FakeModel
from tests.contract.v1.harness import (
    ALIAS_NAME,
    DEADLINE_S,
    MODEL_NAME,
    POLL_S,
    DataPlane,
    Key,
    Switcher,
    allow_models,
    call,
    check_identity,
    db_select,
    history_row,
    make_key,
)

pytestmark = [pytest.mark.contract, needs_lmw]

#: The state models' GPU: contract-v1 holds GPU 0.
STATE_GPUS = (1,)
ALIAS_NO_TARGET = "contract-state-alias"

#: unavailable.py:150-156 for contract-v1: what ``available`` lists, the alias with
#: ``resolves_to`` (152-153). No context window: the row has no max_model_len and the fake's
#: config.json is ``{}`` (app/models/context_window.py:45-56); no capability is set on the row.
_CAPS = {"tools": False, "vision": False, "thinking": False}
AVAILABLE: list[dict[str, Any]] = [
    {"name": MODEL_NAME, "context_length": None, "capabilities": _CAPS},
    {"name": ALIAS_NAME, "resolves_to": MODEL_NAME, "context_length": None, "capabilities": _CAPS},
]
#: unavailable.py:259: the names above, as the message lists them.
CAN_CALL = f" This key can call: {MODEL_NAME}, {ALIAS_NAME}. See GET /v1/models."
#: unavailable.py:55, 56-57: Retry-After of a load with no ETA, and of an unload.
LOAD_RETRY_S = 30
UNLOAD_RETRY_S = 15


def _name(state: str) -> str:
    return f"contract-state-{state}"


def _key(dp: DataPlane, asked: str) -> Key:
    key = make_key(dp, f"unavailable {asked}"[:64])
    allow_models(dp, key, sorted({MODEL_NAME, asked}))
    return key


def _ask(dp: DataPlane, key: Key, name: str, path: str = "/v1/chat/completions") -> httpx.Response:
    text = f"case unavailable_{name}: hi"
    if path == "/v1/messages":
        body: dict[str, Any] = {
            "model": name,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": text}],
        }
    else:
        body = {"model": name, "messages": [{"role": "user", "content": text}]}
    return call(dp, "POST", path, headers=key.headers, body=body)


def _check(
    dp: DataPlane,
    r: httpx.Response,
    *,
    asked: str,
    status: int,
    code: str,
    state: str,
    message: str,
    row_id: str,
    retry: int | None = None,
    lmw_extra: dict[str, Any] | None = None,
    anthropic: bool = False,
) -> None:
    lmw: dict[str, Any] = {"model_status": state, "available": AVAILABLE, **(lmw_extra or {})}
    if retry is not None:
        lmw["retry_after_s"] = retry
    if anthropic:
        kind = "overloaded_error" if status == 503 else "not_found_error"
        want: dict[str, Any] = {
            "type": "error",
            "error": {"type": kind, "message": message},
            "lmw": lmw,
        }
    else:
        want = {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": code,
                "param": "model",
            },
            "lmw": lmw,
        }
    assert r.status_code == status, (r.status_code, r.text)
    assert r.json() == want, r.json()
    assert r.headers["content-type"] == "application/json", r.headers
    assert r.headers.get("retry-after") == (None if retry is None else str(retry)), r.headers
    assert r.headers["x-lmw-prompt-shaping"] == "none", r.headers
    request_id = r.headers["x-lmw-request-id"]
    row = history_row(dp, request_id)
    got = {k: row[k] for k in ("finish_reason", "prompt_tokens", "model", "model_id")}
    assert got == {
        "finish_reason": "model_unavailable",
        "prompt_tokens": 0,
        "model": asked,
        "model_id": row_id,
    }, got


def _wait_identity(port: int, identity: str) -> None:
    """``check_identity`` once the engine listens (a load in progress may not yet)."""
    deadline = time.monotonic() + DEADLINE_S
    while True:
        try:
            check_identity(port, identity)
            return
        except httpx.TransportError as e:
            if time.monotonic() > deadline:
                raise AssertionError(f"no engine answered on port {port}: {e!r}") from None
        time.sleep(POLL_S)


@pytest.fixture(scope="module")
def states(dataplanes: Switcher) -> Iterator[dict[str, str]]:
    """The rows that hold no GPU: ``registered`` (created, never pulled), ``pulled``, and
    an alias whose only target is the registered row. Name -> row id."""
    dp = dataplanes.get("main")
    reg = _name("registered")
    r = httpx.post(
        f"{dp.base}/api/models",
        json={
            "served_model_name": reg,
            "hf_repo": f"contract/{reg}",
            "gpu_indices": list(STATE_GPUS),
            "backend": "vllm",
        },
        headers=dp.admin,
        timeout=DEADLINE_S,
    )
    assert r.status_code == 201, (r.status_code, r.text)
    reg_id = str(r.json()["id"])
    pulled = dp.engines.model(name=_name("pulled"), gpus=STATE_GPUS)
    a = httpx.post(
        f"{dp.base}/api/aliases",
        json={"name": ALIAS_NO_TARGET, "targets": [reg_id]},
        headers=dp.admin,
        timeout=DEADLINE_S,
    )
    assert a.status_code == 201, (a.status_code, a.text)
    try:
        yield {reg: reg_id, pulled.name: pulled.id}
    finally:
        d = httpx.delete(
            f"{dp.base}/api/aliases/{a.json()['id']}", headers=dp.admin, timeout=DEADLINE_S
        )
        assert d.status_code == 204, (d.status_code, d.text)


@pytest.fixture(scope="module")
def failed(dataplanes: Switcher) -> Iterator[FakeModel]:
    """``contract-state-failed``: its engine exits before it is healthy. Force-unloaded at the
    end (back to ``pulled``). No identity check: the engine is gone, and the state is the
    server's own row."""
    dp = dataplanes.get("main")
    m = dp.engines.model(name=_name("failed"), gpus=STATE_GPUS, health_status=503, exit_after_s=0.5)
    dp.engines.start_load(m)
    dp.engines.wait_status(m, "failed")
    try:
        yield m
    finally:
        dp.engines.unload(m, force=True)
        dp.engines.wait_status(m, "pulled")


def test_unknown_did_you_mean(dp: DataPlane) -> None:
    asked = "contract-v"
    r = _ask(dp, _key(dp, MODEL_NAME), asked)
    message = (
        f"Model '{asked}' does not exist on this server. Did you mean '{MODEL_NAME}'?" + CAN_CALL
    )
    _check(
        dp,
        r,
        asked=asked,
        status=404,
        code="model_not_found",
        state="unknown",
        message=message,
        row_id="",
    )


def test_hidden_is_unknown(dp: DataPlane, states: dict[str, str]) -> None:
    # contract-state-pulled exists, but this key may not call it: the answer is an unknown
    # name's, and its state is not told. A name that does not exist answers alike.
    key = _key(dp, MODEL_NAME)
    for asked in (_name("pulled"), _name("nosuch")):
        r = _ask(dp, key, asked)
        message = f"Model '{asked}' does not exist on this server." + CAN_CALL
        _check(
            dp,
            r,
            asked=asked,
            status=404,
            code="model_not_found",
            state="unknown",
            message=message,
            row_id="",
        )


def test_registered(dp: DataPlane, states: dict[str, str]) -> None:
    asked = _name("registered")
    r = _ask(dp, _key(dp, asked), asked)
    message = (
        f"Model '{asked}' is registered but not downloaded; an operator can download it." + CAN_CALL
    )
    _check(
        dp,
        r,
        asked=asked,
        status=404,
        code="model_not_loaded",
        state="registered",
        message=message,
        row_id=states[asked],
    )


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_pulled(dp: DataPlane, states: dict[str, str], path: str) -> None:
    asked = _name("pulled")
    r = _ask(dp, _key(dp, asked), asked, path)
    message = f"Model '{asked}' is downloaded but not loaded; an operator can load it." + CAN_CALL
    _check(
        dp,
        r,
        asked=asked,
        status=404,
        code="model_not_loaded",
        state="pulled",
        message=message,
        row_id=states[asked],
        anthropic=path == "/v1/messages",
    )


#: unavailable.py:337: the failure's time is the row's updated_at, as HH:MM UTC (212-219).
FAILED_MESSAGE = re.compile(
    r"Model 'contract-state-failed' failed to load at (\d\d:\d\d) UTC\." + re.escape(CAN_CALL)
)


def _failed_message(dp: DataPlane, m: FakeModel, r: httpx.Response) -> str:
    body = r.json()
    message = str((body.get("error") or {}).get("message", ""))
    hit = FAILED_MESSAGE.fullmatch(message)
    assert hit, message
    # The row's updated_at (SQLite UTC text, one read-only SELECT; the API does not show it).
    rows = db_select(dp.db, "SELECT updated_at FROM models WHERE id = ?", (m.id,))
    updated = str(rows[0]["updated_at"])
    assert updated[11:16] == hit.group(1), (hit.group(1), updated)
    return message


def test_failed(dp: DataPlane, failed: FakeModel) -> None:
    r = _ask(dp, _key(dp, failed.name), failed.name)
    _check(
        dp,
        r,
        asked=failed.name,
        status=503,
        code="model_failed",
        state="failed",
        message=_failed_message(dp, failed, r),
        row_id=failed.id,
    )


def test_anthropic_envelope(dp: DataPlane, failed: FakeModel) -> None:
    # A 503 in the Anthropic envelope is overloaded_error (unavailable.py:410).
    r = _ask(dp, _key(dp, failed.name), failed.name, "/v1/messages")
    _check(
        dp,
        r,
        asked=failed.name,
        status=503,
        code="model_failed",
        state="failed",
        message=_failed_message(dp, failed, r),
        row_id=failed.id,
        anthropic=True,
    )


def test_loading_no_eta(dp: DataPlane, failed: FakeModel) -> None:
    # A first load of this config has no usual load time, so no ETA (unavailable.py:222-237,
    # 329-331). ``failed`` first: it has released GPU 1 by then.
    identity = secrets.token_hex(8)
    m = dp.engines.model(
        name=_name("loading"), gpus=STATE_GPUS, health_status=503, identity=identity
    )
    try:
        port = dp.engines.start_load(m)
        dp.engines.wait_status(m, "loading")
        _wait_identity(port, identity)
        r = _ask(dp, _key(dp, m.name), m.name)
        _check(
            dp,
            r,
            asked=m.name,
            status=503,
            code="model_loading",
            state="loading",
            message=f"Model '{m.name}' is loading." + CAN_CALL,
            row_id=m.id,
            retry=LOAD_RETRY_S,
        )
    finally:
        dp.engines.unload(m, force=True)
        dp.engines.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 15)


def test_unloading(dp: DataPlane, failed: FakeModel) -> None:
    # The engine ignores SIGTERM, so a plain unload stays ``unloading`` for the grace; the
    # answer is read in it, then a force-unload ends it.
    identity = secrets.token_hex(8)
    m = dp.engines.model(
        name=_name("unloading"), gpus=STATE_GPUS, ignore_term=True, identity=identity
    )
    try:
        port = dp.engines.load(m)
        check_identity(port, identity)
        # The key first: making it is a POST, a sqlite write and a GET, kept out of the
        # 30 s ``unloading`` window, so only the one request below runs inside it.
        key = _key(dp, m.name)
        dp.engines.unload(m)
        dp.engines.wait_status(m, "unloading")
        r = _ask(dp, key, m.name)
        _check(
            dp,
            r,
            asked=m.name,
            status=503,
            code="model_loading",
            state="unloading",
            message=f"Model '{m.name}' is being unloaded." + CAN_CALL,
            row_id=m.id,
            retry=UNLOAD_RETRY_S,
        )
    finally:
        dp.engines.unload(m, force=True)
        dp.engines.wait_status(m, "pulled", timeout_s=UNLOAD_GRACE_S + 15)


def test_alias_no_target(dp: DataPlane, states: dict[str, str]) -> None:
    asked = ALIAS_NO_TARGET
    reg = _name("registered")
    r = _ask(dp, _key(dp, asked), asked)
    message = (
        f"Alias '{asked}' has no loaded target (targets: {reg} (registered))."
        f" Did you mean '{ALIAS_NAME}'?" + CAN_CALL
    )
    _check(
        dp,
        r,
        asked=asked,
        status=404,
        code="model_not_loaded",
        state="alias_no_target",
        message=message,
        row_id="",
        lmw_extra={"alias_targets": [{"name": reg, "status": "registered"}]},
    )
