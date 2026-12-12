"""/v1/messages/count_tokens, pinned against today's Python.

The route (``app/proxy/routes_messages.py:279-303``) translates the body as ``/v1/messages``
does, joins what costs prompt tokens (``count_text``, ``messages_translate.py:343-357``) and
counts it with the served model's own tokenizer (``TokenizerCache.count``, ``tokenizers.py:225``).
With no tokenizer it asks the engine's ``/tokenize``, and when that fails too it answers the
character estimate ``max(1, len(text) // 4)`` (``_CHARS_PER_TOKEN``, ``tokenizers.py:124-125``).

``contract-v1`` carries the ``_tokenizer/`` files in its snapshot. ``notok_model`` is a second
model, ``contract-v1-notok``, loaded on GPU 1 with none and an engine that answers no
``/tokenize``, and force-unloaded at the end of this module so that GPU 1 is free for what runs
next. No test here imports ``app/`` code: it goes at S2-14, and these tests stay.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.test_engine_spawn import FakeModel
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import (
    CHARS_PER_TOKEN,
    CLIENT_TIMEOUT_S,
    NOTOK_NAME,
    DataPlane,
    Switcher,
    engine_script,
    extra_engine_port,
    extra_model,
    history_row,
    make_key,
    recorded_case,
    send_step,
)
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

TOK_CASE = "count_tokens_tok"
NOTOK_CASE = "count_tokens_notok"


@pytest.fixture(scope="module")
def notok_model(dataplanes: Switcher) -> Iterator[FakeModel]:
    """``contract-v1-notok`` on the main server's GPU 1, without tokenizer files."""
    with extra_model(dataplanes.get("main"), NOTOK_NAME) as model:
        yield model


def _text(case: str) -> str:
    """The case's single text block: what count_text joins for a one-message body."""
    msgs = load_case(case).steps[0]["body"]["messages"]
    assert len(msgs) == 1 and isinstance(msgs[0]["content"], str), msgs
    text: str = msgs[0]["content"]
    return text


def _count(dp: DataPlane, case: str, **step_extra: Any) -> httpx.Response:
    """Sends the case's step on a fresh key (``step_extra`` overrides step fields)."""
    spec = load_case(case)
    key = make_key(dp, f"named {case}"[:64])
    step = {**spec.steps[0], **step_extra}
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as c:
        s = send_step(c, key, step)
    return httpx.Response(s.status, headers=s.headers, content=s.body)


@pytest.mark.parametrize("case", case_names("count_tokens_"))
def test_golden(dp: DataPlane, notok_model: FakeModel, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    assert set(spec.models) <= {NOTOK_NAME}, f"{case} needs {spec.models}; this module loads notok"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)


def test_count_tokens_uses_tokenizer(dp: DataPlane) -> None:
    text = _text(TOK_CASE)
    r = _count(dp, TOK_CASE)
    assert r.status_code == 200, (r.status_code, r.text)
    n = r.json()["input_tokens"]
    estimate = max(1, len(text) // CHARS_PER_TOKEN)
    assert n != estimate, (
        f"input_tokens {n} is the character estimate of {text!r}: the tokenizer did not load. "
        "The snapshot files are not where from_pretrained reads them: check VW_HF_CACHE_DIR "
        "(app/config.py:336) against the harness's snapshot path"
    )


def test_count_tokens_fallback_char_estimate(dp: DataPlane, notok_model: FakeModel) -> None:
    text = _text(NOTOK_CASE)
    r = _count(dp, NOTOK_CASE)
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json() == {"input_tokens": max(1, len(text) // CHARS_PER_TOKEN)}, text


def test_count_tokens_x_api_key_and_unknown_model(dp: DataPlane) -> None:
    ok = _count(dp, TOK_CASE, auth="x-api-key")
    assert ok.status_code == 200, (ok.status_code, ok.text)
    assert set(ok.json()) == {"input_tokens"} and isinstance(ok.json()["input_tokens"], int)

    body = json.loads(json.dumps(load_case(TOK_CASE).steps[0]["body"]))
    body["model"] = "contract-v1-missing"
    missing = _count(dp, TOK_CASE, body=body)
    assert missing.status_code == 404, (missing.status_code, missing.text)
    got = missing.json()
    assert got["type"] == "error", got
    assert got["error"]["type"] == "not_found_error", got
    assert isinstance(got.get("lmw"), dict), got


def test_history_prompt_tokens_char_estimate(dp: DataPlane, notok_model: FakeModel) -> None:
    """The history row's other prompt-count path: a chat on ``contract-v1-notok`` (no tokenizer
    files) whose engine reply has no usage. Both counts are ``max(1, len(text) // 4)``: the
    prompt over ``_extract_prompt`` (``routes.py:247-263``, ``2078``), the completion over the
    reply's content (``4067-4103``). Pinned here, where the model is loaded."""
    prompt = "case history_notok: count these words by characters"
    reply = "Seventeen characters or so"
    body = {
        "id": "chatcmpl-fake-notok",
        "object": "chat.completion",
        "created": 1700000000,
        "model": NOTOK_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ],
    }
    script = "\n".join(
        [
            json.dumps({"status": 200, "headers": [["content-type", "application/json"]]}),
            json.dumps({"write": json.dumps(body, separators=(",", ":"))}),
        ]
    )
    engine_script(dp, script, port=extra_engine_port(notok_model))
    key = make_key(dp, "history notok estimate")
    step = {
        "method": "POST",
        "path": "/v1/chat/completions",
        "body": {"model": NOTOK_NAME, "messages": [{"role": "user", "content": prompt}]},
    }
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as c:
        s = send_step(c, key, step)
    assert s.status == 200, (s.status, s.body)
    assert s.request_id, s.headers
    row = history_row(dp, s.request_id)
    assert (row["model"], row["prompt_tokens"], row["completion_tokens"]) == (
        NOTOK_NAME,
        max(1, len(prompt) // CHARS_PER_TOKEN),
        max(1, len(reply) // CHARS_PER_TOKEN),
    ), row
