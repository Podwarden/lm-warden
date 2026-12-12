"""Request-history rows, pinned column by column against today's Python.

One row per request (``app/stats/request_history.py:79-165`` ``_COLUMNS``, ``473-500``), its id
the ``X-LMW-Request-Id`` value, written in batches every 1 s (``448``). Every golden case's
``history.json`` holds the normalised rows of its steps. The golden tests compare that file as
bytes; here each row is compared column by column, so a failure names every column that moved.
The recordings are the golden tests' own (``harness.recorded_case``): this module runs after
them on each server (``conftest.READERS``) and plays a case only when run on its own.

The prompt count's two paths each get a pinned row: ``contract-v1`` carries the ``_tokenizer/``
WordLevel files, so a reply with no engine usage counts its prompt with them
(``routes.py:2078``); a model without tokenizer files, whose engine answers no ``/tokenize``,
gets ``max(1, len(text) // 4)`` (``tokenizers.py:124-125``), pinned in test_count_tokens.py,
where that model is loaded.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import DATAPLANE, case_names, load_case
from tests.contract.v1.harness import (
    CHARS_PER_TOKEN,
    CLIENT_TIMEOUT_S,
    MODEL_NAME,
    DataPlane,
    cases_on,
    engine_script,
    history_row,
    make_key,
    recorded_case,
    send_step,
    table_columns,
    tokenizer,
)
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]


def _golden(case: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = json.loads((DATAPLANE / case / "history.json").read_text("utf-8"))
    return rows


def _rows_now(dp: DataPlane, case: str) -> list[dict[str, Any]]:
    rec = recorded_case(dp, case, load_models=True)
    rows: list[dict[str, Any]] = json.loads(normalise(rec, load_case(case))["history.json"])
    return rows


def _column_diffs(case: str, want: list[dict[str, Any]], got: list[dict[str, Any]]) -> list[str]:
    """Every column that differs, per row; ``[]`` when the rows are equal."""
    if len(want) != len(got):
        return [f"{case}: {len(got)} history rows, the golden has {len(want)}"]
    out: list[str] = []
    for i, (w, g) in enumerate(zip(want, got, strict=True)):
        for col in sorted(set(w) | set(g)):
            if col not in g:
                out.append(f"{case} row {i}: column {col} missing (golden {w[col]!r})")
            elif col not in w:
                out.append(f"{case} row {i}: column {col} not in the golden (now {g[col]!r})")
            elif w[col] != g[col]:
                out.append(f"{case} row {i}: {col}: golden {w[col]!r}, now {g[col]!r}")
    return out


def _check(dp: DataPlane, case: str) -> None:
    diffs = _column_diffs(case, _golden(case), _rows_now(dp, case))
    assert diffs == [], "\n".join(diffs)


@pytest.mark.parametrize("case", cases_on("main"))
def test_history_row(dp: DataPlane, case: str) -> None:
    _check(dp, case)


@pytest.mark.parametrize("case", cases_on("tuned"))
def test_history_row_tuned(tuned_dp: DataPlane, case: str) -> None:
    _check(tuned_dp, case)


def test_history_has_every_column(dp: DataPlane) -> None:
    """The goldens hold every ``request_history`` column: a migration that adds one fails here
    until the goldens are recorded again."""
    columns = set(table_columns(dp, "request_history"))
    assert columns, "request_history has no columns"
    seen = 0
    for case in case_names():
        for i, row in enumerate(_golden(case)):
            seen += 1
            assert set(row) == columns, (
                f"{case} row {i}: missing {sorted(columns - set(row))}, "
                f"extra {sorted(set(row) - columns)}"
            )
    assert seen, "no golden history rows"


def test_prompt_tokens_wordlevel() -> None:
    """``chat_json_no_usage``: no engine usage, so the row's ``prompt_tokens`` is the proxy's
    own count over ``_extract_prompt`` (``routes.py:247-263``) with the ``_tokenizer/`` files,
    not the character estimate (the two differ for this text). It reads the golden only: the
    live row is compared with it by ``test_history_row[chat_json_no_usage]``."""
    case = "chat_json_no_usage"
    messages = load_case(case).steps[0]["body"]["messages"]
    text = "\n".join(m["content"] for m in messages)
    tok = tokenizer()
    want = len(tok.encode(text).ids)
    estimate = max(1, len(text) // CHARS_PER_TOKEN)
    assert want != estimate, f"{text!r}: the WordLevel count equals the estimate; pick another case"
    (row,) = _golden(case)
    assert row["prompt_tokens"] == want, (row["prompt_tokens"], want, estimate)


#: ``test_completion_tokens_wordlevel``'s stream, as ``(channel, text)`` per frame: reasoning,
#: then a tool call's name and arguments, no usage frame. The proxy joins the texts in frame
#: order with nothing between them (``routes.py:3700,3744``): ``"a bcgetx."``, 3 WordLevel
#: tokens (``a``, ``bcgetx``, ``.``), where the estimate is 2 and a space-joined text 6.
INLINE_FRAMES = [("reasoning", "a b"), ("reasoning", "c"), ("name", "get"), ("arguments", "x.")]


def _frame(channel: str, text: str) -> str:
    delta: dict[str, Any]
    if channel == "reasoning":
        delta = {"reasoning_content": text}
    else:
        fn = {"name": text, "arguments": ""} if channel == "name" else {"arguments": text}
        call: dict[str, Any] = {"index": 0, "function": fn}
        if channel == "name":
            call.update({"id": "call_fake_inline", "type": "function"})
        delta = {"tool_calls": [call]}
    chunk = {
        "id": "chatcmpl-fake-inline",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": None}],
    }
    return "data: " + json.dumps(chunk, separators=(",", ":")) + "\n\n"


def test_completion_tokens_wordlevel(dp: DataPlane) -> None:
    """A stream with no usage frame whose completion text the tokenizer and the estimate
    count differently: the row's ``completion_tokens`` is the tokenizer's count of the
    reasoning and tool-call texts joined in frame order (``_parse_sse_frame``'s ``extra``)."""
    tok = tokenizer()
    texts = [t for _, t in INLINE_FRAMES]
    joined = "".join(texts)
    want = len(tok.encode(joined).ids)
    estimate = max(1, len(joined) // CHARS_PER_TOKEN)
    spaced = len(tok.encode(" ".join(texts)).ids)
    assert (
        tok.token_to_id("bcgetx") is None
    ), "a case text added 'bcgetx' to the vocabulary; pick another joined word"
    assert len({want, estimate, spaced}) == 3, (want, estimate, spaced)

    writes = [_frame(c, t) for c, t in INLINE_FRAMES] + ["data: [DONE]\n\n"]
    script = "\n".join(
        [json.dumps({"status": 200, "headers": [["content-type", "text/event-stream"]]})]
        + [json.dumps({"write": w}) for w in writes]
    )
    engine_script(dp, script)
    key = make_key(dp, "history inline completion count")
    step = {
        "method": "POST",
        "path": "/v1/chat/completions",
        "body": {
            "model": MODEL_NAME,
            "stream": True,
            "messages": [{"role": "user", "content": "case inline_completion: count me"}],
        },
    }
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as c:
        got = send_step(c, key, step)
    assert got.status == 200, (got.status, got.body)
    assert got.body == "".join(writes).encode(), got.body
    assert got.request_id, got.headers
    row = history_row(dp, got.request_id)
    assert row["completion_tokens"] == want, (row["completion_tokens"], want, estimate, spaced)
