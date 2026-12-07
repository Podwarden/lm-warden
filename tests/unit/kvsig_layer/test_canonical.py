"""LM Warden's layer over kvsig's canonical form.

The canonical rules (dialects, loose/1, the size cap) belong to kvsig and are pinned
by its vectors (``test_vectors_pinned.py``). Here: what the layer adds, and the
claim that matters to LM Warden: the same conversation through its three API
dialects (chat, Messages, Responses; all translated to chat before hashing) gets
the same ids.
"""

from typing import Any

import kvsig
import pytest

from app.kvsig_layer.canonical import (
    HEAD_ROLES,
    boilerplate_chars,
    canon_json,
    canon_message,
    canonicalize,
    loose_message,
    loose_text,
    tool_chars,
)
from app.kvsig_layer.ids import ids_for
from app.kvsig_layer.keys import NetworkKey
from app.proxy.messages_schemas import MessagesRequest
from app.proxy.messages_translate import to_openai_request as messages_to_oai
from app.proxy.responses_schemas import ResponsesRequest
from app.proxy.responses_translate import to_openai_request as responses_to_oai
from tests.conftest import cpu_seconds

KEY = NetworkKey(1, b"k" * 32)

# key order as the Anthropic and Responses translators emit it
TOOL = {
    "type": "function",
    "function": {
        "name": "ls",
        "parameters": {"type": "object", "properties": {"p": {"type": "string"}}},
        "description": "list",
    },
}


def _canon(body: dict[str, Any]):
    c = canonicalize(body)
    assert c is not None
    return c


def _ids(body: dict[str, Any]):
    return ids_for(_canon(body), KEY, b"")


def test_same_conversation_three_apis_same_ids():
    chat = {
        "model": "m",
        "tools": [TOOL],
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "ok",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "ls", "arguments": '{"p": "/"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
            {"role": "user", "content": "thanks"},
        ],
    }
    anth = MessagesRequest.model_validate(
        {
            "model": "m",
            "max_tokens": 10,
            "system": "S",
            "tools": [
                {
                    "name": "ls",
                    "description": "list",
                    "input_schema": TOOL["function"]["parameters"],
                }
            ],
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "ok"},
                        {"type": "tool_use", "id": "toolu_9", "name": "ls", "input": {"p": "/"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_9", "content": "out"}
                    ],
                },
                {"role": "user", "content": "thanks"},
            ],
        }
    )
    resp = ResponsesRequest.model_validate(
        {
            "model": "m",
            "instructions": "S",
            "tools": [
                {
                    "type": "function",
                    "name": "ls",
                    "description": "list",
                    "parameters": TOOL["function"]["parameters"],
                }
            ],
            "input": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ok"},
                {
                    "type": "function_call",
                    "call_id": "fc_7",
                    "name": "ls",
                    "arguments": '{"p":"/"}',
                },
                {"type": "function_call_output", "call_id": "fc_7", "output": "out"},
                {"role": "user", "content": "thanks"},
            ],
        }
    )
    ids = _ids(chat)
    assert ids == _ids(messages_to_oai(anth)) == _ids(responses_to_oai(resp).oai)


def test_three_apis_two_tool_calls():
    chat = {
        "model": "m",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"n":1}'},
                    },
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "g", "arguments": '{"n":2}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "ra"},
            {"role": "tool", "tool_call_id": "b", "content": "rb"},
        ],
    }
    anth = MessagesRequest.model_validate(
        {
            "model": "m",
            "max_tokens": 5,
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "f", "input": {"n": 1}},
                        {"type": "tool_use", "id": "t2", "name": "g", "input": {"n": 2}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ra"},
                        {"type": "tool_result", "tool_use_id": "t2", "content": "rb"},
                    ],
                },
            ],
        }
    )
    resp = ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": [
                {"role": "user", "content": "go"},
                {"type": "function_call", "call_id": "x", "name": "f", "arguments": '{"n":1}'},
                {"type": "function_call", "call_id": "y", "name": "g", "arguments": '{"n":2}'},
                {"type": "function_call_output", "call_id": "x", "output": "ra"},
                {"type": "function_call_output", "call_id": "y", "output": "rb"},
            ],
        }
    )
    a = _canon(chat)
    assert _ids(chat) == _ids(messages_to_oai(anth)) == _ids(responses_to_oai(resp).oai)
    assert [p["ref"] for p in a.messages[1]["parts"]] == [0, 1]


# -- the layer's own adapters ---------------------------------------------------


def test_canonicalize_is_kvsig_openai_chat() -> None:
    body = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]}
    assert canonicalize(body) == kvsig.canonicalize(body, "openai.chat")
    assert HEAD_ROLES == ("system", "developer")


def test_unreadable_body_returns_none_never_raises() -> None:
    for bad in (None, [], "x", {}, {"messages": "x"}, {"prompt": "hi"}):
        assert canonicalize(bad) is None


def test_the_cap_is_max_chain_bytes_of_canonical_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.cache_obs import canonical as chain

    body = {"messages": [{"role": "user", "content": "x" * 5000}]}
    assert canonicalize(body) is not None
    monkeypatch.setattr(chain, "MAX_CHAIN_BYTES", 1000)
    assert canonicalize(body) is None


def test_only_the_leading_system_run_is_the_head() -> None:
    c = _canon(
        {
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "developer", "content": "D"},
                {"role": "user", "content": "u"},
                {"role": "system", "content": "late"},
            ]
        }
    )
    assert [m["role"] for m in c.head] == ["system", "developer"]
    assert [m["role"] for m in c.messages] == ["user", "system"]


def test_canon_message_is_the_message_canonicalised_alone() -> None:
    m = canon_message({"role": "tool", "tool_call_id": "x", "content": "r"})
    assert m is not None and m["parts"][0] == {
        "t": "tool_result",
        "ref": -1,
        "parts": [{"t": "text", "v": "r"}],
    }
    sysm = canon_message({"role": "system", "content": "S"})
    assert sysm is not None and sysm["role"] == "system"
    assert canon_message("junk") is not None  # an opaque message, as kvsig reads it


def test_loose_message_and_loose_text_follow_loose_1() -> None:
    m = {
        "role": "user",
        "parts": [{"t": "text", "v": "a  <system-reminder>x</system-reminder>b\n2026-11-02\nc"}],
    }
    assert loose_message(m)["parts"] == [{"t": "text", "v": "a b c"}]
    assert loose_text("  a \n b ") == "a b"
    assert loose_text("<system-reminder>only</system-reminder>") == ""
    assert (
        loose_message({"role": "assistant", "parts": [{"t": "reasoning", "v": "r"}]})["parts"] == []
    )


def test_tool_chars_counts_the_definition_not_the_envelope() -> None:
    c = _canon(
        {
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "ab", "description": "cde"}}],
        }
    )
    assert tool_chars(c.tools[0]) > len("abcde") - 1
    assert tool_chars("not a tool") == 0


def test_canon_json_is_sorted_compact_utf8() -> None:
    assert canon_json({"b": 1, "a": "\u00e9"}) == '{"a":"\u00e9","b":1}'.encode()


def test_an_assistant_reply_canonicalised_alone_equals_it_in_context() -> None:
    chat = {
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"n":1}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "ra"},
        ]
    }
    c = _canon(chat)
    assert canon_message(chat["messages"][1]) == c.messages[1]


# -- sessions redesign: boilerplate size ------------------------------------


def test_boilerplate_chars_counts_blocks_and_date_lines():
    v = "a<system-reminder>xx</system-reminder>b\n2026-10-27\nc<ENVIRONMENT_CONTEXT>y</environment_context>"
    assert boilerplate_chars(v) == (
        len("<system-reminder>xx</system-reminder>")
        + len("2026-10-27")
        + len("<ENVIRONMENT_CONTEXT>y</environment_context>")
    )


def test_boilerplate_chars_zero_without_tags_or_dates():
    assert boilerplate_chars("plain text") == 0


def test_boilerplate_chars_unclosed_tag_is_linear():
    assert boilerplate_chars("<system-reminder>x" * 16000) == 0
    cpu = cpu_seconds(lambda: boilerplate_chars("<system-reminder>x" * 16000))
    assert cpu < 0.5, cpu
