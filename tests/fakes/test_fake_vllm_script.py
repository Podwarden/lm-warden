"""The fake engine's script mode: ``engine.jsonl`` playback and request recording."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys

import httpx
import pytest

from tests.fakes.fake_vllm import FakeEngine, parse_script

DEADLINE_S = 30.0
CHAT = {"model": "fake-model", "messages": [{"role": "user", "content": "hi"}]}


def _jsonl(*lines) -> str:
    return "\n".join(json.dumps(x) if not isinstance(x, str) else x for x in lines) + "\n"


def _head(status=200, ctype="text/event-stream"):
    return {"status": status, "headers": [["content-type", ctype]]}


@pytest.fixture
async def engine():
    async with FakeEngine(served_model_name="fake-model") as e:
        yield e


@pytest.fixture
async def client():
    async with httpx.AsyncClient(timeout=DEADLINE_S) as c:
        yield c


def _url(engine, path):
    return f"http://127.0.0.1:{engine.port}{path}"


async def _script(client, engine, text):
    r = await client.post(_url(engine, "/_fake/script"), content=text.encode())
    assert r.status_code == 200, r.text
    return r.json()


async def test_script_plays_writes_byte_for_byte(engine, client):
    frames = ['data: {"a":1}\n\n', ": keep-alive\n\n", "data: [DONE]\n\n"]
    text = _jsonl(
        "# a comment",
        _head(201),
        *({"write": f} for f in frames),
    )
    assert await _script(client, engine, text) == {"queued": 1}
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.status_code == 201
    assert r.headers["content-type"] == "text/event-stream"
    assert r.content == "".join(frames).encode()


async def test_write_hex_splits_utf8(engine, client):
    text = _jsonl(_head(), {"write_hex": "e2"}, {"write_hex": "82ac"})
    await _script(client, engine, text)
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.content == b"\xe2\x82\xac"


async def test_gate_holds_until_release(engine, client):
    text = _jsonl(_head(), {"write": "one\n"}, {"gate": True}, {"write": "two\n"})
    await _script(client, engine, text)
    async with client.stream("POST", _url(engine, "/v1/chat/completions"), json=CHAT) as r:
        it = r.aiter_raw()
        first = await asyncio.wait_for(it.__anext__(), DEADLINE_S)
        assert first == b"one\n"
        # The second write must not arrive before the release; prove it by
        # releasing, then reading, rather than by waiting a while.
        rel = await client.post(_url(engine, "/_fake/release"), json={"n": 1})
        assert rel.json() == {"released": 1}
        rest = b""
        async for chunk in it:
            rest += chunk
        assert rest == b"two\n"


async def test_release_before_gate_is_not_lost(engine, client):
    # Released after the script is posted (a new script shuts leftover gates) but before
    # the request reaches its gate.
    await _script(client, engine, _jsonl(_head(), {"gate": True}, {"write": "x"}))
    rel = await client.post(_url(engine, "/_fake/release"))
    assert rel.json() == {"released": 1}
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.content == b"x"


async def test_reset_before_head(engine, client):
    await _script(client, engine, _jsonl({"reset": True}))
    with pytest.raises(httpx.RemoteProtocolError):
        await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    reqs = (await client.get(_url(engine, "/_fake/requests"))).json()
    assert len(reqs) == 1


async def test_stall_sends_no_head(engine, client):
    """``{"stall": true}`` holds the connection without a head: the client's wait for the
    response start is what ends it (a short client deadline, not a timing assertion)."""
    await _script(client, engine, _jsonl({"stall": True}, _head(), {"write": "next"}))
    with pytest.raises(httpx.ReadTimeout):
        await client.post(
            _url(engine, "/v1/chat/completions"),
            json=CHAT,
            timeout=httpx.Timeout(DEADLINE_S, read=0.5),
        )
    reqs = (await client.get(_url(engine, "/_fake/requests"))).json()
    assert len(reqs) == 1
    assert await _disconnected(client, engine, 0)
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.content == b"next"


def test_parse_script_rejects_actions_after_stall():
    with pytest.raises(ValueError):
        parse_script(_jsonl({"stall": True}, {"write": "x"}))


async def test_abort_mid_stream(engine, client):
    await _script(client, engine, _jsonl(_head(), {"write": "partial"}, {"abort": True}))
    with pytest.raises(httpx.RemoteProtocolError):
        await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)


async def test_requests_recorded_with_headers_and_body(engine, client):
    body = b'{"model": "m",  "x": "\xc3\xa9"}'
    await client.post(
        _url(engine, "/v1/completions"),
        content=body,
        headers=[("X-Odd-Case", "Mixed"), ("content-type", "application/json"), ("X-Second", "2")],
    )
    reqs = (await client.get(_url(engine, "/_fake/requests"))).json()
    assert len(reqs) == 1
    rec = reqs[0]
    assert rec["method"] == "POST"
    assert rec["path"] == "/v1/completions"
    assert base64.b64decode(rec["body_b64"]) == body
    names = [k for k, _ in rec["headers"]]
    assert "X-Odd-Case" in names
    assert names.index("X-Odd-Case") < names.index("content-type") < names.index("X-Second")
    assert ["X-Odd-Case", "Mixed"] in rec["headers"]

    cleared = await client.post(_url(engine, "/_fake/requests/clear"))
    assert cleared.status_code == 200
    assert (await client.get(_url(engine, "/_fake/requests"))).json() == []


async def test_empty_queue_keeps_knob_behaviour(engine, client):
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.status_code == 200
    payload = r.json()
    assert payload["object"] == "chat.completion"
    assert payload["choices"][0]["message"]["role"] == "assistant"
    # An empty body clears whatever was queued.
    await _script(client, engine, _jsonl(_head(), {"write": "q"}))
    assert await _script(client, engine, "") == {"queued": 0}
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.json()["object"] == "chat.completion"


async def test_two_responses_queued_pop_in_order(engine, client):
    text = _jsonl(
        _head(200, "text/plain"),
        {"write": "first"},
        _head(202, "text/plain"),
        {"write": "second"},
    )
    assert await _script(client, engine, text) == {"queued": 2}
    r1 = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    r2 = await client.post(_url(engine, "/v1/completions"), json=CHAT)
    assert (r1.status_code, r1.content) == (200, b"first")
    assert (r2.status_code, r2.content) == (202, b"second")
    r3 = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r3.json()["object"] == "chat.completion"


async def test_other_routes_ignore_the_queue(engine, client):
    await _script(client, engine, _jsonl(_head(), {"write": "x"}))
    assert (await client.get(_url(engine, "/health"))).status_code == 200
    assert (await client.get(_url(engine, "/v1/models"))).json()["data"][0]["id"] == "fake-model"
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.content == b"x"


async def test_bad_script_is_a_400_and_keeps_the_old_queue(engine, client):
    await _script(client, engine, _jsonl(_head(), {"write": "keep"}))
    r = await client.post(_url(engine, "/_fake/script"), content=b'{"write": "no head"}\n')
    assert r.status_code == 400
    r = await client.post(_url(engine, "/v1/chat/completions"), json=CHAT)
    assert r.content == b"keep"


def test_parse_script_rejects_lines_after_terminal_action():
    with pytest.raises(ValueError):
        parse_script(_jsonl(_head(), {"abort": True}, {"write": "x"}))


async def test_port_zero_prints_the_real_port():
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.fakes.fake_vllm",
        "--port",
        "0",
        stdout=subprocess.PIPE,
    )
    try:
        line = await asyncio.wait_for(proc.stdout.readline(), DEADLINE_S)
        port = int(line.decode().split("listening on 127.0.0.1:")[1].split(",")[0])
        assert port > 0
        async with httpx.AsyncClient(timeout=DEADLINE_S) as c:
            r = await c.get(f"http://127.0.0.1:{port}/health")
            assert r.status_code == 200
    finally:
        proc.terminate()
        await proc.wait()


async def test_identity_echoes_the_instance_token(client):
    """GET /_fake/identity answers the token the engine was started with (none: null), so a
    harness can tell its own engine from another server's on the same port."""
    async with FakeEngine(served_model_name="fake-model", identity="tok-1") as e:
        r = await client.get(_url(e, "/_fake/identity"))
        assert r.status_code == 200
        assert r.json() == {"identity": "tok-1"}
    async with FakeEngine(served_model_name="fake-model") as e:
        assert (await client.get(_url(e, "/_fake/identity"))).json() == {"identity": None}


async def _disconnected(client, engine, index: int) -> bool:
    """Polls (30 s) until request ``index``'s record says its connection closed."""
    deadline = asyncio.get_running_loop().time() + DEADLINE_S
    while True:
        reqs = (await client.get(_url(engine, "/_fake/requests"))).json()
        if reqs[index]["disconnected"]:
            return True
        if asyncio.get_running_loop().time() > deadline:
            return False
        await asyncio.sleep(0.05)


async def test_hang_marks_the_request_disconnected_when_the_client_closes(engine, client):
    await _script(client, engine, _jsonl(_head(), {"write": "one\n"}, {"hang": True}))
    reqs = (await client.get(_url(engine, "/_fake/requests"))).json()
    assert reqs == []
    async with httpx.AsyncClient(timeout=DEADLINE_S) as c2:
        async with c2.stream("POST", _url(engine, "/v1/chat/completions"), json=CHAT) as r:
            async for chunk in r.aiter_raw():
                assert chunk == b"one\n"
                break
            first = (await client.get(_url(engine, "/_fake/requests"))).json()
            assert first[0]["disconnected"] is False
    assert await _disconnected(client, engine, 0)


async def test_new_script_shuts_leftover_gates(engine, client):
    await client.post(_url(engine, "/_fake/release"), json={"n": 2})
    await _script(client, engine, _jsonl(_head(), {"write": "a"}, {"gate": True}, {"write": "b"}))
    async with client.stream("POST", _url(engine, "/v1/chat/completions"), json=CHAT) as r:
        it = r.aiter_raw()
        assert await it.__anext__() == b"a"
        await client.post(_url(engine, "/_fake/release"))
        assert b"".join([c async for c in it]) == b"b"
