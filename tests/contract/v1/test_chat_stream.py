"""/v1/chat/completions with a client stream, pinned against today's Python.

The golden cases (``chat_stream_*`` on the main server, ``tuned_*`` on the tuned one) pin the
bytes, headers, engine bodies and history rows. Python yields the engine's chunks as they arrive
(``routes.py:3579-3591``): no re-framing, no usage stripping, no keep-alive of its own. The
headers are the engine's ``content-type``, ``X-LMW-Request-Id`` and ``X-LMW-Prompt-Shaping``
(``3860-3868``). An idle engine ends the stream (``1536-1555``), a stall before the head is a 504
(``3358-3368``), and a runaway trip appends a terminal chunk and ``[DONE]`` (``900-921``,
``3799-3804``).

The named tests pin what a golden cannot: that frames are not buffered (proven with engine
gates, never with durations), that a client disconnect is recorded and leaves the model
serving, and that two concurrent streams do not cross.
"""

from __future__ import annotations

import copy
import json
import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import (
    CLIENT_TIMEOUT_S,
    DEADLINE_S,
    MODEL_NAME,
    DataPlane,
    Key,
    engine_requests,
    engine_script,
    history_row,
    make_key,
    recorded_case,
    release,
    send_step,
    wait_engine_disconnected,
)
from tests.contract.v1.normalise import normalise
from tests.contract.v1.test_goldens_smoke import CASE as SMOKE_CASE
from tests.contract.v1.test_goldens_smoke import test_chat_stream_basic as _smoke_test

pytestmark = [pytest.mark.contract, needs_lmw]

SSE_HEAD = {"status": 200, "headers": [["content-type", "text/event-stream; charset=utf-8"]]}
DONE = b"data: [DONE]\n\n"


#: test_goldens_smoke.py owns chat_stream_basic (imported, so removing or renaming it breaks
#: this module rather than silently dropping the golden). A case is played once per server: a
#: second play of the same prompt finds the first in the prefix index, so its history row's
#: reusable_tokens differ (app/cache_obs/record.py), and the golden would not match.
SMOKE = SMOKE_CASE
assert callable(_smoke_test) and SMOKE in case_names("chat_stream_"), SMOKE


@pytest.mark.parametrize("case", [c for c in case_names("chat_stream_") if c != SMOKE])
def test_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)


@pytest.mark.parametrize("case", case_names("tuned_"))
def test_golden_tuned(tuned_dp: DataPlane, case: str) -> None:
    """The tuned server's cases (runaway enforce, a 5 s upstream idle limit). A separate test
    from ``test_golden`` because a test uses one server fixture, and the tuned ones run last."""
    spec = load_case(case)
    assert spec.server == "tuned", f"{case} names server {spec.server!r}; this test runs on tuned"
    diffs = compare(case, normalise(recorded_case(tuned_dp, case), spec))
    assert diffs == [], "\n".join(diffs)


# --- helpers for the named tests --------------------------------------------------------------


def _frame(cid: str, delta: dict[str, Any], finish: str | None = None) -> bytes:
    ev = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}],
    }
    return b"data: " + json.dumps(ev, separators=(",", ":")).encode() + b"\n\n"


def _usage(cid: str, prompt: int, completion: int) -> bytes:
    ev = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": MODEL_NAME,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt,
            "total_tokens": prompt + completion,
            "completion_tokens": completion,
        },
    }
    return b"data: " + json.dumps(ev, separators=(",", ":")).encode() + b"\n\n"


def _script(*responses: list[dict[str, Any]]) -> str:
    """``engine.jsonl`` text: each response is its head line and action lines."""
    return "".join(json.dumps(line) + "\n" for r in responses for line in r)


def _response(segments: list[bytes]) -> list[dict[str, Any]]:
    """A streamed response whose segments are separated by gates."""
    lines: list[dict[str, Any]] = [SSE_HEAD]
    for i, seg in enumerate(segments):
        if i:
            lines.append({"gate": True})
        lines.append({"write": seg.decode("utf-8")})
    return lines


def _chat_body(name: str, text: str) -> bytes:
    body = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": f"case {name}: {text}"}],
        "stream": True,
    }
    return json.dumps(body, separators=(",", ":")).encode()


class _Reader:
    """One client stream on its own thread. Every raw chunk (or the end, or an error) goes to
    ``events`` as ``(name, item)``, so the test waits on a queue with a deadline: no sleep."""

    def __init__(
        self, dp: DataPlane, key: Key, name: str, body: bytes, events: queue.Queue
    ) -> None:
        self.name = name
        self.events = events
        self.status: int | None = None
        self.request_id: str | None = None
        self.buf = bytearray()
        self.done = False
        self._args = (dp, key, body)
        self._thread = threading.Thread(target=self._run, name=f"stream-{name}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def join(self) -> None:
        self._thread.join(timeout=CLIENT_TIMEOUT_S)

    def _run(self) -> None:
        dp, key, body = self._args
        try:
            with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as c:
                headers = {**key.headers, "Content-Type": "application/json"}
                with c.stream("POST", "/v1/chat/completions", headers=headers, content=body) as r:
                    self.status = r.status_code
                    self.request_id = r.headers.get("x-lmw-request-id")
                    for chunk in r.iter_raw():
                        self.events.put((self.name, chunk))
            self.events.put((self.name, None))
        except BaseException as exc:  # noqa: BLE001 - reported to the test thread
            self.events.put((self.name, exc))


def _pump(events: queue.Queue, readers: dict[str, _Reader], until: Any, what: str) -> None:
    """Feeds ``events`` into the readers' buffers until ``until()`` holds; fails with ``what``
    when nothing new arrives for 30 s, naming the bytes each stream had."""
    while not until():
        try:
            name, item = events.get(timeout=DEADLINE_S)
        except queue.Empty:
            seen = {n: bytes(r.buf) for n, r in readers.items()}
            raise AssertionError(
                f"{what} (nothing for {DEADLINE_S:.0f} s; received: {seen!r})"
            ) from None
        if isinstance(item, BaseException):
            raise AssertionError(f"stream {name} failed: {item!r}") from item
        if item is None:
            readers[name].done = True
        else:
            readers[name].buf += item


@contextmanager
def _gates_released_on_failure(dp: DataPlane, total: int, released: list[int]) -> Iterator[None]:
    """On a failure, opens the gates the test did not, so no engine handler is left waiting at
    one to swallow a later test's release."""
    try:
        yield
    finally:
        left = total - released[0]
        if left > 0:
            release(dp, left)


# --- named tests --------------------------------------------------------------------------------


def test_frames_not_buffered(dp: DataPlane) -> None:
    """Five frames, each followed by an engine gate. A gate is released only once the frame
    before it has reached the client, so a frame the proxy held back would never arrive: the
    engine is blocked until it does. Ordering is proven by the gates, not by any duration."""
    name = "test_frames_not_buffered"
    cid = "chatcmpl-fake-unbuffered"
    frames = [_frame(cid, {"content": f"part{k}"}) for k in range(1, 6)]
    tail = _frame(cid, {"content": ""}, "stop") + DONE
    script: list[dict[str, Any]] = [SSE_HEAD]
    for f in frames:
        script += [{"write": f.decode()}, {"gate": True}]
    script.append({"write": tail.decode()})
    key = make_key(dp, f"case {name}")
    engine_requests(dp, clear=True)
    engine_script(dp, _script(script))

    events: queue.Queue = queue.Queue()
    reader = _Reader(dp, key, name, _chat_body(name, "five gated frames"), events)
    readers = {name: reader}
    released = [0]
    with _gates_released_on_failure(dp, len(frames), released):
        reader.start()
        want = b""
        for k, f in enumerate(frames, 1):
            want += f
            size = len(want)
            _pump(
                events,
                readers,
                lambda size=size: len(reader.buf) >= size,
                f"frame {k} not delivered before the engine sent {k + 1}",
            )
            assert bytes(reader.buf) == want, (k, bytes(reader.buf))
            release(dp)
            released[0] += 1
        _pump(events, readers, lambda: reader.done, "the stream did not end after the last gate")
    reader.join()
    assert reader.status == 200
    assert bytes(reader.buf) == b"".join(frames) + tail


def test_client_disconnect_mid_stream(dp: DataPlane) -> None:
    """Review Focus 2: the engine sends two frames and then hangs; the client closes after the
    first. The request still gets its history row, and the model serves the next request."""
    name = "test_client_disconnect_mid_stream"
    cid = "chatcmpl-fake-disconnect"
    f1 = _frame(cid, {"role": "assistant", "content": "first"})
    f2 = _frame(cid, {"content": " second"})
    key = make_key(dp, f"case {name}")
    engine_requests(dp, clear=True)
    engine_script(
        dp, _script([SSE_HEAD, {"write": f1.decode()}, {"write": f2.decode()}, {"hang": True}])
    )
    got = bytearray()
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as c:
        with c.stream(
            "POST",
            "/v1/chat/completions",
            headers={**key.headers, "Content-Type": "application/json"},
            content=_chat_body(name, "disconnect after one frame"),
        ) as r:
            assert r.status_code == 200
            request_id = r.headers.get("x-lmw-request-id")
            for chunk in r.iter_raw():
                got += chunk
                if len(got) >= len(f1):
                    break
        # Leaving both blocks closes the connection mid-stream.
    assert bytes(got[: len(f1)]) == f1
    assert request_id, "no X-LMW-Request-Id on the stream"
    row = history_row(dp, request_id)
    assert row["id"] == request_id
    assert row["token_id"] == key.id
    # The row is written although the stream never finished: no finish_reason, since no
    # finish frame reached the proxy. ``orphan`` and ``completion_tokens`` are not pinned: they
    # depend on whether the second frame was read before Starlette saw the disconnect (the
    # throttled is_disconnected poll at routes.py:3618-3628 sets orphan only on that path).
    assert row["finish_reason"] is None, {
        k: row[k] for k in ("finish_reason", "orphan", "completion_tokens", "reply_chars")
    }
    # The proxy closed its engine connection: the fake's hung handler saw the close.
    wait_engine_disconnected(dp, 0)
    assert len(engine_requests(dp, clear=True)) == 1

    # The model still serves: chat_json_basic's request is answered with its script. Its
    # message is made unique, so this test and that case's golden never share a prefix
    # (either may run first).
    basic = load_case("chat_json_basic")
    request = copy.deepcopy(basic.steps[0])
    request["body"]["messages"][0]["content"] = f"case {name}: the next request is served"
    engine_script(dp, basic.script)
    nxt = make_key(dp, f"case {name} next")
    with httpx.Client(base_url=dp.base, timeout=CLIENT_TIMEOUT_S) as c:
        step = send_step(c, nxt, request)
    want = json.loads(basic.script.splitlines()[-1])["write"].encode()
    assert (step.status, step.body) == (200, want)


def test_two_streams_do_not_cross(dp: DataPlane) -> None:
    """Review Focus 3: two queued responses with gates, two client streams on threads, both
    open at once. Each release lets exactly one engine response past one gate; each client must
    get its own script's bytes, and each request its own history row."""
    name = "test_two_streams_do_not_cross"
    scripts: dict[str, list[bytes]] = {}
    completion = {"a": 3, "b": 5}
    for s in ("a", "b"):
        cid = f"chatcmpl-fake-stream-{s}"
        scripts[s] = [
            _frame(cid, {"role": "assistant", "content": f"{s}1"}),
            _frame(cid, {"content": f" {s}2"}),
            _frame(cid, {"content": f" {s}3"}, "stop") + _usage(cid, 13, completion[s]) + DONE,
        ]
    key = make_key(dp, f"case {name}")
    engine_requests(dp, clear=True)
    engine_script(dp, _script(_response(scripts["a"]), _response(scripts["b"])))

    events: queue.Queue = queue.Queue()
    readers = {s: _Reader(dp, key, s, _chat_body(name, f"stream {s}"), events) for s in ("a", "b")}

    def segments(s: str) -> int:
        """How many of stream ``s``'s gated segments it has received whole."""
        buf, n, size = bytes(readers[s].buf), 0, 0
        for seg in scripts[s]:
            size += len(seg)
            if len(buf) < size:
                break
            n += 1
        return n

    gates = sum(len(v) - 1 for v in scripts.values())
    released = [0]
    order: list[str] = []
    with _gates_released_on_failure(dp, gates, released):
        # a first, so the engine pops response a for it; then b, while a waits at its gate.
        readers["a"].start()
        _pump(events, readers, lambda: segments("a") == 1, "stream a's first frame")
        readers["b"].start()
        _pump(events, readers, lambda: segments("b") == 1, "stream b's first frame")
        for i in range(1, gates + 1):
            before = {s: segments(s) for s in readers}
            release(dp)
            released[0] += 1
            _pump(
                events,
                readers,
                lambda i=i: sum(segments(s) for s in readers) == 2 + i,
                f"release {i}: no stream got its next segment (order so far {order})",
            )
            order += [s for s in readers if segments(s) > before[s]]
        _pump(
            events,
            readers,
            lambda: all(r.done for r in readers.values()),
            "the streams did not end after the last gate",
        )
    for r in readers.values():
        r.join()
    for s, r in readers.items():
        assert r.status == 200, (s, r.status)
        assert bytes(r.buf) == b"".join(scripts[s]), (s, order, bytes(r.buf))
    ids = {s: r.request_id for s, r in readers.items()}
    assert ids["a"] and ids["b"] and ids["a"] != ids["b"], ids
    rows = {s: history_row(dp, ids[s]) for s in readers}
    got = {s: rows[s]["completion_tokens"] for s in rows}
    assert got == completion, (got, order)
