"""Reply capture through the real forward path (kvsig task 3)."""

import hashlib
import json
import os
import sqlite3

import pytest

from app.kvsig_layer.canonical import canonicalize
from app.kvsig_layer.ids import ids_for
from app.proxy.request_registry import finished_record
from tests.unit.proxy.test_cache_estimate_forward import _live_rows, _spy_registry
from tests.unit.proxy.test_dp_routing_forward import _post, _ready, _resp, _sse_resp

BODY = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}


def _follow(client, reply):
    c = canonicalize({"messages": [*BODY["messages"], reply, {"role": "user", "content": "more"}]})
    return ids_for(c, client.app.state.kvsig_key, b"")


def test_nonstream_record_carries_reply_ids(tmp_data_dir, client):
    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    msg = {"role": "assistant", "content": "hello"}
    out = {
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 1},
    }
    _post(client, BODY, resp=_resp(out))
    rec = finished_record(_live_rows(client)[0], now=0.0)
    ids = _follow(client, msg)
    assert rec["kvsig_reply_msg"] == ids.msgs[1]
    assert rec["kvsig_reply_loose_msg"] == ids.loose_msgs[1]


def test_stream_record_carries_reply_ids(tmp_data_dir, client):
    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    frames = [
        b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"hel"}}]}\n\n',
        b'data: {"choices":[{"index":0,"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    send_resp = _sse_resp(frames)
    from unittest.mock import patch

    from tests.unit.proxy.test_dp_routing_forward import AUTH, _sender

    send, _ = _sender(send_resp)
    with patch("httpx.AsyncClient.send", new=send):
        with client.stream(
            "POST", "/v1/chat/completions", headers=AUTH, json={**BODY, "stream": True}
        ) as r:
            b"".join(r.iter_bytes())
    rec = finished_record(_live_rows(client)[0], now=0.0)
    ids = _follow(client, {"role": "assistant", "content": "hello"})
    assert rec["kvsig_reply_msg"] == ids.msgs[1]
    assert rec["kvsig_reply_loose_msg"] == ids.loose_msgs[1]


def test_non_chat_request_has_no_reply_ids(tmp_data_dir, client):
    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    _post(client, {"model": "qwen", "prompt": "x"}, resp=_resp())
    rec = finished_record(_live_rows(client)[0], now=0.0)
    assert rec["kvsig_reply_msg"] is None
    json.dumps(rec, default=str)


def _stream_post(client, frames, then=None):
    from unittest.mock import patch

    from tests.unit.proxy.test_dp_routing_forward import AUTH, _sender

    send, _ = _sender(_sse_resp(frames, then=then))
    with patch("httpx.AsyncClient.send", new=send):
        try:
            with client.stream(
                "POST", "/v1/chat/completions", headers=AUTH, json={**BODY, "stream": True}
            ) as r:
                b"".join(r.iter_bytes())
        except Exception:  # noqa: BLE001 -- the mid-stream error is the point
            pass


_F1 = b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"hel"}}]}\n\n'


def test_midstream_upstream_error_records_no_reply(tmp_data_dir, client):
    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    _stream_post(client, [_F1], then=RuntimeError("boom"))
    assert finished_record(_live_rows(client)[0], now=0.0)["kvsig_reply_msg"] is None


def test_truncated_stream_without_finish_records_no_reply(tmp_data_dir, client):
    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    _stream_post(client, [_F1])
    assert finished_record(_live_rows(client)[0], now=0.0)["kvsig_reply_msg"] is None


def test_orphaned_request_records_no_reply(tmp_data_dir, client):
    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    reg = client.app.state.request_registry
    orig = reg.register

    async def register(req):
        req.orphan = True
        await orig(req)

    reg.register = register
    msg = {"role": "assistant", "content": "hello"}
    _post(client, BODY, resp=_resp({"choices": [{"index": 0, "message": msg}]}))
    assert finished_record(_live_rows(client)[0], now=0.0)["kvsig_reply_msg"] is None


def test_forced_stream_runaway_path_records_reply(tmp_data_dir, client):
    from unittest.mock import patch

    from tests.unit.proxy import test_runaway_forward as rf

    plaintext = rf._prep(client, tmp_data_dir, runaway_mode="log")
    _spy_registry(client)
    chunks = [
        rf._chat_chunk("hel", role="assistant"),
        rf._chat_chunk("lo", finish="stop"),
        b"data: [DONE]\n\n",
    ]
    send, _ = rf._capturing_send(rf._fake_stream_resp(chunks))
    with patch("httpx.AsyncClient.send", new=send):
        r = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {plaintext}"},
            json=BODY,
        )
    assert r.status_code == 200
    rec = finished_record(_live_rows(client)[0], now=0.0)
    ids = _follow(client, {"role": "assistant", "content": "hello"})
    assert rec["kvsig_reply_msg"] == ids.msgs[1]


def test_translated_messages_request_records_reply(tmp_data_dir, client):
    from tests.unit.proxy import test_messages as tm

    tm._ready(client, tmp_data_dir)
    _spy_registry(client)
    up = tm._json_upstream(
        {
            "id": "c",
            "object": "chat.completion",
            "model": "qwen",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello there"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )
    r, _ = tm._post(
        client,
        {"model": "qwen", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
        upstream=up,
    )
    assert r.status_code == 200
    rec = finished_record(_live_rows(client)[0], now=0.0)
    ids = _follow(client, {"role": "assistant", "content": "Hello there"})
    assert rec["kvsig_reply_msg"] == ids.msgs[1]


# ---- task 5: compute, record and link ids on every request -------------------

SESSION = {"X-Claude-Code-Session-Id": "0b1c2d3e-1111-4222-8333-444455556666"}
SUMMARY_ASK = "Write a summary of the conversation so far."


def _ids_of(client, messages, salt=b""):
    c = canonicalize({"messages": messages})
    return ids_for(c, client.app.state.kvsig_key, salt)


def _reply(text):
    return _resp(
        {
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
    )


def _turn(client, recs, messages, reply="ok", headers=SESSION):
    r, _ = _post(
        client, {"model": "qwen", "messages": messages}, headers=headers, resp=_reply(reply)
    )
    assert r.status_code == 200
    return recs[-1]


def test_forward_records_head_node_edge_and_reply(tmp_data_dir, client):
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    rec = _turn(client, recs, msgs, reply="hello")
    ids = _ids_of(client, msgs)
    assert rec["kvsig_head"] == ids.head
    assert rec["kvsig_node"] == ids.nodes[-1]
    assert rec["kvsig_edge"] == "new"
    assert rec["kvsig_parent_node"] is None
    assert rec["kvsig_compaction_request"] is False
    reply_ids = _ids_of(client, [{"role": "assistant", "content": "hello"}])
    assert rec["kvsig_reply_msg"] == reply_ids.msgs[0]
    # the reply is linked to the request's last node in the lineage
    lin = client.app.state.kvsig_lineage
    linked = [n.reply_msg for k, n in lin._nodes.items() if k[-1] == ids.nodes[-1]]
    assert linked == [reply_ids.msgs[0]]
    # ids only: every recorded kvsig value is a 34-char hex id
    for k in ("kvsig_head", "kvsig_node", "kvsig_reply_msg"):
        assert len(rec[k]) == 34 and bytes.fromhex(rec[k])


def test_three_turns_continue_then_fork(tmp_data_dir, client):
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    a = [{"role": "user", "content": "a"}]
    t1 = _turn(client, recs, a, reply="ra")
    b = [*a, {"role": "assistant", "content": "ra"}, {"role": "user", "content": "b"}]
    t2 = _turn(client, recs, b, reply="rb")
    c = [*a, {"role": "assistant", "content": "ra"}, {"role": "user", "content": "c"}]
    t3 = _turn(client, recs, c)
    assert t1["kvsig_edge"] == "new"
    assert (t2["kvsig_edge"], t2["kvsig_parent_node"]) == ("continue", t1["kvsig_node"])
    ra_node = _ids_of(client, b).nodes[1]
    assert (t3["kvsig_edge"], t3["kvsig_parent_node"]) == ("fork", ra_node)


def test_compaction_request_then_compacted_from(tmp_data_dir, client):
    from tests.conftest import wait_until

    _ready(client, tmp_data_dir, dp=1)
    recs = []
    hist = client.app.state.request_history
    orig = hist.record

    def record(rec, **kw):
        recs.append(rec)
        return orig(rec, **kw)

    hist.record = record
    summary = " ".join(f"fact{i} about the work so far" for i in range(80))
    a = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "a"}]
    t1 = _turn(client, recs, a, reply="ra")
    ask = [*a, {"role": "assistant", "content": "ra"}, {"role": "user", "content": SUMMARY_ASK}]
    t2 = _turn(client, recs, ask, reply=summary)
    collapsed = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "This session is being continued. " + summary},
    ]
    t3 = _turn(client, recs, collapsed)
    assert t1["kvsig_compaction_request"] is False
    assert t2["kvsig_compaction_request"] is True
    assert (t3["kvsig_edge"], t3["kvsig_parent_node"]) == ("compacted_from", t2["kvsig_node"])

    def _rows():
        with sqlite3.connect(tmp_data_dir / "vllm-warden.db") as db:
            rows = db.execute(
                "SELECT kvsig_edge, kvsig_parent_node, kvsig_compaction_request, kvsig_reply_msg "
                "FROM request_history ORDER BY finished_at"
            ).fetchall()
        return rows if len(rows) == 3 else None

    rows = wait_until(_rows, what="three request_history rows")
    assert rows[1][2] == 1
    assert rows[1][3] == t2["kvsig_reply_msg"]
    assert rows[2][:3] == ("compacted_from", t2["kvsig_node"], 0)


def test_compaction_by_reply_overlap_through_forward(tmp_data_dir, client):
    """No fingerprint: the collapsed request's first message overlaps the
    remembered reply (its loose text, sketched in memory)."""
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    summary = " ".join(f"point{i} of the plan we agreed" for i in range(80))
    a = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "plan it"}]
    t1 = _turn(client, recs, a, reply=summary)
    collapsed = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "Context from before: " + summary},
    ]
    t2 = _turn(client, recs, collapsed)
    assert (t2["kvsig_edge"], t2["kvsig_parent_node"]) == ("compacted_from", t1["kvsig_node"])


def test_ids_failure_fails_open(tmp_data_dir, client, monkeypatch):
    from app.proxy import routes
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    def boom(*a, **k):
        raise RuntimeError("ids exploded")

    monkeypatch.setattr(routes, "ids_for", boom)
    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    r, _ = _post(client, BODY, headers=SESSION, resp=_reply("hello"))
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "hello"
    rec = recs[-1]
    for k in ("kvsig_head", "kvsig_node", "kvsig_parent_node", "kvsig_edge"):
        assert rec[k] is None
    assert rec["kvsig_compaction_request"] is None


def test_lineage_failure_fails_open(tmp_data_dir, client):
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    class Broken:
        def observe(self, **kw):
            raise RuntimeError("lineage exploded")

        def remember_reply(self, **kw):
            raise RuntimeError("lineage exploded")

    _ready(client, tmp_data_dir, dp=1)
    client.app.state.kvsig_lineage = Broken()
    recs = _spy_history(client)
    r, _ = _post(client, BODY, headers=SESSION, resp=_reply("hello"))
    assert r.status_code == 200
    assert recs[-1]["kvsig_edge"] is None


def _strict(strict, default):
    """The plan's budget under ``LMW_STRICT_PERF=1`` (a quiet box), else a
    generous regression bound: shared runners and a busy Mac run 2-3x slower."""
    return strict if os.environ.get("LMW_STRICT_PERF") == "1" else default


def _best_of_3(fn):
    """Best-of-3 median thread CPU time of ``fn(round)``, collector paused."""
    import gc
    import time

    best = None
    for r in range(3):
        times = []
        gc.collect()
        gc.disable()
        try:
            for i in range(20):
                t0 = time.thread_time()
                fn(r * 100 + i)
                times.append(time.thread_time() - t0)
        finally:
            gc.enable()
        times.sort()
        best = times[10] if best is None else min(best, times[10])
    return best


def test_skip_branch_over_a_lowered_cap(tmp_data_dir, client, monkeypatch):
    """The skip branch through _forward: over the cap, ids_for never runs on the
    body, the columns are NULL, and the request is served (the cap is lowered
    to 1 MiB here only to reach the branch with a 1.5 MB body)."""
    from app.cache_obs import canonical as cobs_canon
    from app.proxy import routes
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    monkeypatch.setattr(cobs_canon, "MAX_CHAIN_BYTES", 1 << 20)
    sizes: list[int] = []
    real = routes.ids_for

    def spy(canon, key, salt):
        sizes.append(sum(len(p.get("v", "")) for m in canon.messages for p in m["parts"]))
        return real(canon, key, salt)

    monkeypatch.setattr(routes, "ids_for", spy)
    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    huge = {"model": "qwen", "messages": [{"role": "user", "content": "word " * 300_000}]}
    assert len(json.dumps(huge)) > 1_500_000
    r, _ = _post(client, huge, headers=SESSION, resp=_reply("ok"))
    assert r.status_code == 200
    assert all(s < 1 << 20 for s in sizes)  # only the small reply was hashed
    assert recs[-1]["kvsig_head"] is None and recs[-1]["kvsig_edge"] is None


def test_body_over_the_shipped_cap_is_skipped(tmp_data_dir, client, monkeypatch):
    from app.proxy import routes
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    calls: list[int] = []
    real = routes.ids_for

    def spy(canon, key, salt):
        calls.append(len(canon.messages))
        return real(canon, key, salt)

    monkeypatch.setattr(routes, "ids_for", spy)
    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    big = {"model": "qwen", "messages": [{"role": "user", "content": "word " * 440_000}]}
    assert len(json.dumps(big)) > 2 * 1024 * 1024
    r, _ = _post(client, big, headers=SESSION, resp=_reply("ok"))
    assert r.status_code == 200
    assert recs[-1]["kvsig_head"] is None and recs[-1]["kvsig_edge"] is None
    assert calls == []  # never the body (the reply is hashed alone by kvsig, not through ids_for)


def test_non_ascii_just_over_the_byte_cap_is_skipped():
    """The cap counts UTF-8 bytes: 750k three-byte characters is 2.25 MB, under
    the cap in characters but over it in bytes."""
    from app.kvsig_layer.keys import NetworkKey
    from app.proxy import routes

    key = NetworkKey(1, b"k" * 32)
    text = "\u4e2d" * 750_000
    assert len(text) < 2 * 1024 * 1024 < len(text.encode())
    assert routes._kvsig_compute({"messages": [{"role": "user", "content": text}]}, key) is None
    small = "\u4e2d" * 200_000  # 600 KB: under the cap
    assert routes._kvsig_compute({"messages": [{"role": "user", "content": small}]}, key)


@pytest.mark.perf
def test_huge_body_fails_open_within_budget():
    """A 1.5 MB first user message at the SHIPPED cap (2 MiB): it is hashed,
    and a warm second turn's on-loop kvsig time (the lineage step; the hashing
    runs in a worker thread for a body this size) stays within 5 ms."""
    from app.kvsig_layer.keys import NetworkKey
    from app.kvsig_layer.lineage import Lineage
    from app.proxy import routes

    key = NetworkKey(1, b"k" * 32)
    lin = Lineage()
    huge = {"role": "user", "content": "word " * 300_000}
    turn1 = {"messages": [huge]}
    assert len(json.dumps(turn1)) > 1_500_000
    kw = dict(
        lineage=lin,
        model_id="m",
        session_key="s",
        parent_session_key=None,
        token_scope="t",
        inflight_heads=(),
    )
    first = routes._kvsig_compute(turn1, key)
    assert first is not None and first.ids.nodes
    assert routes._kvsig_link(first, **kw).obs.edge == "new"
    pres = {}

    def prep(i):
        body = {
            "messages": [
                huge,
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": f"next {i}"},
            ]
        }
        pres[i] = routes._kvsig_compute(body, key)

    for r in range(3):
        for i in range(20):
            prep(r * 100 + i)

    def on_loop(i):
        seen = routes._kvsig_link(pres[i], **kw)
        assert seen.obs.edge in ("continue", "fork")

    assert _best_of_3(on_loop) <= 0.005


def test_big_body_hashes_off_the_loop(tmp_data_dir, client, monkeypatch):
    """Over 256 KiB, canonicalize + ids_for run in a worker thread; a small
    body hashes on the event loop. Both are recorded."""
    import threading

    from app.proxy import routes
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    idents: list[int] = []
    real = routes._kvsig_compute

    def spy(body, key, *rest):
        idents.append(threading.get_ident())
        return real(body, key, *rest)

    monkeypatch.setattr(routes, "_kvsig_compute", spy)
    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    small = {"model": "qwen", "messages": [{"role": "user", "content": "hi"}]}
    big = {"model": "qwen", "messages": [{"role": "user", "content": "word " * 300_000}]}
    for body in (small, big):
        r, _ = _post(client, body, headers=SESSION, resp=_reply("ok"))
        assert r.status_code == 200
        assert recs[-1]["kvsig_head"] is not None
    loop_ident = client.portal.call(threading.get_ident)
    assert idents[0] == loop_ident
    assert idents[1] != loop_ident


def test_bounded_texts_never_loose_a_whole_huge_message(monkeypatch):
    """The fingerprint scan reads 32k chars of each end; the sketch input is a
    64k-char prefix. Neither runs the loose transform over 1.5 MB. The spy sits
    on kvsig.loose, where every path (bounded or not) ends."""
    import kvsig

    from app.proxy import routes

    seen: list[int] = []
    real = kvsig.loose

    def spy(canon, *a, **kw):
        seen.append(
            max((len(p.get("v", "")) for m in canon.messages for p in m["parts"]), default=0)
        )
        return real(canon, *a, **kw)

    monkeypatch.setattr(kvsig, "loose", spy)
    body = "word " * 300_000
    msg = {"role": "user", "parts": [{"t": "text", "v": body + " " + SUMMARY_ASK}]}
    msg2 = {"role": "user", "parts": [{"t": "text", "v": SUMMARY_ASK + " " + body}]}
    # the scan text
    assert routes.Lineage.is_compaction_request(routes._kvsig_scan_text(msg))
    assert routes.Lineage.is_compaction_request(routes._kvsig_scan_text(msg2))
    assert seen and max(seen) <= routes._KVSIG_SCAN_CHARS
    # the first-body sketch text
    seen.clear()
    assert len(routes._kvsig_text(msg, routes._KVSIG_SKETCH_CHARS).split()) >= 2004
    assert seen and max(seen) <= routes._KVSIG_SKETCH_CHARS
    # short messages keep the exact per-part loose text
    short = {"role": "user", "parts": [{"t": "text", "v": "a  b\n" + SUMMARY_ASK}]}
    assert routes._kvsig_scan_text(short) == "a b " + SUMMARY_ASK


def _body_200kb():
    prose = "You are a careful coding assistant. Follow the instructions and keep answers short.\n"
    code = (
        "    def handler(self, request):\n"
        "        value = request.get('field')  # read it\n"
        "        return {'ok': True, 'value': value}\n\n"
    )
    props = {f"arg{j}": {"type": "string", "description": "an argument"} for j in range(8)}
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{i}",
                "description": prose * 6,
                "parameters": {"type": "object", "properties": props, "required": ["arg0"]},
            },
        }
        for i in range(12)
    ]
    msgs = [{"role": "system", "content": prose * 120}]
    i = 0
    while len(json.dumps({"messages": msgs, "tools": tools})) < 200_000:
        msgs.append(
            {
                "role": "user",
                "content": f"<system-reminder>note {i}</system-reminder>\nFix file_{i}.py, run tests.",
            }
        )
        args = json.dumps({"arg0": f"file_{i}.py"})
        call = {
            "id": f"toolu_{i}",
            "type": "function",
            "function": {"name": "tool_1", "arguments": args},
        }
        msgs.append({"role": "assistant", "content": "Reading it.", "tool_calls": [call]})
        msgs.append(
            {"role": "tool", "tool_call_id": f"toolu_{i}", "content": code * 20 + prose * 10}
        )
        i += 1
    return {"model": "qwen", "messages": msgs, "tools": tools}


#: One encoder for the reference workload below, built once (as the hot path's is).
_REF_ENC = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _reference_work(body):
    """A frozen yardstick for the hot-path perf guard: the same kind of work as
    canonicalize + ids_for (a pure-Python walk of every message, a JSON
    encode of each and a sha256 chain over them) on the same body, written
    here and importing nothing from ``app`` so a change to the code under test
    cannot move it. Never optimise or "fix" it: the ratio bound below is
    calibrated against it as it is."""
    prev = hashlib.sha256(_REF_ENC.encode({"tools": body["tools"]}).encode()).digest()
    for m in body["messages"]:
        parts = []
        c = m.get("content")
        if isinstance(c, str):
            parts.append({"t": "text", "v": " ".join(c.split())})
        for tc in m.get("tool_calls") or ():
            f = tc["function"]
            parts.append({"t": "call", "n": f["name"], "a": f["arguments"]})
        d = _REF_ENC.encode({"r": m["role"], "p": parts}).encode("utf-8", "surrogatepass")
        prev = hashlib.sha256(prev + hashlib.sha256(d).digest()).digest()
    return prev


#: Hot path / reference, median of 200 interleaved pairs, best of 3 rounds.
#: See the calibration in test_hot_path_overhead_200kb_p99_under_2ms.
HOT_PATH_REF_RATIO_MAX = 1.7


@pytest.mark.perf
def test_hot_path_overhead_200kb_p99_under_2ms(record_property):
    """canonicalize + ids_for (the plan's measure) on a 200 KB coding-agent
    body, as the hot path sees it in a live session: the previous turn was
    hashed already and each request adds a NEW tail (a user turn, a tool call
    and its result) that has never been seen.

    The guard is machine-relative. Each body is timed through the hot path and,
    right after it, through ``_reference_work`` (a frozen pure-Python
    walk + JSON + sha256 of the same body), both in this thread's CPU time with
    the collector paused. The assertion is on the median of the 200 per-body
    ratios hot / reference.

    Why not an absolute bound: thread CPU time removes the wait for a core but
    not running slower ON a core. On 2026-11-27 runner05 (32 threads) was
    running three lm-warden unit-tests jobs (4 workers each), podwarden
    test:backend and test:frontend, and imi/fts jobs on its docker
    registration; the same code's median went from about 5 ms to 8.8-10.2 ms
    (p99 about 11 ms) and failed the old absolute 8 ms median bound 4 times in
    a row (pipelines 44779, 44780, 44782), with no change to app/ or tests/.
    Host load (SMT siblings, shared cache, clock) slows the hot path and the
    reference alike, so the ratio cancels it; a real slowdown of the hot path
    moves only the numerator.

    Calibration (median of the per-body ratios, best of 3 rounds):
      - M4, idle: hot 1.18 ms, reference 1.17 ms, ratio 1.01.
      - M4 under 10 and 30 CPU burners (10 cores): ratio 1.03-1.05 while the
        old metric (best-of-3 absolute median) rose from 1.15 to 1.50-1.92 ms.
      - runner05 in CI (pipeline 44793, beside imi/fts jobs): hot 5.21 ms,
        reference 4.01 ms, ratio 1.30 (p99 10.6 ms).
      - The hot path made 2x slower (canonicalize and ids_for each run
        twice, in a scratch copy) on the M4: ratio 1.96-2.03, idle and under
        load. On runner05 doubling the numerator would give about 2.6 (not run
        there).
    HOT_PATH_REF_RATIO_MAX = 1.7 is about 30 % above the slowest normal ratio
    (runner05) and below the smallest 2x-regression ratio (the M4's 2.0), so a
    2x regression fails on both machines, while host load (which moved the
    M4's ratio by under 5 %) stays well inside it.
    If unit-tests moves to a different CPU, re-measure: the ratio is a property
    of the CPU (1.0 on the M4, 1.3 on runner05), not of its load.

    Under ``LMW_STRICT_PERF=1`` (a quiet box) the plan's absolute budget is
    asserted as well: p99 under 2 ms."""
    import gc
    import statistics
    import time

    from app.kvsig_layer.keys import NetworkKey
    from app.kvsig_layer.lineage import Lineage
    from app.proxy import routes

    base = _body_200kb()
    assert len(json.dumps(base)) >= 200_000
    key = NetworkKey(1, b"k" * 32)
    lin = Lineage()
    kw = dict(
        key=key,
        lineage=lin,
        model_id="m",
        session_key="s",
        parent_session_key=None,
        token_scope="t",
        inflight_heads=(),
    )
    assert routes._kvsig_observe(base, **kw) is not None  # the previous turn
    del kw

    def turn(i):
        call = {
            "id": f"t{i}",
            "type": "function",
            "function": {"name": "tool_1", "arguments": "{}"},
        }
        tail = [
            {"role": "user", "content": f"next step {i}: rerun the tests"},
            {"role": "assistant", "content": "Running.", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"t{i}", "content": f"{i} passed\n" * 200},
        ]
        return {**base, "messages": [*base["messages"], *tail]}

    def one_round(r):
        bodies = [turn(r * 1000 + i) for i in range(200)]
        hot, ref = [], []
        gc.collect()
        gc.disable()
        try:
            for b in bodies:
                t0 = time.thread_time()
                canon = canonicalize(b)
                assert canon is not None
                ids_for(canon, key, b"")
                t1 = time.thread_time()
                _reference_work(b)
                t2 = time.thread_time()
                hot.append(t1 - t0)
                ref.append(t2 - t1)
        finally:
            gc.enable()
        ratio = statistics.median(h / max(f, 1e-9) for h, f in zip(hot, ref, strict=True))
        hot.sort()
        return {
            "ratio": ratio,
            "p99": hot[197],
            "median": hot[100],
            "ref_median": statistics.median(ref),
        }

    strict = os.environ.get("LMW_STRICT_PERF") == "1"

    def ok(m):
        return m["ratio"] < HOT_PATH_REF_RATIO_MAX and (not strict or m["p99"] < 0.002)

    # Best of three rounds: one noisy round (a migration to a cache-cold core
    # between the two timings of many pairs) should not fail the guard.
    rounds = []
    for r in range(3):
        rounds.append(one_round(r))
        if ok(rounds[-1]):
            break
    best = min(rounds, key=lambda m: m["ratio"])
    for k, v in best.items():
        record_property(f"kvsig_hot_{k}", round(v * (1 if k == "ratio" else 1e3), 3))
    msg = (
        f"ratio {best['ratio']:.2f} (bound {HOT_PATH_REF_RATIO_MAX}), "
        f"hot median {best['median'] * 1e3:.2f} ms, p99 {best['p99'] * 1e3:.2f} ms, "
        f"reference median {best['ref_median'] * 1e3:.2f} ms"
    )
    assert best["ratio"] < HOT_PATH_REF_RATIO_MAX, msg
    if strict:
        assert min(m["p99"] for m in rounds) < 0.002, msg


def test_same_conversation_messages_and_chat_record_equal_ids(tmp_data_dir, client):
    from tests.unit.proxy import test_messages as tm
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    tm._ready(client, tmp_data_dir)
    recs = _spy_history(client)
    out = {
        "id": "c",
        "object": "chat.completion",
        "model": "qwen",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    anth = {
        "model": "qwen",
        "max_tokens": 16,
        "system": "be brief",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "more"},
        ],
    }
    r, _ = tm._post(client, anth, upstream=tm._json_upstream(out))
    assert r.status_code == 200
    chat = {
        "model": "qwen",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "more"},
        ],
    }
    r, _ = tm._post(client, chat, upstream=tm._json_upstream(out), path="/v1/chat/completions")
    assert r.status_code == 200
    m, c = recs[-2], recs[-1]
    assert m["kvsig_head"] is not None
    assert (m["kvsig_head"], m["kvsig_node"]) == (c["kvsig_head"], c["kvsig_node"])


# ---- final review fixes -------------------------------------------------------


def test_sessionless_system_reminder_change_is_a_harness_rewrite(tmp_data_dir, client):
    from tests.unit.proxy.test_cache_estimate_forward import _live_rows, _spy_registry

    _ready(client, tmp_data_dir, dp=1)
    _spy_registry(client)
    sys_text = "You are a helpful assistant. " * 120

    def sys_msg(day):
        return {"role": "system", "content": f"<system-reminder>{day}</system-reminder> {sys_text}"}

    t1 = [sys_msg("Monday"), {"role": "user", "content": "a"}]
    t2 = [sys_msg("Tuesday"), {"role": "user", "content": "a"}]
    t2 += [{"role": "assistant", "content": "ra"}, {"role": "user", "content": "b"}]
    out = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ra"}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 1,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    }
    for msgs in (t1, t2):
        r, _ = _post(client, {"model": "qwen", "messages": msgs}, resp=_resp(out))
        assert r.status_code == 200
    second = _live_rows(client)[1]
    assert second.session_id is None
    assert second.kvsig_edge == "continue" and second.kvsig_loose_beyond_exact is True
    assert second.cache_obs["cache_outcome"] == "harness_rewrite"


def _stub_inflight(client, model_row_id):
    from types import SimpleNamespace

    reg = client.app.state.request_registry
    real = reg.snapshot
    stub = SimpleNamespace(
        token_id="tok1",
        kvsig_head="ab" * 17,
        model_row_id=model_row_id,
        dp_rank=None,
        phase="prefill",
    )
    reg.snapshot = lambda: [*real(), stub]


@pytest.mark.parametrize(("other_model", "edge"), [("other", "new"), ("qwen", "subagent")])
def test_inflight_heads_are_filtered_by_model(tmp_data_dir, client, other_model, edge):
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    _stub_inflight(client, other_model)
    msgs = [{"role": "system", "content": "fresh head"}, {"role": "user", "content": "go"}]
    rec = _turn(client, recs, msgs, headers={})
    assert rec["kvsig_edge"] == edge


def test_tool_loop_after_a_summary_phrase_is_not_a_compaction_request(tmp_data_dir, client):
    from tests.unit.proxy.test_cache_estimate_forward import _spy_history

    _ready(client, tmp_data_dir, dp=1)
    recs = _spy_history(client)
    ask = [{"role": "system", "content": "be brief"}, {"role": "user", "content": SUMMARY_ASK}]
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}
        ],
    }
    loop = [*ask, call, {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}]
    assert _turn(client, recs, loop)["kvsig_compaction_request"] is False
    assert _turn(client, recs, ask)["kvsig_compaction_request"] is True
