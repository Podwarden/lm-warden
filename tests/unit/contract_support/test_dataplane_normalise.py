"""The data-plane goldens' normaliser (tests/contract/v1/normalise.py), on hand-made recordings."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.contract.v1.goldens import CaseSpec, case_names, first_prompt_text, load_case
from tests.contract.v1.harness import EngineRequest, Recorded, Step
from tests.contract.v1.normalise import Ids, normalise

REQ = "0123456789abcdef0123456789abcdef"
KEY = "fedcba9876543210fedcba9876543210"
MODEL = "aaaabbbbccccddddeeeeffff00001111"
SCRIPT = (
    '{"status": 200, "headers": [["content-type", "text/event-stream"]]}\n'
    '{"write": "data: {\\"id\\":\\"fake-1\\",\\"created\\":1700000000}\\n\\n"}\n'
)


def _case(lens: bool = False) -> CaseSpec:
    return CaseSpec(name="unit", server="main", key={}, lens=lens, steps=[{}], script=SCRIPT)


def _row(**over: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": REQ,
        "finished_at": 1765400000.25,
        "model_id": MODEL,
        "token_id": KEY,
        "started_iso": "2026-12-10T12:00:00.123456+00:00",
        "duration_s": 0.5,
        "ttft_s": 0.1,
        "prompt_tokens": 7,
        "kvsig_head": "02aa",
    }
    row.update(over)
    return row


def _rec(**over: Any) -> Recorded:
    kw: dict[str, Any] = {
        "steps": [
            Step(
                status=200,
                headers=[
                    ("Content-Type", "text/event-stream"),
                    ("X-LMW-Request-Id", REQ),
                    ("date", "Wed, 10 Dec 2026 12:00:00 GMT"),
                    ("server", "uvicorn"),
                    ("transfer-encoding", "chunked"),
                ],
                body=b'data: {"id":"fake-1","created":1700000000}\n\n',
                request_id=REQ,
            )
        ],
        "engine": [
            EngineRequest(
                method="POST",
                path="/v1/chat/completions",
                headers=[
                    ("Host", "127.0.0.1:1234"),
                    ("Content-Length", "10"),
                    ("User-Agent", "python-httpx/0.28"),
                    ("Accept-Encoding", "gzip"),
                    ("Accept", "*/*"),
                    ("Connection", "keep-alive"),
                    ("Content-Type", "application/json"),
                ],
                body=b'{"model": "contract-v1"}',
                step=1,
            )
        ],
        "history": [_row()],
        "lens": [],
        "key_id": KEY,
        "model_id": MODEL,
    }
    kw.update(over)
    return Recorded(**kw)


def _json(files: dict[str, bytes], name: str) -> Any:
    return json.loads(files[name])


def test_ids_stable_across_files() -> None:
    files = normalise(_rec(), _case())
    resp = _json(files, "response.json")
    header = dict(resp[0]["headers"])["x-lmw-request-id"]
    row = _json(files, "history.json")[0]
    assert header == row["id"] == "<req:1>"
    assert row["token_id"] == "<key:1>"
    assert row["model_id"] == "<model:1>"
    # A second request id gets the next number; the first keeps its own.
    other = "11112222333344445555666677778888"
    rec = _rec(history=[_row(), _row(id=other)])
    rows = _json(normalise(rec, _case()), "history.json")
    assert [r["id"] for r in rows] == ["<req:1>", "<req:2>"]


def test_ids_sub_is_stable_per_kind() -> None:
    ids = Ids()
    assert ids.sub("req", "a") == "<req:1>"
    assert ids.sub("req", "b") == "<req:2>"
    assert ids.sub("req", "a") == "<req:1>"
    assert ids.sub("key", "c") == "<key:1>"


def test_null_timing_stays_null() -> None:
    rec = _rec(history=[_row(ttft_s=None, queued_s=None, gap_s=0.0)])
    row = _json(normalise(rec, _case()), "history.json")[0]
    assert row["ttft_s"] is None
    assert row["queued_s"] is None
    assert row["duration_s"] == "<dur>"
    assert row["gap_s"] == "<dur>"
    assert row["finished_at"] == "<time>"
    assert row["started_iso"] == "<time>"
    # Not timing: counts and kvsig ids are pinned as recorded.
    assert row["prompt_tokens"] == 7
    assert row["kvsig_head"] == "02aa"


LENS_ID = "0011223344556677"


def _lens(view: str, *events: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"view": view, "event": e} for e in events]


def test_progress_events_dropped() -> None:
    lens = _lens(
        "admin",
        {"type": "request_start", "seq": 1, "ts": 1765400000.1, "id": REQ},
        {"type": "progress", "seq": 2, "ts": 1765400000.2},
        {"type": "ring", "seq": 3},
        {"type": "lagged", "seq": 4},
        {"type": "request_end", "seq": 5, "ts": 1765400000.3, "id": REQ},
    )
    files = normalise(_rec(lens=lens), _case(lens=True))
    lines = [json.loads(x) for x in files["lens.jsonl"].decode().splitlines()]
    assert {x["view"] for x in lines} == {"admin"}
    events = [x["event"] for x in lines]
    assert [e["type"] for e in events] == ["request_start", "request_end"]
    assert {e["seq"] for e in events} == {"<seq>"}
    assert {e["ts"] for e in events} == {"<time>"}
    assert {e["id"] for e in events} == {"<req:1>"}
    # No lens file for a case that does not ask for one.
    assert "lens.jsonl" not in normalise(_rec(lens=lens), _case())


def test_lens_views_keep_their_order_and_share_ids() -> None:
    start = {"type": "request_start", "req_id": LENS_ID, "request_id": REQ, "token_id": KEY}
    end = {"type": "request_end", "req_id": LENS_ID, "token_id": KEY, "seq": None}
    lens = _lens("holder", start, end) + _lens("admin", {**start, "seq": 9}, {**end, "seq": 10})
    files = normalise(_rec(lens=lens), _case(lens=True))
    lines = [json.loads(x) for x in files["lens.jsonl"].decode().splitlines()]
    assert [(x["view"], x["event"]["type"]) for x in lines] == [
        ("holder", "request_start"),
        ("holder", "request_end"),
        ("admin", "request_start"),
        ("admin", "request_end"),
    ]
    # The 16-hex Lens id is a known id; the request and key ids are the case's.
    assert {x["event"]["req_id"] for x in lines} == {"<lensreq:1>"}
    assert {x["event"]["token_id"] for x in lines} == {"<key:1>"}
    assert lines[0]["event"]["request_id"] == "<req:1>"
    # A null seq stays null; a number becomes <seq>.
    assert lines[1]["event"]["seq"] is None
    assert lines[3]["event"]["seq"] == "<seq>"


def test_sections_and_kept_files() -> None:
    lens = _lens("holder", {"type": "request_start", "req_id": LENS_ID, "request_id": REQ})
    rec = _rec(
        lens=lens,
        sections={"reply": {"status": 200, "body": {"kind": "reply", "seq": None, "text": "hi"}}},
        kept={
            "list": {
                "status": 200,
                "body": {"kept": [{"req_id": LENS_ID, "started_ts": 1765400000.5}]},
            },
            "capture": {"status": 200, "body": {"req_id": LENS_ID, "events": []}},
        },
        kept_admin={"status": 200, "body": {"events": [{"seq": 12, "ts": 1765400000.6}]}},
    )
    files = normalise(rec, _case(lens=True))
    sections = json.loads(files["sections.json"])
    assert sections == {
        "reply": {"status": 200, "body": {"kind": "reply", "seq": None, "text": "hi"}}
    }
    kept = json.loads(files["kept.json"])
    assert kept["list"]["body"]["kept"] == [{"req_id": "<lensreq:1>", "started_ts": "<time>"}]
    assert kept["capture"]["body"]["req_id"] == "<lensreq:1>"
    admin = json.loads(files["kept_admin.json"])
    assert admin["body"]["events"] == [{"seq": "<seq>", "ts": "<time>"}]
    # Neither file without its recording.
    plain = normalise(_rec(lens=lens), _case(lens=True))
    assert not {"sections.json", "kept.json", "kept_admin.json"} & set(plain)


def test_client_bin_only_minted_ids_replaced() -> None:
    body = (
        b'data: {"id":"fake-1","created":1700000000,"m":"msg_0123456789abcdef01234567",'
        b'"created_at":1765400000,"t":"2026-12-10T12:00:00Z","r":"' + REQ.encode() + b'"}\n\n'
    )
    step = Step(status=200, headers=[], body=body, request_id=REQ)
    files = normalise(_rec(steps=[step]), _case())
    out = files["client.bin"]
    # Scripted values survive; Python's ids and clock values do not.
    assert b'"id":"fake-1"' in out
    assert b'"created":1700000000' in out
    assert b'"m":"msg_<id:1>"' in out
    assert b'"created_at":"<time>"' in out
    assert b'"t":"<time>"' in out
    assert b'"r":"<req:1>"' in out
    # Nothing else moved: the frame structure is byte for byte.
    assert out.startswith(b"data: {") and out.endswith(b"}\n\n")


def test_client_bin_keeps_non_utf8_bytes() -> None:
    step = Step(status=200, headers=[], body=b"\xe2\x82\xac\xff" + REQ.encode(), request_id=REQ)
    out = normalise(_rec(steps=[step]), _case())["client.bin"]
    assert out == b"\xe2\x82\xac\xff<req:1>"


def test_engine_headers_filtered() -> None:
    files = normalise(_rec(), _case())
    eng = _json(files, "engine_request.json")[0]
    assert eng["headers"] == [["content-type", "application/json"]]
    assert eng["body"] == '{"model": "contract-v1"}'
    assert "body_hex" not in eng
    # Response headers: the per-connection ones go, names are lower-cased.
    resp = _json(files, "response.json")[0]
    assert resp["status"] == 200
    assert [k for k, _ in resp["headers"]] == ["content-type", "x-lmw-request-id"]


def test_engine_body_not_utf8_is_hex() -> None:
    eng_req = EngineRequest(method="POST", path="/v1/completions", headers=[], body=b"\xff\x00")
    eng = _json(normalise(_rec(engine=[eng_req]), _case()), "engine_request.json")[0]
    assert eng["body_hex"] == "ff00"
    assert "body" not in eng


def test_kvsig_file_pairs_bodies_and_columns() -> None:
    files = normalise(_rec(), _case())
    kv = _json(files, "kvsig.json")
    assert kv["network_key_hex"] == "40414243444546474849" + "4a4b4c4d4e4f" + (
        "505152535455565758595a5b5c5d5e5f"
    )
    assert kv["steps"] == [
        {"step": 1, "engine_bodies": [{"model": "contract-v1"}], "columns": {"kvsig_head": "02aa"}}
    ]
    assert _json(files, "engine_request.json")[0]["step"] == 1
    # No engine request: no kvsig file.
    assert "kvsig.json" not in normalise(_rec(engine=[]), _case())


def _eng(step: int, body: bytes) -> EngineRequest:
    return EngineRequest(
        method="POST", path="/v1/chat/completions", headers=[], body=body, step=step
    )


def test_kvsig_pairs_by_step_not_by_index() -> None:
    """Step 1 never reaches the engine (no row, no request), step 2 reaches it twice (a
    retry), step 3 once: each step keeps its own bodies and its own row."""
    r2, r3 = "22222222222222222222222222222222", "33333333333333333333333333333333"
    steps = [
        Step(status=401, headers=[], body=b"{}", request_id=None),
        Step(status=200, headers=[], body=b"", request_id=r2),
        Step(status=200, headers=[], body=b"", request_id=r3),
    ]
    engine = [_eng(2, b'{"n": 2}'), _eng(2, b'{"n": 2, "retry": true}'), _eng(3, b'{"n": 3}')]
    history = [_row(id=r2, kvsig_head="02bb"), _row(id=r3, kvsig_head="02cc")]
    rec = _rec(steps=steps, engine=engine, history=history)
    kv = _json(normalise(rec, _case()), "kvsig.json")["steps"]
    assert kv == [
        {"step": 1, "engine_bodies": [], "columns": None},
        {
            "step": 2,
            "engine_bodies": [{"n": 2}, {"n": 2, "retry": True}],
            "columns": {"kvsig_head": "02bb"},
        },
        {"step": 3, "engine_bodies": [{"n": 3}], "columns": {"kvsig_head": "02cc"}},
    ]


def test_kvsig_refuses_a_step_with_more_than_one_row() -> None:
    """kvsig.json pairs one row per step: two rows for one step is an error, not a silent
    ``columns: null``."""
    r1, r2 = "11111111111111111111111111111111", "22222222222222222222222222222222"
    steps = [Step(status=504, headers=[], body=b"{}", request_id=None, row_ids=[r1, r2])]
    history = [_row(id=r1), _row(id=r2)]
    rec = _rec(steps=steps, engine=[_eng(1, b'{"n": 1}')], history=history)
    with pytest.raises(ValueError, match="step 1: 2 rows"):
        normalise(rec, _case())


def test_headers_sorted_by_name_stably() -> None:
    """Header order across names is not pinned; repeated names keep their relative order."""
    step = Step(
        status=200,
        headers=[("X-B", "1"), ("a-header", "x"), ("x-b", "2"), ("Content-Type", "t")],
        body=b"",
        request_id=None,
    )
    eng = EngineRequest(
        method="POST", path="/", headers=[("X-Z", "1"), ("Content-Type", "j")], body=b"", step=1
    )
    files = normalise(_rec(steps=[step], engine=[eng]), _case())
    assert _json(files, "response.json")[0]["headers"] == [
        ["a-header", "x"],
        ["content-type", "t"],
        ["x-b", "1"],
        ["x-b", "2"],
    ]
    assert _json(files, "engine_request.json")[0]["headers"] == [
        ["content-type", "j"],
        ["x-z", "1"],
    ]


def test_output_is_deterministic() -> None:
    a = normalise(_rec(), _case())
    b = normalise(_rec(), _case())
    assert a == b
    for name, data in a.items():
        if name.endswith(".json"):
            text = data.decode()
            assert text.endswith("}\n") or text.endswith("]\n"), name
            assert (
                json.dumps(json.loads(text), sort_keys=True, indent=1, ensure_ascii=False) + "\n"
                == text
            )


def test_per_key_and_row_values_replaced() -> None:
    """Values minted per key or per server (found by --twice): the fallback kvsig session
    (``f:`` + a digest over the key's scope), the session ref (keyed by the server's cookie
    secret and the key id) and the model's variant row id. Equality is kept; the other
    kvsig ids are pinned as recorded."""
    sess = "3e73ad729b4ee7b90b4509934f7d5bb9"
    ref = "68b9d97f5ce7dee5fd6c54d01c4e0f6b"
    row = _row(kvsig_session=f"f:{sess}", kvsig_sess_ref=ref, variant_id="de73ec861107c9a4")
    rec = _rec(
        history=[
            row,
            _row(
                id="11112222333344445555666677778888",
                **{
                    "kvsig_session": f"f:{sess}",
                    "kvsig_sess_ref": ref,
                    "variant_id": "de73ec861107c9a4",
                },
            ),
        ]
    )
    files = normalise(rec, _case())
    rows = _json(files, "history.json")
    for r in rows:
        assert r["kvsig_session"] == "f:<session:1>"
        assert r["kvsig_sess_ref"] == "<sessref:1>"
        assert r["variant_id"] == "<variant:1>"
        assert r["kvsig_head"] == "02aa"
    cols = _json(files, "kvsig.json")["steps"][0]["columns"]
    assert cols["kvsig_session"] == "f:<session:1>"
    assert cols["kvsig_sess_ref"] == "<sessref:1>"
    # A session the client named is not per key: it stays.
    kept = _row(kvsig_session="c:client-session-1")
    assert (
        _json(normalise(_rec(history=[kept]), _case()), "history.json")[0]["kvsig_session"]
        == "c:client-session-1"
    )


def test_known_value_inside_a_longer_id_is_not_replaced() -> None:
    """A known id is replaced only as a whole token, never inside a longer hex value."""
    variant = "de73ec861107c9a4"
    longer = "02" + variant + "0011223344556677"
    row = _row(variant_id=variant, kvsig_node=longer)
    out = _json(normalise(_rec(history=[row]), _case()), "history.json")[0]
    assert out["variant_id"] == "<variant:1>"
    assert out["kvsig_node"] == longer


def test_body_end_only_for_a_cut_off_body() -> None:
    resp = _json(normalise(_rec(), _case()), "response.json")
    assert "body_end" not in resp[0]
    rec = _rec()
    rec.steps[0].body_end = "incomplete"
    resp = _json(normalise(rec, _case()), "response.json")
    assert resp[0]["body_end"] == "incomplete"


def test_cookie_keyed_tool_hashes_replaced() -> None:
    """kvsig_toolset and the tool name/argument hashes in tools_out are keyed by the server's
    cookie secret (found by --twice), so they become placeholders; equality is kept."""
    row = _row(
        kvsig_toolset="ed7840a6377edc901223c6ef72f46c7b",
        tools_out='[["other","3ff97f37","15a2c029"],["other","3ff97f37","aaaabbbb"]]',
        lens_version="f1a2996d",
    )
    files = normalise(_rec(history=[row]), _case())
    out = _json(files, "history.json")[0]
    assert out["kvsig_toolset"] == "<toolset:1>"
    assert json.loads(out["tools_out"]) == [
        ["other", "<toolhash:1>", "<toolhash:2>"],
        ["other", "<toolhash:1>", "<toolhash:3>"],
    ]
    assert out["lens_version"] == "f1a2996d"
    assert _json(files, "kvsig.json")["steps"][0]["columns"]["kvsig_toolset"] == "<toolset:1>"


def test_cookie_keyed_session_key_replaced() -> None:
    """A session the client names (Anthropic metadata.user_id) is stored as session_key, a
    hash keyed by the server's cookie secret (found by --twice), and kvsig_session repeats
    it: both become the same placeholder. A null session_key stays null."""
    row = _row(
        session_key="243a1e487690bc41", kvsig_session="243a1e487690bc41", parent_session_key=None
    )
    files = normalise(_rec(history=[row]), _case())
    out = _json(files, "history.json")[0]
    assert out["session_key"] == "<sesskey:1>"
    assert out["kvsig_session"] == "<sesskey:1>"
    assert out["parent_session_key"] is None
    assert _json(files, "kvsig.json")["steps"][0]["columns"]["kvsig_session"] == "<sesskey:1>"


def test_every_case_starts_with_its_own_text() -> None:
    names = case_names()
    assert names, "no golden cases found"
    for name in names:
        load_case(name)  # raises when a step's first prompt text lacks "case <name>:"


def test_first_prompt_text_order() -> None:
    assert first_prompt_text({"system": "s", "messages": [{"content": "m"}]}) == "s"
    assert first_prompt_text({"system": [{"type": "text", "text": "b"}]}) == "b"
    assert first_prompt_text({"messages": [{"content": [{"type": "text", "text": "m"}]}]}) == "m"
    assert first_prompt_text({"input": [{"role": "user", "content": "i"}]}) == "i"
    assert first_prompt_text({"prompt": ["p"]}) == "p"
    assert first_prompt_text({"model": "x"}) is None
    assert first_prompt_text(None) is None
