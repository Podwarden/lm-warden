"""#349: a /v1 request for a model that cannot be served is answered with its
state, the closest name the key may call, and what the key may call instead.

The refusal comes before any stream starts, so a streamed request gets the same
JSON answer. A name outside the key's allow-list is answered as unknown.
"""

import json
import sqlite3
from unittest.mock import AsyncMock, patch

import pytest

from app.db.repos.tokens import hash_token

_MODEL_SQL = (
    "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, gpu_indices, "
    "tensor_parallel_size, dtype, max_model_len, gpu_memory_utilization, "
    "trust_remote_code, extra_args, status, pulled_bytes, pulled_total, last_error, updated_at) "
    "VALUES (?,?,'r','main',?,1,'auto',32768,0.9,0,'[]',?,?,?,?,?)"
)

CHAT = ("/v1/chat/completions", lambda m, s: {"model": m, "stream": s, "messages": []})
COMPL = ("/v1/completions", lambda m, s: {"model": m, "stream": s, "prompt": "hi"})
RESP = ("/v1/responses", lambda m, s: {"model": m, "stream": s, "input": "hi"})
MSGS = (
    "/v1/messages",
    lambda m, s: {
        "model": m,
        "stream": s,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}],
    },
)
COUNT = (
    "/v1/messages/count_tokens",
    lambda m, s: {"model": m, "messages": [{"role": "user", "content": "hi"}]},
)
OPENAI_ROUTES = [CHAT, COMPL, RESP]
ALL_ROUTES = [CHAT, COMPL, RESP, MSGS, COUNT]


def _seed(db_path, models, tokens=None, aliases=()):
    """models: (id, served, status[, pulled_bytes, pulled_total, last_error, updated_at]).
    tokens: [(id, allowed_models)]. aliases: [(name, [target ids], enabled)]."""
    with sqlite3.connect(db_path) as db:
        db.execute(
            "UPDATE setup_state SET step='done', draft=? WHERE id=1",
            (json.dumps({"allowed_gpu_indices": [0]}),),
        )
        for m in models:
            mid, served, status = m[:3]
            extra = list(m[3:]) + [0, None, None, "2026-11-28 08:41:09"][len(m) - 3 :]
            db.execute(_MODEL_SQL, (mid, served, json.dumps([0]), status, *extra[:4]))
        out = {}
        for tid, allowed in tokens or [("tok1", None)]:
            plain = f"vw_unavail_{tid}_1234567890abcdef"
            db.execute(
                "INSERT INTO api_tokens(id, name, prefix, hash, scope, allowed_models, priority) "
                "VALUES (?,?,?,?,?,?,0)",
                (tid, tid, plain[:8], hash_token(plain), "inference", allowed),
            )
            out[tid] = plain
        for name, targets, enabled in aliases:
            db.execute(
                "INSERT INTO model_aliases(id, name, targets, enabled) VALUES (?,?,?,?)",
                (f"alias-{name}", name, json.dumps(targets), enabled),
            )
        db.commit()
    return out


def _post(client, token, route, model, stream=False):
    path, body = route
    with patch("httpx.AsyncClient.send", new=AsyncMock()) as send:
        r = client.post(
            path, headers={"Authorization": f"Bearer {token}"}, json=body(model, stream)
        )
    assert send.call_count == 0  # nothing reaches an engine
    return r


def _lmw(r):
    return r.json()["lmw"]


@pytest.fixture
def served(tmp_data_dir, client):
    client.get("/healthz")
    return tmp_data_dir / "vllm-warden.db"


# -- every state, OpenAI shape ---------------------------------------------------------


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
@pytest.mark.parametrize("stream", [False, True])
def test_unknown_name_suggests_closest(served, client, route, stream):
    t = _seed(served, [("m1", "qwen3.8-flash-next-q2-0", "loaded")])["tok1"]
    client.app.state.supervisor._ports["m1"] = 19001
    r = _post(client, t, route, "qwen3.8-27b", stream)
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert err["code"] == "model_not_found"
    assert err["param"] == "model"
    assert "'qwen3.8-27b' does not exist on this server" in err["message"]
    assert "Did you mean 'qwen3.8-flash-next-q2-0'?" in err["message"]
    assert _lmw(r)["model_status"] == "unknown"
    assert [a["name"] for a in _lmw(r)["available"]] == ["qwen3.8-flash-next-q2-0"]
    assert len(err["message"]) <= 500


def test_unknown_name_without_close_match_has_no_suggestion(served, client):
    t = _seed(served, [("m1", "llama", "loaded")])["tok1"]
    client.app.state.supervisor._ports["m1"] = 19001
    r = _post(client, t, CHAT, "zzzzzzzz")
    assert r.status_code == 404
    assert "Did you mean" not in r.json()["error"]["message"]
    assert "llama" in r.json()["error"]["message"]  # still listed as available


def test_unknown_with_nothing_available(served, client):
    t = _seed(served, [("m1", "a", "pulled")])["tok1"]
    r = _post(client, t, CHAT, "nope")
    assert _lmw(r)["available"] == []
    assert "no model is loaded" in r.json()["error"]["message"].lower()


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
@pytest.mark.parametrize("stream", [False, True])
def test_pulled_not_loaded(served, client, route, stream):
    t = _seed(served, [("m1", "big", "pulled")])["tok1"]
    r = _post(client, t, route, "big", stream)
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_loaded"
    assert (
        "'big' is downloaded but not loaded; an operator can load it"
        in (r.json()["error"]["message"])
    )
    assert _lmw(r)["model_status"] == "pulled"
    assert "retry_after_s" not in _lmw(r)
    assert "retry-after" not in r.headers


def test_registered_not_downloaded(served, client):
    t = _seed(served, [("m1", "big", "registered")])["tok1"]
    r = _post(client, t, CHAT, "big")
    assert r.status_code == 404
    assert "not downloaded" in r.json()["error"]["message"]
    assert _lmw(r)["model_status"] == "registered"


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
@pytest.mark.parametrize("stream", [False, True])
def test_downloading_503_retry_after_percent(served, client, route, stream):
    t = _seed(served, [("m1", "big", "pulling", 620, 1000, None, "2026-11-28 08:41:09")])["tok1"]
    r = _post(client, t, route, "big", stream)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_loading"
    assert "'big' is downloading (62%)" in r.json()["error"]["message"]
    assert int(r.headers["retry-after"]) == _lmw(r)["retry_after_s"] > 0
    assert _lmw(r)["model_status"] == "downloading"
    assert _lmw(r)["download_percent"] == 62


def test_downloading_without_total_has_no_percent(served, client):
    t = _seed(served, [("m1", "big", "pulling", 5, None)])["tok1"]
    r = _post(client, t, CHAT, "big")
    assert r.status_code == 503
    assert "%" not in r.json()["error"]["message"]
    assert "download_percent" not in _lmw(r)


def _track(monkeypatch, model_id, *, usual_total_s, elapsed_s):
    """lmw answers ``GET load-progress/<model_id>`` with a snapshot of a load
    ``elapsed_s`` in whose config usually takes ``usual_total_s`` (None: no
    history); any other model has no load in flight."""
    from app.system import lmw_internal
    from tests.unit.models.test_load_progress_lmw import _raw

    snap = _raw(model_id, 1, dp_size=1)
    snap["usual_total_s"] = usual_total_s
    snap["elapsed_s"] = elapsed_s

    async def load_progress(mid, **_kw):
        return snap if mid == model_id else None

    monkeypatch.setattr(lmw_internal, "load_progress", load_progress)


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
def test_loading_with_eta(served, client, route, monkeypatch):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    _track(monkeypatch, "m1", usual_total_s=300.0, elapsed_s=170.0)
    r = _post(client, t, route, "big", True)
    assert r.status_code == 503
    assert "'big' is loading; ready in about 2 min" in r.json()["error"]["message"]
    assert _lmw(r)["model_status"] == "loading"
    assert 100 <= _lmw(r)["retry_after_s"] <= 135
    assert r.headers["retry-after"] == str(_lmw(r)["retry_after_s"])
    assert 100 <= _lmw(r)["eta_s"] <= 135


def test_loading_without_history_does_not_invent_an_eta(served, client, monkeypatch):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    _track(monkeypatch, "m1", usual_total_s=None, elapsed_s=170.0)
    r = _post(client, t, CHAT, "big")
    assert r.status_code == 503
    assert r.json()["error"]["message"].count("ready in about") == 0
    assert "'big' is loading" in r.json()["error"]["message"]
    assert "eta_s" not in _lmw(r)
    assert int(r.headers["retry-after"]) > 0


def test_loading_past_the_usual_time_says_so_without_eta(served, client, monkeypatch):
    t = _seed(served, [("m1", "big", "loading")])["tok1"]
    _track(monkeypatch, "m1", usual_total_s=60.0, elapsed_s=500.0)
    r = _post(client, t, CHAT, "big")
    assert "ready in about" not in r.json()["error"]["message"]
    assert "eta_s" not in _lmw(r)


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
def test_failed_503_with_time(served, client, route):
    t = _seed(served, [("m1", "big", "failed", 0, None, "oom", "2026-11-28 08:41:09")])["tok1"]
    r = _post(client, t, route, "big")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_failed"
    assert "'big' failed to load at 08:41 UTC" in r.json()["error"]["message"]
    assert _lmw(r)["model_status"] == "failed"
    assert "retry-after" not in r.headers
    assert "oom" not in r.text  # the engine's error text is the operator's, not the client's


def test_loaded_but_engine_not_running(served, client):
    t = _seed(served, [("m1", "big", "loaded")])["tok1"]  # no port registered
    r = _post(client, t, CHAT, "big")
    assert r.status_code == 503
    assert _lmw(r)["model_status"] == "not_running"


# -- aliases ---------------------------------------------------------------------------


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
def test_alias_without_loaded_target(served, client, route):
    t = _seed(
        served,
        [("m1", "a", "pulled"), ("m2", "b", "failed"), ("m3", "ok", "loaded")],
        aliases=[("smart", ["m1", "m2"], 1)],
    )["tok1"]
    client.app.state.supervisor._ports["m3"] = 19003
    r = _post(client, t, route, "smart")
    assert r.status_code == 404
    msg = r.json()["error"]["message"]
    assert "Alias 'smart' has no loaded target (targets: a (pulled), b (failed))" in msg
    assert _lmw(r)["model_status"] == "alias_no_target"
    assert _lmw(r)["alias_targets"] == [
        {"name": "a", "status": "pulled"},
        {"name": "b", "status": "failed"},
    ]
    assert [a["name"] for a in _lmw(r)["available"]] == ["ok"]


def test_alias_emptied_by_deleting_its_model(served, client):
    t = _seed(served, [("m3", "ok", "loaded")], aliases=[("qwen3.8-27b-fp8-model", [], 1)])["tok1"]
    client.app.state.supervisor._ports["m3"] = 19003
    r = _post(client, t, CHAT, "qwen3.8-27b-fp8-model")
    assert r.status_code == 404
    assert "(targets: none)" in r.json()["error"]["message"]


def test_alias_ghost_target_counts_as_none(served, client):
    t = _seed(served, [("m1", "a", "pulled")], aliases=[("dead", ["ghost", "m1"], 1)])["tok1"]
    r = _post(client, t, CHAT, "dead")
    assert "targets: a (pulled))" in r.json()["error"]["message"]


def test_disabled_alias_is_unknown(served, client):
    t = _seed(served, [("m1", "a", "loaded")], aliases=[("off", ["m1"], 0)])["tok1"]
    client.app.state.supervisor._ports["m1"] = 19001
    r = _post(client, t, CHAT, "off")
    assert _lmw(r)["model_status"] == "unknown"


def test_available_lists_alias_and_what_it_resolves_to(served, client):
    t = _seed(
        served,
        [("m1", "alpha", "loaded"), ("m2", "beta", "loaded")],
        aliases=[("lmw-default", ["m2"], 1)],
    )["tok1"]
    client.app.state.supervisor._ports.update({"m1": 19001, "m2": 19002})
    r = _post(client, t, CHAT, "nothing")
    avail = {a["name"]: a for a in _lmw(r)["available"]}
    assert set(avail) == {"alpha", "beta", "lmw-default"}
    assert avail["lmw-default"]["resolves_to"] == "beta"
    assert "resolves_to" not in avail["alpha"]
    assert avail["alpha"]["context_length"] == 32768
    for a in avail.values():
        assert set(a["capabilities"]) == {"tools", "vision", "thinking"}


# -- the allow-list --------------------------------------------------------------------


@pytest.mark.parametrize("route", ALL_ROUTES, ids=lambda r: r[0])
def test_outside_allow_list_is_answered_as_unknown(served, client, route):
    t = _seed(
        served,
        [("m1", "secret-x", "loaded"), ("m2", "open", "loaded"), ("m3", "also-hidden", "pulled")],
        tokens=[("tok1", "open")],
    )["tok1"]
    client.app.state.supervisor._ports.update({"m1": 19001, "m2": 19002})
    for hidden in ("secret-x", "also-hidden"):
        r = _post(client, t, route, hidden)
        assert r.status_code == 404
        assert "does not exist on this server" in r.text
        assert hidden not in json.dumps(_lmw(r)["available"])
        assert [a["name"] for a in _lmw(r)["available"]] == ["open"]
        assert "model_status" in _lmw(r) and _lmw(r)["model_status"] == "unknown"
        assert "not allowed" not in r.text
        assert "downloaded" not in r.text
        assert "retry-after" not in r.headers


def test_unknown_suggestion_never_names_a_hidden_model(served, client):
    t = _seed(
        served,
        [("m1", "qwen3.8-secret", "loaded"), ("m2", "llama", "loaded")],
        tokens=[("tok1", "llama")],
    )["tok1"]
    client.app.state.supervisor._ports.update({"m1": 19001, "m2": 19002})
    r = _post(client, t, CHAT, "qwen3.8-secre")
    assert "qwen3.8-secret" not in r.text


def test_alias_hidden_from_key_is_unknown_even_when_unloaded(served, client):
    t = _seed(
        served,
        [("m1", "a", "pulled"), ("m2", "open", "loaded")],
        tokens=[("tok1", "open")],
        aliases=[("smart", ["m1"], 1)],
    )["tok1"]
    client.app.state.supervisor._ports["m2"] = 19002
    r = _post(client, t, CHAT, "smart")
    assert _lmw(r)["model_status"] == "unknown"
    assert "targets" not in r.text


def test_alias_allowed_by_target_served_name_gets_the_alias_answer(served, client):
    t = _seed(
        served,
        [("m1", "a", "pulled")],
        tokens=[("tok1", "a")],
        aliases=[("smart", ["m1"], 1)],
    )["tok1"]
    r = _post(client, t, CHAT, "smart")
    assert _lmw(r)["model_status"] == "alias_no_target"


# -- Anthropic shape -------------------------------------------------------------------


@pytest.mark.parametrize("route", [MSGS, COUNT], ids=lambda r: r[0])
def test_anthropic_not_found_shape(served, client, route):
    t = _seed(served, [("m1", "big", "pulled")])["tok1"]
    r = _post(client, t, route, "big")
    assert r.status_code == 404
    body = r.json()
    assert body["type"] == "error"
    assert body["error"]["type"] == "not_found_error"
    assert "'big' is downloaded but not loaded" in body["error"]["message"]
    assert body["lmw"]["model_status"] == "pulled"
    assert "code" not in body["error"]


@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_loading_is_overloaded_with_retry_after(served, client, stream):
    t = _seed(served, [("m1", "big", "pulling", 1, 4)])["tok1"]
    r = _post(client, t, MSGS, "big", stream)
    assert r.status_code == 503
    assert r.json()["error"]["type"] == "overloaded_error"
    assert "(25%)" in r.json()["error"]["message"]
    assert int(r.headers["retry-after"]) > 0
    assert r.json()["lmw"]["retry_after_s"] == int(r.headers["retry-after"])


def test_anthropic_unknown_with_suggestion(served, client):
    t = _seed(served, [("m1", "qwen3.8-flash-next-q2-0", "loaded")])["tok1"]
    client.app.state.supervisor._ports["m1"] = 19001
    r = _post(client, t, MSGS, "qwen3.8-27b", True)
    assert r.status_code == 404
    assert "Did you mean 'qwen3.8-flash-next-q2-0'?" in r.json()["error"]["message"]


# -- message size ----------------------------------------------------------------------


def test_message_stays_short_with_many_models(served, client):
    models = [(f"m{i}", f"qwen3.8-flash-next-q2-{i}-with-a-long-name", "loaded") for i in range(40)]
    t = _seed(served, models)["tok1"]
    for i in range(40):
        client.app.state.supervisor._ports[f"m{i}"] = 19000 + i
    r = _post(client, t, CHAT, "nope")
    assert len(r.json()["error"]["message"]) <= 500
    assert "more" in r.json()["error"]["message"]
    assert len(_lmw(r)["available"]) == 40  # the structured list is complete


def test_message_points_to_models_endpoint(served, client):
    t = _seed(served, [("m1", "a", "loaded")])["tok1"]
    client.app.state.supervisor._ports["m1"] = 19001
    r = _post(client, t, CHAT, "zz")
    assert "GET /v1/models" in r.json()["error"]["message"]


# -- history ---------------------------------------------------------------------------


def test_refusal_is_recorded_in_history(served, client):
    t = _seed(served, [("m1", "big", "pulled")])["tok1"]
    recorded = []
    client.app.state.request_history.record = recorded.append
    r = _post(client, t, CHAT, "big")
    assert r.status_code == 404
    assert len(recorded) == 1
    rec = recorded[0]
    assert rec["finish_reason"] == "model_unavailable"
    assert rec["model"] == "big"
    assert rec["token_id"] == "tok1"
    assert rec["completion_tokens"] == 0
    assert r.headers["x-lmw-request-id"] == rec["id"]


def test_unknown_name_refusal_is_recorded_with_requested_name(served, client):
    t = _seed(served, [("m1", "big", "loaded")])["tok1"]
    recorded = []
    client.app.state.request_history.record = recorded.append
    _post(client, t, MSGS, "qwen3.8-27b-fp8-model")
    assert recorded[0]["model"] == "qwen3.8-27b-fp8-model"
    assert recorded[0]["finish_reason"] == "model_unavailable"


def test_hidden_model_refusal_is_recorded_too(served, client):
    t = _seed(served, [("m1", "x", "loaded")], tokens=[("tok1", "y")])["tok1"]
    recorded = []
    client.app.state.request_history.record = recorded.append
    _post(client, t, CHAT, "x")
    assert recorded[0]["finish_reason"] == "model_unavailable"


def test_history_failure_does_not_change_the_answer(served, client):
    t = _seed(served, [("m1", "big", "pulled")])["tok1"]

    def boom(_rec):
        raise RuntimeError("disk full")

    client.app.state.request_history.record = boom
    r = _post(client, t, CHAT, "big")
    assert r.status_code == 404
    assert _lmw(r)["model_status"] == "pulled"


def test_missing_model_field_is_still_400(served, client):
    t = _seed(served, [("m1", "big", "loaded")])["tok1"]
    r = client.post(
        "/v1/chat/completions", headers={"Authorization": f"Bearer {t}"}, json={"messages": []}
    )
    assert r.status_code == 400


@pytest.mark.parametrize("route", OPENAI_ROUTES, ids=lambda r: r[0])
def test_refusal_carries_the_shaping_header(served, client, route):
    t = _seed(served, [("m1", "qwen3.8-flash-next-q2-0", "loaded")])["tok1"]
    r = _post(client, t, route, "qwen3.8-27b")
    assert r.status_code == 404
    assert r.headers["X-LMW-Prompt-Shaping"] == "none"
