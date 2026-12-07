"""Unit tests for the prompt-shaping stage (#363)."""

from __future__ import annotations

import json
import os
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.proxy import shaping
from app.proxy.shaping import (
    RULES,
    SHAPING_HEADER,
    Rule,
    RuleOutcome,
    ShapeContext,
    ShapeRecord,
    header_value,
    request_opted_out,
    resolve_opt_out,
    shape,
)


def _ctx(**kw):
    token = SimpleNamespace(thinking_policy=kw.get("policy"), prompt_diet=kw.get("diet"))
    model = SimpleNamespace(thinking_policy=None, hf_repo=kw.get("hf_repo"))
    return ShapeContext(token, model, None, None)


def _body(**extra):
    d = {"model": "m", "messages": [{"role": "user", "content": "hi"}], **extra}
    return json.dumps(d).encode(), d


def test_no_rule_changes_keeps_bytes():
    body, bj = _body()
    res = shape(body, bj, _ctx())
    assert res.body is body
    assert res.body_json is bj
    assert res.record.json() is None


def test_rule_order_is_thinking_alias_inkling_diet():
    assert [r.name for r in RULES] == [
        "thinking/1",
        "alias-params/1",
        "inkling-effort/1",
        "diet/1",
    ]
    assert all(r.category == "policy" for r in RULES)


def test_failing_rule_is_skipped_and_later_rules_run():
    def boom(bj, ctx):
        raise RuntimeError("x")

    def ok(bj, ctx):
        bj["temperature"] = 0.5
        return RuleOutcome(True)

    rules = (Rule("boom/1", 1, "policy", boom), Rule("ok/1", 1, "policy", ok))
    body, bj = _body()
    res = shape(body, bj, _ctx(), rules)
    assert res.record.skipped == [{"rule": "boom/1", "why": "error"}]
    assert res.record.rules == ["ok/1"]
    assert json.loads(res.body)["temperature"] == 0.5


def test_failing_rule_keeps_body_bytes():
    def boom(bj, ctx):
        raise RuntimeError("x")

    body, bj = _body()
    res = shape(body, bj, _ctx(), (Rule("boom/1", 1, "policy", boom),))
    assert res.body is body


def test_diet_works_on_a_copy():
    body, bj = _body()
    before = json.loads(json.dumps(bj))

    def halfway(trial, diet):
        trial["messages"].clear()
        raise RuntimeError("boom")

    with patch.object(shaping, "apply_diet", halfway):
        res = shape(
            body,
            bj,
            _ctx(diet={"strip_tools": ["ls"], "strip_reasoning": "before_last_user"}),
        )
    assert bj == before
    assert res.body is body
    assert res.record.skipped == [{"rule": "diet/1", "why": "error"}]


def test_thinking_forced_off_set_even_without_change():
    body, bj = _body(chat_template_kwargs={"enable_thinking": False})
    res = shape(body, bj, _ctx(policy="off"))
    assert res.record.thinking_forced_off is True
    assert res.body is body
    assert res.record.json() is None


def test_inkling_effort_follows_the_thinking_policy():
    # thinking/1 sets enable_thinking=false, then inkling-effort/1 maps it for an
    # Inkling model: the rules run in order on the same document.
    body, bj = _body()
    res = shape(body, bj, _ctx(policy="off", hf_repo="inkling-ai/Inkling-2-Mini"))
    assert json.loads(res.body)["chat_template_kwargs"] == {
        "enable_thinking": False,
        "reasoning_effort": "none",
    }
    assert res.record.rules == ["thinking/1", "inkling-effort/1"]
    assert res.record.cache_rules == []


def test_inkling_effort_keeps_explicit_effort_and_other_models():
    kw = {"enable_thinking": False, "reasoning_effort": "low"}
    body, bj = _body(chat_template_kwargs=dict(kw))
    res = shape(body, bj, _ctx(hf_repo="inkling-ai/Inkling-2-Mini"))
    assert res.body is body
    assert res.record.rules == []
    body, bj = _body(chat_template_kwargs={"enable_thinking": False})
    res = shape(body, bj, _ctx(hf_repo="Qwen/Qwen3-8B"))
    assert res.body is body
    assert "reasoning_effort" not in res.body_json["chat_template_kwargs"]


def test_failing_rule_partial_edits_do_not_leak():
    def partial(bj, ctx):
        bj["x"] = 1
        raise RuntimeError("x")

    def change(bj, ctx):
        bj["temperature"] = 0.5
        return RuleOutcome(True)

    body, bj = _body()
    res = shape(
        body,
        bj,
        _ctx(),
        (Rule("partial/1", 1, "policy", partial), Rule("ok/1", 1, "policy", change)),
    )
    out = json.loads(res.body)
    assert "x" not in out and "x" not in res.body_json
    assert out["temperature"] == 0.5


@pytest.mark.perf
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing test, flaky on shared runners")
def test_shape_overhead_under_1ms():
    msgs = [{"role": "user", "content": "x" * 1000} for _ in range(200)]
    bj = {"model": "m", "messages": msgs}
    body = json.dumps(bj).encode()
    assert len(body) > 200_000
    ctx = _ctx()
    times = []
    for _ in range(200):
        t = time.perf_counter()
        shape(body, bj, ctx)
        times.append(time.perf_counter() - t)
    med = statistics.median(times)
    print(f"shape() median: {med * 1000:.4f} ms")
    assert med < 0.001


@pytest.mark.perf
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timing test, flaky on shared runners")
def test_shape_overhead_policy_rule_is_one_reserialisation():
    # Thinking off on a 200 KB body: the one json.dumps develop always did, and
    # nothing more. thinking/1 does not touch the chain, so routes.py builds no
    # second (pre-stage) chain for it.
    msgs = [{"role": "user", "content": "x" * 1000} for _ in range(200)]
    ctx = _ctx(policy="off")
    times, dumps = [], []
    for _ in range(100):
        bj = {"model": "m", "messages": [dict(m) for m in msgs]}
        body = json.dumps(bj).encode()
        t = time.perf_counter()
        res = shape(body, bj, ctx)
        times.append(time.perf_counter() - t)
        assert res.record.rules == ["thinking/1"]
        assert res.record.chain_touched is False
        t = time.perf_counter()
        json.dumps(res.body_json).encode()
        dumps.append(time.perf_counter() - t)
    assert len(body) > 200_000
    med, base = statistics.median(times), statistics.median(dumps)
    print(f"shape() thinking-off median: {med * 1000:.4f} ms (json.dumps {base * 1000:.4f} ms)")
    assert med < base * 1.5 + 0.0005


def test_rules_declare_what_touches_the_chain():
    assert {r.name: r.touches_chain for r in RULES} == {
        "thinking/1": False,
        "alias-params/1": False,
        "inkling-effort/1": False,
        "diet/1": True,
    }
    assert Rule("t/1", 1, "cache", lambda bj, ctx: RuleOutcome(False)).touches_chain is False


def test_record_chain_touched_only_for_an_applied_touching_rule():
    def change(bj, ctx):
        bj["messages"].append({"role": "user", "content": "y"})
        return RuleOutcome(True)

    def noop(bj, ctx):
        return RuleOutcome(False)

    body, bj = _body()
    res = shape(body, bj, _ctx(), (Rule("n/1", 1, "cache", noop, touches_chain=True),))
    assert res.record.chain_touched is False
    res = shape(*_body(), _ctx(), (Rule("c/1", 1, "cache", change, touches_chain=True),))
    assert res.record.chain_touched is True
    res = shape(*_body(), _ctx(policy="off"))
    assert res.record.rules == ["thinking/1"] and res.record.chain_touched is False
    assert "chain_touched" not in (res.record.json() or "")


def test_request_opt_out_spellings():
    assert SHAPING_HEADER == "X-LMW-Prompt-Shaping"
    for v in ("off", "OFF", " Off "):
        assert request_opted_out({"x-lmw-prompt-shaping": v}) is True
        assert request_opted_out({"X-LMW-PROMPT-SHAPING": v}) is True
    for v in ("0", "false", "on", ""):
        assert request_opted_out({"x-lmw-prompt-shaping": v}) is False
    assert request_opted_out({}) is False


def test_resolve_precedence_any_off_wins():
    import itertools

    for inst, model, adm, hold, req in itertools.product((True, False), repeat=5):
        got = resolve_opt_out(
            install_on=inst,
            model_on=model,
            key_admin_off=adm,
            key_holder_off=hold,
            request_off=req,
        )
        if not inst:
            want = "off:install"
        elif not model:
            want = "off:model"
        elif adm or hold:
            want = "off:key"
        elif req:
            want = "off:request"
        else:
            want = None
        assert got == want


def test_opt_out_skips_cache_rules_not_policy_rules():
    calls: list[str] = []

    def cache(bj, ctx):
        calls.append("cache")
        bj["top_k"] = 5
        return RuleOutcome(True)

    def policy(bj, ctx):
        calls.append("policy")
        bj["temperature"] = 0.5
        return RuleOutcome(True)

    rules = (Rule("test-cache", 1, "cache", cache), Rule("pol/1", 1, "policy", policy))
    token = SimpleNamespace(thinking_policy=None, prompt_diet=None)
    ctx = ShapeContext(token, SimpleNamespace(thinking_policy=None), None, "off:key")
    body, bj = _body()
    res = shape(body, bj, ctx, rules)
    assert calls == ["policy"]
    assert res.record.skipped == [{"rule": "test-cache", "why": "off:key"}]
    assert res.record.rules == ["pol/1"] and res.record.cache_rules == []
    assert json.loads(res.body)["temperature"] == 0.5

    calls.clear()
    res = shape(*_body(), ShapeContext(token, None, None, None), rules)
    assert calls == ["cache", "policy"]
    assert res.record.cache_rules == ["test-cache"]


def test_header_value():
    assert header_value(ShapeRecord(), None) == "none"
    assert header_value(ShapeRecord(), "off:model") == "off:model"
    rec = ShapeRecord(rules=["a", "p/1", "b"], cache_rules=["a", "b"])
    assert header_value(rec, None) == "a,b"
    assert header_value(rec, "off:key") == "a,b"
    assert header_value(ShapeRecord(rules=["p/1"]), None) == "none"


def test_request_opt_out_any_duplicate_off_wins():
    from starlette.datastructures import Headers

    h = Headers(raw=[(b"x-lmw-prompt-shaping", b"on"), (b"x-lmw-prompt-shaping", b"off")])
    assert request_opted_out(h) is True
    h = Headers(raw=[(b"x-lmw-prompt-shaping", b"off"), (b"x-lmw-prompt-shaping", b"on")])
    assert request_opted_out(h) is True
    assert request_opted_out(Headers(raw=[(b"x-lmw-prompt-shaping", b"on")])) is False
