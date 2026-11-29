"""The cache manager: one policy, adapter per engine, same behaviour when there is none."""

from __future__ import annotations

from types import SimpleNamespace

from app.tiering import capabilities
from app.tiering.adapter import CachePlan, CachePolicy, RequestCtx
from app.tiering.llamacpp import CAPABILITIES, LlamaCppAdapter
from app.tiering.manager import CacheManager, session_hash


def _model(backend="llamacpp", **kw):
    d = dict(id="m", backend=backend, cache_tier="on", extra_args=[])
    d.update(kw)
    return SimpleNamespace(**d)


def _ctx(model, tmp_path):
    return RequestCtx(
        model=model,
        epoch="e",
        session="s",
        prompt_tokens=10,
        client=None,
        base_url="http://x",
        directory=tmp_path,
    )


async def test_engine_without_an_adapter_is_forwarded_untouched(tmp_path):
    mgr = CacheManager()
    for backend in ("vllm", "mlx", "sglang", None):
        m = _model(backend)
        assert mgr.adapter_for(m) is None
        assert mgr.active(m) is False
        assert mgr.reserved_fields(m) == ()
        assert await mgr.prepare(_ctx(m, tmp_path)) is None
        mgr.dispatched(m, None)
        mgr.settle(m, None, SimpleNamespace(), ok=True, prompt_tokens=1)  # no error
        assert mgr.stats(m) is None


async def test_opted_out_model_gets_no_plan(tmp_path):
    mgr = CacheManager()
    m = _model(cache_tier="off")
    assert await mgr.prepare(_ctx(m, tmp_path)) is None


async def test_a_failing_adapter_never_fails_the_request(tmp_path):
    class Boom(LlamaCppAdapter):
        async def plan(self, ctx, policy):
            raise RuntimeError("boom")

    mgr = CacheManager({"llamacpp": Boom()})
    assert await mgr.prepare(_ctx(_model(), tmp_path)) is None


def test_session_hash_is_scoped_to_key_and_model():
    a = session_hash("k1", "m", "sess")
    assert a == session_hash("k1", "m", "sess")
    assert a != session_hash("k2", "m", "sess") and a != session_hash("k1", "m2", "sess")
    assert "sess" not in a


def test_policy_reads_the_model_row():
    p = CachePolicy.from_model(
        SimpleNamespace(cache_tier="on", cache_min_tokens=5000, cache_max_gb=2)
    )
    assert (p.enabled, p.min_tokens, p.max_bytes) == (True, 5000, 2_000_000_000)
    assert CachePolicy.from_model(SimpleNamespace(cache_tier="off")).enabled is False
    d = CachePolicy.from_model(SimpleNamespace())
    assert (d.enabled, d.min_tokens, d.max_bytes) == (True, 32768, 60_000_000_000)


def test_capability_records_say_what_each_engine_offers():
    assert CAPABILITIES.session_state_io and CAPABILITIES.request_pinning
    assert CAPABILITIES.shared_pool_limits_restore and not CAPABILITIES.block_tiers
    assert capabilities.VLLM.block_tiers and capabilities.VLLM.per_key_isolation
    assert not any(vars(capabilities.MLX).values()) or capabilities.MLX.reload_only
    assert not capabilities.MLX.session_state_io and not capabilities.MLX.disk_tier
    assert capabilities.SGLANG.block_tiers and capabilities.SGLANG.disk_tier
    assert set(capabilities.BY_BACKEND) == {"vllm", "mlx", "sglang"}


def test_plan_without_edits_is_not_pinned():
    assert CachePlan().pinned is False
    assert CachePlan(body_edits={"id_slot": 1}).pinned is True
