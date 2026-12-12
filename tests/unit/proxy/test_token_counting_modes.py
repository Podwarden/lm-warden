"""#369: the counting source per model -- the engine's own tokenizer, else the engine's
/tokenize, else a character estimate.

Real tiny tokenizers on disk (one token per whitespace word) and the fake engine's
/tokenize (one token per word too, but only when its knob is on), so each mode gives a
count the others cannot: a test can tell which source answered.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from app.proxy import tokenizers as tk
from app.proxy.tokenizers import CountingStatus, TokenizerCache
from app.proxy.upstream import UpstreamClients
from app.runtime.variants import Variant
from tests.fakes.fake_vllm import FakeEngine
from tests.fakes.tiny_tokenizer import write_tiny_tokenizer

pytestmark = pytest.mark.asyncio

SHA = "c" * 40
WORDS = ["a", "b", "c", "d", "e"]


def _est(text: str) -> int:
    return max(1, len(text) // 4)


def _snapshot(cache: Path, slug: str, sha: str, *, tokenizer: bool) -> Path:
    root = cache / f"models--{slug}"
    snap = root / "snapshots" / sha
    snap.mkdir(parents=True, exist_ok=True)
    if tokenizer:
        write_tiny_tokenizer(snap, WORDS)
    (snap / "config.json").write_text("{}")
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(sha)
    return snap


class _Sup:
    def __init__(self, port: int | None, descriptor: dict[str, Any]) -> None:
        self.port = port
        self.descriptor = descriptor

    def get_port(self, model_id: str) -> int | None:
        return self.port

    def get_host(self, model_id: str) -> str | None:
        return "127.0.0.1"

    def get_generation(self, model_id: str) -> int:
        return 1

    def get_engine_model_id(self, model_id: str) -> str | None:
        return "served-m"

    def get_variant(self, model_id: str) -> Variant:
        return Variant(
            id="v1", model_id=model_id, served_model_name="m", descriptor=self.descriptor
        )


def _descriptor(**kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "backend": "vllm",
        "hf_revision": "main",
        "hf_commit": SHA,
        "tokenizer_repo": None,
        "extra_args": [],
    }
    d.update(kw)
    return d


def _model(mid: str = "m1", hf_repo: str = "o/m") -> SimpleNamespace:
    return SimpleNamespace(
        id=mid,
        hf_repo=hf_repo,
        tokenizer_repo=None,
        extra_args=[],
        hf_revision="main",
        backend="vllm",
    )


@pytest.fixture
async def engine():
    async with FakeEngine(served_model_name="served-m") as eng:
        yield eng


@pytest.fixture
async def state(tmp_path: Path, engine: FakeEngine):
    st = SimpleNamespace(
        supervisor=_Sup(engine.port, _descriptor()),
        upstream_clients=UpstreamClients(),
        settings=SimpleNamespace(hf_cache_dir=tmp_path / "cache"),
    )
    (tmp_path / "cache").mkdir()
    yield st
    await st.upstream_clients.aclose_all()


def _cache(state: Any) -> TokenizerCache:
    return TokenizerCache(state=state, engine_fallback=True)


async def test_tokenizer_mode_via_extra_args_tokenizer_path(state, engine, tmp_path):
    cache_dir = tmp_path / "cache"
    snap = _snapshot(cache_dir, "o--m", SHA, tokenizer=False)  # only config.json at the root
    compat = snap / "tokenizer-compat"
    write_tiny_tokenizer(compat, WORDS)
    state.supervisor.descriptor = _descriptor(
        extra_args=["--tokenizer", str(compat), "--tokenizer-revision", SHA]
    )
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c") == 3
    st = cache.status("m1")
    assert st is not None and st.mode == "tokenizer"
    assert st.source is not None and str(compat) in st.source
    assert engine.knobs.tokenize_seen == []


async def test_tokenizer_mode_via_tokenizer_repo_at_branch(state, engine, tmp_path):
    _snapshot(tmp_path / "cache", "o--tok", SHA, tokenizer=True)
    state.supervisor.descriptor = _descriptor(tokenizer_repo="o/tok")
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c d") == 4
    st = cache.status("m1")
    assert st is not None and st.mode == "tokenizer" and "o/tok" in (st.source or "")
    assert engine.knobs.tokenize_seen == []


async def test_tokenizer_mode_via_hf_repo_at_commit(state, engine, tmp_path):
    _snapshot(tmp_path / "cache", "o--m", SHA, tokenizer=True)
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b") == 2
    st = cache.status("m1")
    assert st is not None and st.mode == "tokenizer" and SHA in (st.source or "")
    assert engine.knobs.tokenize_seen == []


async def test_engine_mode_when_no_local_tokenizer(state, engine, caplog):
    engine.set(tokenize=True)
    cache = _cache(state)
    with caplog.at_level(logging.WARNING):
        assert await cache.count(_model(), "a b c d e") == 5
        assert await cache.count(_model(), "a b") == 2
    st = cache.status("m1")
    assert st is not None and st.mode == "engine"
    assert "o/m" in st.reason
    assert st.source == "engine:vllm"
    assert engine.knobs.tokenize_seen[-1]["model"] == "served-m"
    assert cache.estimating() == frozenset()
    logged = [r.getMessage() for r in caplog.records if "/tokenize" in r.getMessage()]
    assert len(logged) == 1 and "counting through the engine's /tokenize" in logged[0]


async def test_engine_path_invisible_to_warden_is_engine_mode(state, engine):
    state.supervisor.descriptor = _descriptor(extra_args=["--tokenizer", "/nonexistent/dir"])
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c") == 3
    st = cache.status("m1")
    assert st is not None and st.mode == "engine"
    assert "/nonexistent/dir" in st.reason


async def test_a_tokenizer_outside_the_cache_is_engine_mode(state, engine, tmp_path):
    """A readable tokenizer outside VW_HF_CACHE_DIR is refused, not loaded: the engine
    counts, and the reason says why (final review I1)."""
    write_tiny_tokenizer(tmp_path / "outside", WORDS)
    state.supervisor.descriptor = _descriptor(extra_args=["--tokenizer", str(tmp_path / "outside")])
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c") == 3
    st = cache.status("m1")
    assert st is not None and st.mode == "engine"
    assert "is outside the model cache" in st.reason
    assert len(engine.knobs.tokenize_seen) == 1


async def test_estimate_when_engine_404(state, engine, caplog):
    engine.set(tokenize=False)
    cache = _cache(state)
    text = "hello there, a longer text"
    with caplog.at_level(logging.WARNING):
        assert await cache.count(_model(), text) == _est(text)
        assert len(engine.knobs.tokenize_seen) == 1
        assert await cache.count(_model(), text) == _est(text)
    assert len(engine.knobs.tokenize_seen) == 1
    st = cache.status("m1")
    assert st is not None and st.mode == "estimate"
    assert cache.estimating() == frozenset({"o/m"})
    warn = [r.getMessage() for r in caplog.records if "estimat" in r.getMessage().lower()]
    assert len(warn) == 1
    assert "CHARACTER ESTIMATE" in warn[0]
    assert (
        "the counting source is the engine's own --tokenizer / tokenizer_repo / hf_repo"
        in (warn[0])
    )


async def test_engine_timeout_estimates_and_backs_off(state, engine, monkeypatch):
    monkeypatch.setattr(tk, "ENGINE_TOKENIZE_TIMEOUT_S", 0.05)
    engine.set(tokenize=True, tokenize_delay_s=5.0)
    cache = _cache(state)
    text = "a b c d e f g h"
    t0 = time.monotonic()
    assert await cache.count(_model(), text) == _est(text)
    assert time.monotonic() - t0 < 0.5
    assert len(engine.knobs.tokenize_seen) == 1
    assert await cache.count(_model(), text) == _est(text)
    assert len(engine.knobs.tokenize_seen) == 1
    st = cache.status("m1")
    assert st is not None and st.mode == "estimate"


async def test_live_count_never_calls_engine(state, engine):
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c") == 3
    before = cache.status("m1")
    seen = len(engine.knobs.tokenize_seen)
    text = "a b c d e f g h i j"
    assert await cache.count(_model(), text, live=True) == _est(text)
    assert len(engine.knobs.tokenize_seen) == seen
    assert cache.status("m1") == before


async def test_live_count_on_a_fresh_model_never_calls_engine(state, engine):
    engine.set(tokenize=True)
    cache = _cache(state)
    text = "a b c d e f g h i j"
    assert await cache.count(_model(), text, live=True) == _est(text)
    assert engine.knobs.tokenize_seen == []


async def test_evict_then_fixed_source_reports_tokenizer(state, engine, tmp_path):
    engine.set(tokenize=False)
    cache = _cache(state)
    await cache.count(_model(), "a b c")
    assert cache.status("m1").mode == "estimate"  # type: ignore[union-attr]
    assert cache.estimating() == frozenset({"o/m"})
    # The operator fixes the row and reloads: the unload evicts, the new launch fixes a new
    # variant whose descriptor names a tokenizer the warden can read.
    assert await cache.evict("m1") == 0
    assert cache.status("m1") is None
    _snapshot(tmp_path / "cache", "o--tok", SHA, tokenizer=True)
    state.supervisor.descriptor = _descriptor(tokenizer_repo="o/tok")
    assert await cache.count(_model(), "a b c") == 3
    assert cache.status("m1").mode == "tokenizer"  # type: ignore[union-attr]
    assert cache.estimating() == frozenset()


async def test_evict_keeps_a_tokenizer_another_model_uses(state, engine, tmp_path):
    _snapshot(tmp_path / "cache", "o--m", SHA, tokenizer=True)
    cache = _cache(state)
    await cache.count(_model("m1"), "a")
    await cache.count(_model("m2"), "a")
    assert cache.size() == 1
    assert await cache.evict("m1") == 0
    assert cache.size() == 1
    assert await cache.evict("m2") == 1
    assert cache.size() == 0


async def test_engine_fallback_off_by_default_in_tests(state, engine):
    """Pins the conftest switch: unit tests never POST /tokenize unless they opt in."""
    engine.set(tokenize=True)
    cache = TokenizerCache(state=state)
    text = "a b c d e f g h"
    assert await cache.count(_model(), text) == _est(text)
    assert engine.knobs.tokenize_seen == []
    assert cache.status("m1").mode == "estimate"  # type: ignore[union-attr]


async def test_no_engine_port_estimates(state, engine):
    engine.set(tokenize=True)
    state.supervisor.port = None
    cache = _cache(state)
    text = "a b c d e f g h"
    assert await cache.count(_model(), text) == _est(text)
    assert engine.knobs.tokenize_seen == []
    assert cache.status("m1").mode == "estimate"  # type: ignore[union-attr]


BAD = "abc \ud800 def ghi jkl mno"  # a lone surrogate: valid JSON, not UTF-8 encodable


async def test_an_unencodable_text_never_raises(state, engine):
    """Nothing in the counting path may raise into the request, and one request's text
    must not move the whole model: the bad text is estimated alone, the status and the
    engine back-off are untouched, and the next normal text still goes to the engine."""
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b") == 2
    before = cache.status("m1")
    seen = len(engine.knobs.tokenize_seen)
    assert await cache.count(_model(), BAD) == _est(BAD)
    assert "m1" not in cache._engine_until
    assert cache.status("m1") == before
    assert len(engine.knobs.tokenize_seen) == seen  # refused before it was sent
    assert await cache.count(_model(), "a b c d") == 4
    assert len(engine.knobs.tokenize_seen) == seen + 1
    assert cache.status("m1") == before


async def test_an_unencodable_text_in_tokenizer_mode_is_per_call(state, engine, tmp_path):
    _snapshot(tmp_path / "cache", "o--m", SHA, tokenizer=True)
    engine.set(tokenize=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c") == 3
    before = cache.status("m1")
    assert before is not None and before.mode == "tokenizer"
    n = await cache.count(_model(), BAD)
    assert isinstance(n, int) and n > 0
    assert cache.status("m1") == before
    assert "m1" not in cache._engine_until
    assert cache._failed_until == {}
    assert engine.knobs.tokenize_seen == []
    assert await cache.count(_model(), "a b c d") == 4
    assert cache.status("m1") == before


async def test_an_engine_4xx_for_one_text_is_per_call(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        if b"refuse" in req.content:
            return httpx.Response(400, json={"error": "bad prompt"})
        return httpx.Response(200, json={"count": 7})

    st = SimpleNamespace(
        supervisor=_Sup(8000, _descriptor()),
        upstream_clients=UpstreamClients(transport=httpx.MockTransport(handler)),
        settings=SimpleNamespace(hf_cache_dir=tmp_path),
    )
    cache = _cache(st)
    assert await cache.count(_model(), "fine") == 7
    before = cache.status("m1")
    text = "refuse this one please"
    assert await cache.count(_model(), text) == _est(text)
    assert cache.status("m1") == before
    assert "m1" not in cache._engine_until
    assert await cache.count(_model(), "fine again") == 7
    await st.upstream_clients.aclose_all()


async def test_an_engine_5xx_does_back_off(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    st = SimpleNamespace(
        supervisor=_Sup(8000, _descriptor()),
        upstream_clients=UpstreamClients(transport=httpx.MockTransport(handler)),
        settings=SimpleNamespace(hf_cache_dir=tmp_path),
    )
    cache = _cache(st)
    await cache.count(_model(), "x y z")
    assert "m1" in cache._engine_until
    assert cache.status("m1").mode == "estimate"  # type: ignore[union-attr]
    await st.upstream_clients.aclose_all()


async def test_evict_leaves_other_models_failure_memory(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    st = SimpleNamespace(
        supervisor=_Sup(8000, _descriptor()),
        upstream_clients=UpstreamClients(transport=httpx.MockTransport(handler)),
        settings=SimpleNamespace(hf_cache_dir=tmp_path),
    )
    cache = _cache(st)
    await cache.count(_model("a", "o/a"), "x y z")
    await cache.count(_model("b", "o/b"), "x y z")
    assert {"a", "b"} <= set(cache._engine_until)
    assert len(cache._failed_until) == 2
    await cache.evict("a")
    assert "a" not in cache._engine_until
    assert "b" in cache._engine_until
    assert list(cache._failed_until) == ["repo:o/b@" + SHA]
    await st.upstream_clients.aclose_all()


async def test_the_engine_request_carries_no_caller_credentials(tmp_path):
    """The client is the pooled upstream one: no default auth header, no cookie replay."""
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"count": 2}, headers={"set-cookie": "s=1; Path=/"})

    st = SimpleNamespace(
        supervisor=_Sup(8000, _descriptor()),
        upstream_clients=UpstreamClients(transport=httpx.MockTransport(handler)),
        settings=SimpleNamespace(hf_cache_dir=tmp_path),
    )
    cache = _cache(st)
    assert await cache.count(_model(), "x y") == 2
    assert await cache.count(_model(), "x y") == 2
    await st.upstream_clients.aclose_all()
    assert len(seen) == 2
    for r in seen:
        assert "authorization" not in r.headers
        assert "cookie" not in r.headers


async def test_trust_remote_code_never_passed(state, engine, tmp_path, monkeypatch):
    import transformers

    real = transformers.AutoTokenizer.from_pretrained
    calls: list[dict[str, Any]] = []

    def spy(*a: Any, **k: Any) -> Any:
        calls.append(k)
        return real(*a, **k)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", spy)
    _snapshot(tmp_path / "cache", "o--m", SHA, tokenizer=True)
    cache = _cache(state)
    assert await cache.count(_model(), "a b c") == 3
    assert calls
    assert all(k.get("trust_remote_code") is False for k in calls)
    assert all(k.get("local_files_only") is True for k in calls)


async def test_counting_status_as_dict():
    s = CountingStatus("engine", "why", "repo:o/m@main")
    assert s.as_dict() == {"mode": "engine", "reason": "why", "source": "repo:o/m@main"}


async def test_an_encode_failure_is_per_call(state, engine, monkeypatch):
    """A text the local tokenizer cannot encode is estimated alone: the model stays in
    tokenizer mode and the engine is not asked."""

    class _Picky:
        def encode(self, text: str) -> list[int]:
            if "bad" in text:
                raise ValueError("bad input")
            return list(range(len(text.split())))

    async def get(source: Any) -> Any:
        return _Picky()

    engine.set(tokenize=True)
    cache = _cache(state)
    monkeypatch.setattr(cache, "_get", get)
    assert await cache.count(_model(), "a b c") == 3
    before = cache.status("m1")
    assert before is not None and before.mode == "tokenizer"
    text = "bad text that is long"
    assert await cache.count(_model(), text) == _est(text)
    assert cache.status("m1") == before
    assert engine.knobs.tokenize_seen == []


# ---- persistent per-call faults are not hidden (final review M1) --------------------


async def test_an_engine_refusing_every_text_flips_to_estimate_then_recovers(tmp_path):
    """A llama-server with --api-key answers 401 to every /tokenize: after
    PER_CALL_FAULTS_TO_ESTIMATE in a row the model reports estimate (no back-off armed),
    and the next success restores engine mode."""
    refuse = {"on": False}

    def handler(req: httpx.Request) -> httpx.Response:
        if refuse["on"]:
            return httpx.Response(401, json={"error": "no key"})
        return httpx.Response(200, json={"count": 7})

    st = SimpleNamespace(
        supervisor=_Sup(8000, _descriptor()),
        upstream_clients=UpstreamClients(transport=httpx.MockTransport(handler)),
        settings=SimpleNamespace(hf_cache_dir=tmp_path),
    )
    cache = _cache(st)
    assert await cache.count(_model(), "fine") == 7
    assert cache.status("m1").mode == "engine"  # type: ignore[union-attr]
    refuse["on"] = True
    text = "refused text here"
    for _ in range(tk.PER_CALL_FAULTS_TO_ESTIMATE - 1):
        assert await cache.count(_model(), text) == _est(text)
    assert cache.status("m1").mode == "engine"  # type: ignore[union-attr]
    assert await cache.count(_model(), text) == _est(text)
    st_ = cache.status("m1")
    assert st_ is not None and st_.mode == "estimate"
    assert "texts in a row" in st_.reason and "401" in st_.reason
    assert cache.estimating() == frozenset({"o/m"})
    assert "m1" not in cache._engine_until
    refuse["on"] = False
    assert await cache.count(_model(), "fine again") == 7
    assert cache.status("m1").mode == "engine"  # type: ignore[union-attr]
    assert cache.estimating() == frozenset()
    await st.upstream_clients.aclose_all()


async def test_a_tokenizer_failing_every_encode_flips_to_estimate_then_recovers(
    state, engine, monkeypatch
):
    broken = {"on": False}

    class _Tok:
        def encode(self, text: str) -> list[int]:
            if broken["on"]:
                raise ValueError("cannot encode")
            return list(range(len(text.split())))

    async def get(source: Any) -> Any:
        return _Tok()

    engine.set(tokenize=True)
    cache = _cache(state)
    monkeypatch.setattr(cache, "_get", get)
    assert await cache.count(_model(), "a b c") == 3
    broken["on"] = True
    text = "x y z w v"
    for _ in range(tk.PER_CALL_FAULTS_TO_ESTIMATE - 1):
        assert await cache.count(_model(), text) == _est(text)
        assert await cache.count(_model(), text, live=True) == _est(text)  # live: not counted
    assert cache.status("m1").mode == "tokenizer"  # type: ignore[union-attr]
    await cache.count(_model(), text)
    st = cache.status("m1")
    assert st is not None and st.mode == "estimate" and "cannot encode" in st.reason
    assert engine.knobs.tokenize_seen == []
    broken["on"] = False
    assert await cache.count(_model(), "a b") == 2
    assert cache.status("m1").mode == "tokenizer"  # type: ignore[union-attr]


async def test_a_success_resets_the_fault_run(state, engine, monkeypatch):
    n = {"i": 0}

    class _Tok:
        def encode(self, text: str) -> list[int]:
            n["i"] += 1
            if n["i"] % 2 == 0:
                raise ValueError("every other one")
            return [1]

    async def get(source: Any) -> Any:
        return _Tok()

    cache = _cache(state)
    monkeypatch.setattr(cache, "_get", get)
    for _ in range(tk.PER_CALL_FAULTS_TO_ESTIMATE * 3):
        await cache.count(_model(), "a")
    assert cache.status("m1").mode == "tokenizer"  # type: ignore[union-attr]


# ---- a cache hit never waits behind another source's load (final review M2) ---------


async def test_a_cache_hit_does_not_wait_for_another_load(state, monkeypatch, tmp_path):
    import asyncio
    import threading

    _snapshot(tmp_path / "cache", "o--m", SHA, tokenizer=True)
    cache = _cache(state)
    assert await cache.count(_model("m1", "o/m"), "a b") == 2  # o/m is now cached

    release = threading.Event()
    real = tk.load_local

    def slow(source: Any, d: Path) -> Any:
        if source.ref == "o/slow":
            release.wait(5)
        return real(source, d)

    monkeypatch.setattr(tk, "load_local", slow)
    slow_task = asyncio.create_task(cache.count(_model("m2", "o/slow"), "a b"))
    await asyncio.sleep(0.05)
    try:
        assert await asyncio.wait_for(cache.count(_model("m1", "o/m"), "a b c"), 1.0) == 3
    finally:
        release.set()
        await slow_task
