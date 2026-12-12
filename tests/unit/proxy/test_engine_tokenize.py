"""The engine's own /tokenize as the exact-count fallback, and its declaration."""

import asyncio
import json

import httpx
import pytest

from app.proxy.engine_tokenize import (
    EngineTokenizeFailed,
    EngineTokenizeRejected,
    EngineTokenizeUnsupported,
    engine_count,
)
from app.runtime.backends.llamacpp import CAPABILITIES as LLAMACPP
from app.runtime.backends.mlx import CAPABILITIES as MLX
from app.runtime.backends.module_backend import _capabilities
from app.runtime.backends.vllm import CAPABILITIES as VLLM
from tests.fakes.fake_vllm import FakeEngine
from tests.unit.runtime.module_fixtures import entry


def _mock(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_vllm_dialect_against_fake_engine():
    async with FakeEngine(served_model_name="m", knobs=None) as eng:
        eng.set(tokenize=True)
        async with httpx.AsyncClient() as c:
            n = await engine_count(
                c,
                f"http://127.0.0.1:{eng.port}",
                "vllm",
                "a b c d",
                engine_model_id="m",
                timeout_s=1.0,
            )
        assert n == 4
        body = eng.knobs.tokenize_seen[-1]
        assert body["add_special_tokens"] is True
        assert body["prompt"] == "a b c d"
        assert body["model"] == "m"
        assert "messages" not in body


async def test_llamacpp_dialect():
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/tokenize"
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"tokens": [1, 2, 3]})

    async with _mock(handler) as c:
        n = await engine_count(
            c, "http://127.0.0.1:9", "llamacpp", "x y", engine_model_id=None, timeout_s=1.0
        )
    assert n == 3
    assert seen[0]["content"] == "x y"
    assert seen[0]["add_special"] is True


async def test_404_is_unsupported():
    async with FakeEngine(served_model_name="m") as eng:
        eng.set(tokenize=False)
        async with httpx.AsyncClient() as c:
            with pytest.raises(EngineTokenizeUnsupported):
                await engine_count(
                    c,
                    f"http://127.0.0.1:{eng.port}",
                    "vllm",
                    "a",
                    engine_model_id="m",
                    timeout_s=1.0,
                )


@pytest.mark.parametrize("status", [405, 422])
async def test_other_unsupported_statuses(status):
    async with _mock(lambda r: httpx.Response(status)) as c:
        with pytest.raises(EngineTokenizeUnsupported):
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a", engine_model_id="m", timeout_s=1.0
            )


async def test_timeout_is_failed():
    async def handler(req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.0)
        return httpx.Response(200, json={"count": 1})

    async with _mock(handler) as c:
        with pytest.raises(EngineTokenizeFailed):
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a", engine_model_id="m", timeout_s=0.05
            )


@pytest.mark.parametrize(
    "resp",
    [
        httpx.Response(500),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"count": "two"}),
        httpx.Response(200, json={"count": True}),
        httpx.Response(200, json={"count": -1}),
        httpx.Response(200, json=[1]),
    ],
)
async def test_bad_answers_are_failed(resp):
    async with _mock(lambda r: resp) as c:
        with pytest.raises(EngineTokenizeFailed):
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a", engine_model_id="m", timeout_s=1.0
            )


async def test_connection_error_and_unknown_dialect_are_failed():
    def boom(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    async with _mock(boom) as c:
        with pytest.raises(EngineTokenizeFailed):
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a", engine_model_id="m", timeout_s=1.0
            )
        with pytest.raises(EngineTokenizeFailed):
            await engine_count(
                c, "http://127.0.0.1:9", "bogus", "a", engine_model_id="m", timeout_s=1.0
            )


def test_capabilities_declare_dialect():
    assert VLLM.tokenize_dialect == "vllm"
    assert LLAMACPP.tokenize_dialect == "llamacpp"
    assert MLX.tokenize_dialect is None
    e = entry("strata-like")
    assert "tokenize_dialect" not in e["capabilities"]
    assert _capabilities(e).tokenize_dialect is None
    e["capabilities"]["tokenize_dialect"] = "llamacpp"
    assert _capabilities(e).tokenize_dialect == "llamacpp"


async def test_fake_tokenize_off_by_default():
    async with FakeEngine(served_model_name="m") as eng:
        async with httpx.AsyncClient() as c:
            r = await c.post(f"http://127.0.0.1:{eng.port}/tokenize", json={"prompt": "a"})
        assert r.status_code == 404


async def test_unencodable_text_is_rejected_before_sending():
    sent: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(req)
        return httpx.Response(200, json={"count": 1})

    async with _mock(handler) as c:
        with pytest.raises(EngineTokenizeRejected):
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a \ud800", engine_model_id="m", timeout_s=1.0
            )
    assert sent == []


async def test_a_4xx_refusal_is_rejected_not_failed_backoff():
    async with _mock(lambda r: httpx.Response(400)) as c:
        with pytest.raises(EngineTokenizeRejected):
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a", engine_model_id="m", timeout_s=1.0
            )


async def test_no_exception_escapes_untyped():
    def boom(req: httpx.Request) -> httpx.Response:
        raise RuntimeError("transport blew up")

    async with _mock(boom) as c:
        with pytest.raises(EngineTokenizeFailed) as ei:
            await engine_count(
                c, "http://127.0.0.1:9", "vllm", "a", engine_model_id="m", timeout_s=1.0
            )
    assert not isinstance(ei.value, EngineTokenizeRejected)
