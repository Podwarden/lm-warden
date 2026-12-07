"""The client of lmw's internal API (app/system/lmw_internal.py).

Most tests inject ``httpx.MockTransport`` through the module's ``_transport``
hook; the connection-reset and slow-answer tests run a real socket server,
because those are properties of the transport itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from app.system import gpu, gpu_nvml, lmw_internal

SECRET = "ab" * 32
URL = "http://127.0.0.1:9"

HEALTH = {"state": "failing", "error": "nvidia-smi exit 9: x", "since": 100.5, "checked_at": 200.25}


def _envelope(result: Any, health: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"result": result, "gpu_probe_health": health or HEALTH}


@pytest.fixture
def behind(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(lmw_internal.ENV_BEHIND, "1")
    monkeypatch.setenv(lmw_internal.ENV_URL, URL)
    monkeypatch.setenv(lmw_internal.ENV_SECRET, SECRET)
    lmw_internal.take_env()


def _mock(monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]):
    monkeypatch.setattr(lmw_internal, "_transport", httpx.MockTransport(handler))


def test_enabled_reads_the_env_per_call(monkeypatch):
    assert lmw_internal.enabled() is False
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    assert lmw_internal.enabled() is True
    monkeypatch.setenv("VW_BEHIND_LMW", "true")
    assert lmw_internal.enabled() is False


def test_constants():
    assert lmw_internal.ENV_URL == "LMW_INTERNAL_URL"
    assert lmw_internal.ENV_SECRET == "LMW_INTERNAL_SECRET"
    assert lmw_internal.CALL_TIMEOUT_S == 30.0
    assert lmw_internal.NVML_TIMEOUT_S == 6.0


async def test_call_sends_the_bearer_and_returns_result(behind, monkeypatch):
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=_envelope({"a": 1}))

    _mock(monkeypatch, handler)
    assert await lmw_internal.call("system/info") == {"a": 1}
    assert lmw_internal.call_blocking("system/info") == {"a": 1}
    assert [str(r.url) for r in seen] == [f"{URL}/internal/v1/system/info"] * 2
    assert all(r.method == "GET" for r in seen)
    assert all(r.headers["authorization"] == f"Bearer {SECRET}" for r in seen)


def test_trust_env_is_off(behind, monkeypatch):
    """An HTTP_PROXY in the container must not route loopback through a proxy."""
    made: list[dict[str, Any]] = []
    real_client = httpx.Client

    def spy(*args: Any, **kwargs: Any) -> httpx.Client:
        made.append(kwargs)
        return real_client(*args, **kwargs)

    _mock(monkeypatch, lambda req: httpx.Response(200, json=_envelope(1)))
    monkeypatch.setattr(httpx, "Client", spy)
    lmw_internal.call_blocking("gpu/gpus")
    assert made and made[0]["trust_env"] is False


async def test_trust_env_is_off_async(behind, monkeypatch):
    made: list[dict[str, Any]] = []
    real_client = httpx.AsyncClient

    def spy(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        made.append(kwargs)
        return real_client(*args, **kwargs)

    _mock(monkeypatch, lambda req: httpx.Response(200, json=_envelope(1)))
    monkeypatch.setattr(httpx, "AsyncClient", spy)
    await lmw_internal.call("gpu/gpus")
    assert made and made[0]["trust_env"] is False


def test_health_mirror_updated_from_envelope(behind, monkeypatch):
    _mock(monkeypatch, lambda req: httpx.Response(200, json=_envelope([])))
    lmw_internal.call_blocking("gpu/gpus")
    assert gpu.gpu_probe_health().as_dict() == HEALTH


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(401, json={"detail": "unauthorized"}), "HTTP 401"),
        (httpx.Response(404, json={"detail": "not found"}), "HTTP 404"),
        (httpx.Response(200, content=b"not json"), "bad response"),
        (httpx.Response(200, json=[1, 2]), "bad response"),
        (httpx.Response(200, json={"gpu_probe_health": HEALTH}), "bad response"),
        (httpx.Response(200, json={"result": 1}), "bad response"),
        (
            httpx.Response(200, json={"result": 1, "gpu_probe_health": {"state": "?"}}),
            "bad response",
        ),
    ],
)
async def test_failures_raise_unavailable_and_keep_the_mirror(
    behind, monkeypatch, response, reason
):
    gpu._record_primary_probe("ok", None)
    before = gpu.gpu_probe_health().as_dict()
    _mock(monkeypatch, lambda req: response)
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await lmw_internal.call("gpu/gpus")
    assert exc.value.reason == reason
    assert gpu.gpu_probe_health().as_dict() == before


def test_parse_failure_is_a_bad_response(behind, monkeypatch):
    _mock(monkeypatch, lambda req: httpx.Response(200, json=_envelope({"x": 1})))

    def parse(_: Any) -> Any:
        raise TypeError("unexpected field")

    with pytest.raises(lmw_internal.Unavailable) as exc:
        lmw_internal.call_blocking("gpu/gpus", parse=parse)
    assert exc.value.reason == "bad response"


def test_url_not_set(monkeypatch, caplog):
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    _mock(monkeypatch, lambda req: pytest.fail("no request without a URL"))
    with caplog.at_level(logging.WARNING, logger="app.system.lmw_internal"):
        for _ in range(2):
            with pytest.raises(lmw_internal.Unavailable) as exc:
                lmw_internal.call_blocking("gpu/gpus")
            assert exc.value.reason == "LMW_INTERNAL_URL not set"
    assert len(caplog.records) == 1


def test_connection_refused(behind, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv(lmw_internal.ENV_URL, f"http://127.0.0.1:{port}")
    lmw_internal.take_env()
    with pytest.raises(lmw_internal.Unavailable) as exc:
        lmw_internal.call_blocking("gpu/gpus")
    assert exc.value.reason == "connection refused"


def test_unauthorized_degrades_and_logs_once(behind, monkeypatch, caplog):
    _mock(monkeypatch, lambda req: httpx.Response(401, json={"detail": "unauthorized"}))
    with caplog.at_level(logging.WARNING, logger="app.system.lmw_internal"):
        for _ in range(2):
            with pytest.raises(lmw_internal.Unavailable):
                lmw_internal.call_blocking("gpu/gpus")
    assert [r.getMessage() for r in caplog.records] == ["lmw internal API unavailable: HTTP 401"]
    assert SECRET not in caplog.text


def test_recovery_logs_once(behind, monkeypatch, caplog):
    answers = iter([401, 401, 200, 200])

    def handler(req: httpx.Request) -> httpx.Response:
        status = next(answers)
        return httpx.Response(status, json=_envelope(1) if status == 200 else {})

    _mock(monkeypatch, handler)
    with caplog.at_level(logging.WARNING, logger="app.system.lmw_internal"):
        for _ in range(4):
            try:
                lmw_internal.call_blocking("gpu/gpus")
            except lmw_internal.Unavailable:
                pass
    assert [r.getMessage() for r in caplog.records] == [
        "lmw internal API unavailable: HTTP 401",
        "lmw internal API: answering again",
    ]


def test_timeout_reason(behind, monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    _mock(monkeypatch, handler)
    with pytest.raises(lmw_internal.Unavailable) as exc:
        lmw_internal.call_blocking("gpu/gpus")
    assert exc.value.reason == "timed out after 30 s"


_ENV_PROBE = (
    "import os; print(os.environ.get('LMW_INTERNAL_URL', 'ABSENT'),"
    " os.environ.get('LMW_INTERNAL_SECRET', 'ABSENT'), os.environ.get('VW_BEHIND_LMW'))"
)


def _child_sees() -> list[str]:
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _ENV_PROBE], capture_output=True, text=True, check=True, timeout=30
    ).stdout
    return out.split()


def test_take_env_moves_url_and_secret_out_of_the_environment(monkeypatch):
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    monkeypatch.setenv("LMW_INTERNAL_URL", URL)
    monkeypatch.setenv("LMW_INTERNAL_SECRET", SECRET)
    lmw_internal.take_env()
    assert "LMW_INTERNAL_URL" not in os.environ
    assert "LMW_INTERNAL_SECRET" not in os.environ
    assert os.environ["VW_BEHIND_LMW"] == "1"  # no secret in it; others read it
    assert _child_sees() == ["ABSENT", "ABSENT", "1"]
    # Taken again with nothing in the environment: the values held stay.
    lmw_internal.take_env()
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json=_envelope([]))

    _mock(monkeypatch, handler)
    assert lmw_internal.call_blocking("gpu/gpus") == []
    assert str(seen[0].url) == URL + "/internal/v1/gpu/gpus"
    assert seen[0].headers["authorization"] == f"Bearer {SECRET}"


def test_reset_rereads_the_environment(monkeypatch):
    monkeypatch.setenv("LMW_INTERNAL_URL", URL)
    lmw_internal.reset()
    assert "LMW_INTERNAL_URL" not in os.environ
    lmw_internal.reset()  # nothing in the environment now: forgotten
    with pytest.raises(lmw_internal.Unavailable) as exc:
        lmw_internal.call_blocking("gpu/gpus")
    assert exc.value.reason == "LMW_INTERNAL_URL not set"


def test_build_app_takes_url_and_secret_before_any_child(monkeypatch):
    """Start-up, as behind lmw: build_app (run when uvicorn imports app.main,
    before the lifespan starts engines, the KV daemon or any probe) leaves
    neither variable in ``os.environ``, so no child spawned later sees them."""
    from app.main import build_app

    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    monkeypatch.setenv("LMW_INTERNAL_URL", URL)
    monkeypatch.setenv("LMW_INTERNAL_SECRET", SECRET)
    build_app()
    assert "LMW_INTERNAL_URL" not in os.environ
    assert "LMW_INTERNAL_SECRET" not in os.environ
    assert _child_sees() == ["ABSENT", "ABSENT", "1"]
    assert lmw_internal._url == URL
    assert lmw_internal._secret == SECRET


# ---- real sockets ---------------------------------------------------------


def _read_request(conn: socket.socket) -> None:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = conn.recv(4096)
        if not chunk:
            return
        data += chunk


@pytest.fixture
def one_shot_server() -> Iterator[Callable[[Callable[[socket.socket], None]], str]]:
    """Start a one-connection TCP server running ``serve(conn)``; yields a
    starter returning the base URL."""
    threads: list[threading.Thread] = []
    socks: list[socket.socket] = []

    def start(serve: Callable[[socket.socket], None]) -> str:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        socks.append(srv)

        def run() -> None:
            conn, _ = srv.accept()
            with conn:
                serve(conn)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        threads.append(t)
        return f"http://127.0.0.1:{srv.getsockname()[1]}"

    yield start
    for s in socks:
        s.close()
    for t in threads:
        t.join(timeout=10)


async def test_connection_reset_mid_request_degrades(behind, monkeypatch, one_shot_server):
    """Review Focus 5: the listener reads the request and closes without an answer."""
    monkeypatch.setenv(lmw_internal.ENV_URL, one_shot_server(_read_request))
    lmw_internal.take_env()
    with pytest.raises(lmw_internal.Unavailable) as exc:
        await lmw_internal.call("gpu/snapshot")
    assert exc.value.reason == "connection reset"
    # And the reader built on it returns the degraded value instead of raising.
    monkeypatch.setenv(lmw_internal.ENV_URL, one_shot_server(_read_request))
    lmw_internal.take_env()
    snap = await gpu.query_gpu_snapshot()
    assert snap == gpu.GpuSnapshot(
        gpus=[], apps=[], probe_error="GPU probe unavailable: connection reset", topology=None
    )


def test_client_timeout_exceeds_probe_worst_case(behind, monkeypatch, one_shot_server):
    """Review Focus 2: lmw's worst case is 20 s and NVML's cap 5 s; an answer
    after 6 s (lmw killing a hung nvidia-smi at 5 s, then answering) is read."""
    assert lmw_internal.CALL_TIMEOUT_S > 20
    assert lmw_internal.NVML_TIMEOUT_S > gpu_nvml.PROBE_TIMEOUT_S

    body = json.dumps(_envelope({"late": True})).encode()

    def slow(conn: socket.socket) -> None:
        _read_request(conn)
        time.sleep(6)
        conn.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )

    monkeypatch.setenv(lmw_internal.ENV_URL, one_shot_server(slow))
    lmw_internal.take_env()
    started = time.monotonic()
    assert asyncio.run(lmw_internal.call("gpu/snapshot")) == {"late": True}
    assert time.monotonic() - started >= 6
