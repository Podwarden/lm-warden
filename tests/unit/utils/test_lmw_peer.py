"""LmwPeerMiddleware (app/utils/lmw_peer.py): behind lmw the client lmw accepted
replaces lmw's own loopback connection in scope["client"]; X-LMW-Peer never
reaches anything after the middleware."""

from __future__ import annotations

from typing import Any

import pytest

from app.utils.lmw_peer import LmwPeerMiddleware, parse_peer


async def _run(
    peer: tuple[str, int] | None,
    headers: list[tuple[bytes, bytes]],
    *,
    behind_lmw: bool,
    scope_type: str = "http",
) -> dict[str, Any]:
    """The scope the inner app sees."""
    seen: dict[str, Any] = {}

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        seen.update(scope)

    mw = LmwPeerMiddleware(inner, behind_lmw=behind_lmw)
    scope = {"type": scope_type, "path": "/", "headers": headers, "client": peer}

    async def receive() -> dict[str, Any]:
        return {"type": "http.disconnect"}

    async def send(message: Any) -> None:
        pass

    await mw(scope, receive, send)
    return seen


def _names(scope: dict[str, Any]) -> list[bytes]:
    return [k.lower() for k, _ in scope["headers"]]


@pytest.mark.parametrize(
    "loopback",
    [("127.0.0.1", 40000), ("127.8.9.10", 40000), ("::1", 40000), ("::ffff:127.0.0.1", 40000)],
)
async def test_rewrite_behind_lmw_from_loopback(loopback: tuple[str, int]) -> None:
    scope = await _run(
        loopback,
        [(b"host", b"h"), (b"x-lmw-peer", b"203.0.113.7:51234")],
        behind_lmw=True,
    )
    assert scope["client"] == ("203.0.113.7", 51234)
    assert _names(scope) == [b"host"]


async def test_no_rewrite_from_a_non_loopback_peer() -> None:
    scope = await _run(
        ("10.0.0.5", 40000), [(b"x-lmw-peer", b"203.0.113.7:51234")], behind_lmw=True
    )
    assert scope["client"] == ("10.0.0.5", 40000)
    assert b"x-lmw-peer" not in _names(scope)


async def test_no_rewrite_without_the_flag() -> None:
    scope = await _run(
        ("127.0.0.1", 40000), [(b"x-lmw-peer", b"203.0.113.7:51234")], behind_lmw=False
    )
    assert scope["client"] == ("127.0.0.1", 40000)
    assert b"x-lmw-peer" not in _names(scope)


def test_flag_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    async def inner(scope: Any, receive: Any, send: Any) -> None:
        pass

    monkeypatch.delenv("VW_BEHIND_LMW", raising=False)
    assert LmwPeerMiddleware(inner).behind_lmw is False
    monkeypatch.setenv("VW_BEHIND_LMW", "0")
    assert LmwPeerMiddleware(inner).behind_lmw is False
    monkeypatch.setenv("VW_BEHIND_LMW", "1")
    assert LmwPeerMiddleware(inner).behind_lmw is True


@pytest.mark.parametrize(
    "bad",
    [
        b"203.0.113.7",
        b"203.0.113.7:",
        b"203.0.113.7:99999",
        b"203.0.113.7:-1",
        b"203.0.113.7:80x",
        b"example.com:80",
        b"2001:db8::1:80",
        b"[2001:db8::1]",
        b"[203.0.113.7]:80",
        b"[nonsense]:80",
        b"",
        b"\xff:80",
    ],
)
async def test_malformed_header_is_ignored_and_removed(bad: bytes) -> None:
    scope = await _run(("127.0.0.1", 40000), [(b"x-lmw-peer", bad)], behind_lmw=True)
    assert scope["client"] == ("127.0.0.1", 40000)
    assert _names(scope) == []


async def test_two_header_lines_are_not_lmws_and_are_ignored() -> None:
    scope = await _run(
        ("127.0.0.1", 40000),
        [(b"x-lmw-peer", b"203.0.113.7:1"), (b"X-LMW-Peer", b"198.51.100.1:2")],
        behind_lmw=True,
    )
    assert scope["client"] == ("127.0.0.1", 40000)
    assert _names(scope) == []


@pytest.mark.parametrize("behind_lmw", [True, False])
@pytest.mark.parametrize("peer", [("127.0.0.1", 1), ("203.0.113.9", 2), None])
async def test_header_always_removed(behind_lmw: bool, peer: tuple[str, int] | None) -> None:
    scope = await _run(
        peer,
        [(b"a", b"1"), (b"X-Lmw-Peer", b"203.0.113.7:51234"), (b"b", b"2")],
        behind_lmw=behind_lmw,
    )
    assert _names(scope) == [b"a", b"b"]


async def test_header_removed_from_a_websocket_scope_too() -> None:
    scope = await _run(
        ("127.0.0.1", 1),
        [(b"x-lmw-peer", b"203.0.113.7:51234")],
        behind_lmw=True,
        scope_type="websocket",
    )
    assert _names(scope) == []
    assert scope["client"] == ("127.0.0.1", 1)


async def test_no_client_in_scope_is_left_alone() -> None:
    scope = await _run(None, [(b"x-lmw-peer", b"203.0.113.7:1")], behind_lmw=True)
    assert scope["client"] is None


async def test_ipv6_and_ipv4_mapped_peers() -> None:
    scope = await _run(("127.0.0.1", 1), [(b"x-lmw-peer", b"[2001:db8::1]:51234")], behind_lmw=True)
    assert scope["client"] == ("2001:db8::1", 51234)
    # A dual-stack listener reports an IPv4 client as IPv4-mapped: kept as
    # given, as uvicorn's own socket would have shown it.
    scope = await _run(("::1", 1), [(b"x-lmw-peer", b"[::ffff:203.0.113.7]:443")], behind_lmw=True)
    assert scope["client"] == ("::ffff:203.0.113.7", 443)


async def test_lifespan_scope_passes_untouched() -> None:
    seen: dict[str, Any] = {}

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        seen.update(scope)

    mw = LmwPeerMiddleware(inner, behind_lmw=True)
    await mw({"type": "lifespan"}, None, None)  # type: ignore[arg-type]
    assert seen == {"type": "lifespan"}


def test_parse_peer() -> None:
    assert parse_peer(b"203.0.113.7:51234") == ("203.0.113.7", 51234)
    assert parse_peer(b"[2001:DB8::1]:0") == ("2001:db8::1", 0)
    assert parse_peer(b"[::ffff:127.0.0.1]:5") == ("::ffff:127.0.0.1", 5)
    assert parse_peer(b"1.2.3.4:65535") == ("1.2.3.4", 65535)
    assert parse_peer(b"1.2.3.4:65536") is None


def test_app_registers_it_outermost() -> None:
    from app.main import app

    assert app.user_middleware[0].cls is LmwPeerMiddleware
