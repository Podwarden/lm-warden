"""The client address as uvicorn showed it before lmw, restored behind lmw.

Behind ``lmw`` (the Rust front door, ``lmw/``) every request reaches uvicorn
from lmw's own loopback connection, so ``request.client`` would be
127.0.0.1 for everyone: the throttles (app/utils/client_ip.py
``resolve_client``) and the audit ``peer_ip`` fields would key every client
as one. lmw therefore sends the address of the connection it accepted in a
private header, ``X-LMW-Peer: <ip>:<port>`` (``[<ipv6>]:<port>`` for IPv6),
always overwriting whatever a client sent, and passes ``X-Forwarded-For``
through untouched.

This middleware puts that address back into ``scope["client"]``, so every
later reader (middleware, dependencies, routes, uvicorn's access log) sees
the client exactly as uvicorn's own socket showed it before lmw. It is
trusted only when both hold:

* lmw started this process (``VW_BEHIND_LMW=1``, set by lmw in its child's
  environment and read once when the middleware is built), and
* the socket peer is loopback (lmw connects from 127.0.0.1).

The header is removed from every request either way, so nothing after this
middleware can read a client-supplied value. Registered outermost in
app/main.py.
"""

from __future__ import annotations

import ipaddress
import os

from starlette.types import ASGIApp, Receive, Scope, Send

HEADER = b"x-lmw-peer"
ENV_FLAG = "VW_BEHIND_LMW"


def _is_loopback(host: str) -> bool:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def parse_peer(raw: bytes) -> tuple[str, int] | None:
    """``1.2.3.4:5`` or ``[2001:db8::1]:5`` to ``(ip, port)``; None for
    anything else (no port, a hostname, a bad port, stray bytes)."""
    try:
        value = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    if value.startswith("["):
        host, sep, port = value[1:].partition("]:")
        if not sep:
            return None
        try:
            addr: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.IPv6Address(host)
        except ValueError:
            return None
    else:
        host, sep, port = value.partition(":")
        if not sep:
            return None
        try:
            addr = ipaddress.IPv4Address(host)
        except ValueError:
            return None
    if not port.isdigit() or len(port) > 5 or not 0 <= int(port) <= 65535:
        return None
    return str(addr), int(port)


class LmwPeerMiddleware:
    """Pure ASGI: rewrites ``scope["client"]`` from ``X-LMW-Peer`` behind lmw
    (see the module docstring) and strips the header from every request."""

    def __init__(self, app: ASGIApp, *, behind_lmw: bool | None = None) -> None:
        self.app = app
        self.behind_lmw = os.environ.get(ENV_FLAG) == "1" if behind_lmw is None else behind_lmw

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = scope.get("headers") or []
            peer_values = [v for k, v in headers if k.lower() == HEADER]
            if peer_values:
                # Edited in place: uvicorn's access log reads this same scope.
                scope["headers"] = [(k, v) for k, v in headers if k.lower() != HEADER]
            if scope["type"] == "http" and self.behind_lmw and len(peer_values) == 1:
                client = scope.get("client")
                if client and _is_loopback(str(client[0])):
                    peer = parse_peer(peer_values[0])
                    if peer is not None:
                        scope["client"] = peer
        await self.app(scope, receive, send)
