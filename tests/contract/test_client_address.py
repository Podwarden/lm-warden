"""The client address the app keys decisions on is the client's own, on both targets.

Behind lmw every request reaches uvicorn from lmw's loopback connection; the app must
still see each client as uvicorn's own socket showed it (lmw's X-LMW-Peer, restored by
app/utils/lmw_peer.py). With VW_TRUSTED_PROXIES=none the socket peer is the only source
of the address, so a lost peer would key every client as 127.0.0.1.

Observed through behaviour, not a diagnostic: the login throttle (app/auth/throttle.py).
A loopback address is not attributable, so it is never locked, but its failures are
counted per address: past 5 every further failure is answered late (0.5 s, then 1 s,
2 s...). Each test client binds its own loopback source address (127.0.0.x; Linux
routes all of 127/8 to lo), and every attempt uses a fresh username so the per-username
delay never applies.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator

import httpx
import pytest

from tests.contract.conftest import Server, contract_target, start_server

#: Failures from one address answered without the shared-address delay.
GRACE = 5


@pytest.fixture(scope="module")
def untrusting(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    """A server of this module's own that trusts no proxy."""
    with start_server(
        contract_target(), tmp_path_factory, extra_env={"VW_TRUSTED_PROXIES": "none"}
    ) as s:
        yield s


def _client(server: Server, source: str) -> httpx.Client:
    transport = httpx.HTTPTransport(local_address=source)
    return httpx.Client(base_url=server.base_url, transport=transport, timeout=60.0)


def _failed_login(c: httpx.Client, headers: dict[str, str] | None = None) -> float:
    """One failed login; how long its answer took."""
    start = time.monotonic()
    r = c.post(
        "/api/auth/login",
        json={"username": f"nobody-{uuid.uuid4().hex[:12]}", "password": "wrong"},
        headers=headers or {},
    )
    took = time.monotonic() - start
    assert r.status_code == 401, (r.status_code, r.text)
    return took


def _skip_without_loopback_aliases(server: Server) -> None:
    try:
        with _client(server, "127.0.0.2") as c:
            c.get("/healthz")
    except httpx.ConnectError as e:  # macOS has only 127.0.0.1 on lo0 by default
        pytest.skip(f"cannot bind 127.0.0.2 here: {e}")


def test_each_client_is_counted_as_itself(untrusting: Server) -> None:
    _skip_without_loopback_aliases(untrusting)
    with _client(untrusting, "127.0.0.2") as a:
        for _ in range(GRACE + 1):
            _failed_login(a)
        # The 7th failure from 127.0.0.2 is held back 1 s.
        assert _failed_login(a) >= 1.0
    # 127.0.0.3's first failure is its own first, not 127.0.0.2's 8th (a 2 s delay).
    with _client(untrusting, "127.0.0.3") as b:
        assert _failed_login(b) < 1.0


def test_a_client_sent_x_lmw_peer_has_no_effect(untrusting: Server) -> None:
    _skip_without_loopback_aliases(untrusting)
    # A public address in the header would be attributable: 5 failures would lock it
    # (429). Honoured or not, the failures must count against 127.0.0.4 itself.
    spoof = {"X-LMW-Peer": "203.0.113.9:4444"}
    with _client(untrusting, "127.0.0.4") as c:
        for _ in range(GRACE + 1):
            _failed_login(c, spoof)
        assert _failed_login(c, spoof) >= 1.0
        # And without the header: still the same address, now its 8th failure.
        assert _failed_login(c) >= 2.0
