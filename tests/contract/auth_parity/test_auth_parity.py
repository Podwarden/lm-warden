"""Sign-in checks answer alike on both targets (tests/contract/auth_parity/cases.py).

Under ``LMW_CONTRACT_TARGET=python`` every case goes to a Python route: ``require_jwt``
on ``GET /api/edition`` and ``require_session`` on ``POST /api/admin-tokens``. Under
``=lmw`` it goes to lmw's own ``/__test/auth`` (``lmw::auth::Verifier``), which exists
only in a build with the ``test-helpers`` feature: that binary is ``LMW_TEST_BIN``
(the run skips without it). Either way the Python app makes the credentials, through
its own API, on the same database the verifier reads.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from collections.abc import Iterator
from typing import Any

import httpx
import jwt as pyjwt
import pytest

from tests.contract.auth_parity.cases import CASES, Case, Creds, detail
from tests.contract.conftest import Server, contract_target, start_server

pytestmark = pytest.mark.contract

ADMIN = "parity-admin"
PASSWORD = "parity-password-0123"
#: (method, path) of each door, per target. Python's are existing routes; lmw's is the
#: test-helpers route in lmw/src/auth/test_route.rs.
DOORS: dict[str, dict[str, tuple[str, str]]] = {
    "python": {"jwt": ("GET", "/api/edition"), "session": ("POST", "/api/admin-tokens")},
    "lmw": {
        "jwt": ("GET", "/__test/auth?need=any"),
        "session": ("POST", "/__test/auth?need=session"),
    },
}
#: What the Python route answers once the auth layer let the request through.
PYTHON_ACCEPTED = {"jwt": 200, "session": 422}
#: app/auth/throttle.py::BEARER_IP_POLICY.threshold: the failure that starts the lock.
BEARER_LOCK_THRESHOLD = 20
BEARER_THROTTLED = detail("too many requests with unknown tokens; retry later")


def _wire(body: dict[str, Any]) -> bytes:
    """Starlette's JSONResponse rendering."""
    return json.dumps(
        body, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")
    ).encode()


@pytest.fixture(scope="module")
def auth_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Server, Creds]]:
    which = contract_target()
    env = {
        "VW_JWT_SECRET": secrets.token_hex(32),
        "VW_COOKIE_SECRET": secrets.token_hex(24),
        "LM_BOOTSTRAP_ADMIN_USERNAME": ADMIN,
        "LM_BOOTSTRAP_ADMIN_PASSWORD": PASSWORD,
    }
    with pytest.MonkeyPatch.context() as mp:
        if which == "lmw":
            test_bin = os.environ.get("LMW_TEST_BIN")
            if not test_bin:
                pytest.skip(
                    "LMW_CONTRACT_TARGET=lmw but LMW_TEST_BIN (lmw with test-helpers) is unset"
                )
            mp.setenv("LMW_BIN", test_bin)
        with start_server(which, tmp_path_factory, env) as server:
            yield server, _make_creds(server, env)


def _login(base: str) -> str:
    r = httpx.post(
        f"{base}/api/auth/login", json={"username": ADMIN, "password": PASSWORD}, timeout=30
    )
    assert r.status_code == 200, (r.status_code, r.text)
    return str(r.json()["access_token"])


def _db(server: Server) -> sqlite3.Connection:
    assert server.data_dir is not None
    return sqlite3.connect(server.data_dir / "vllm-warden.db", timeout=30)


def _make_creds(server: Server, env: dict[str, str]) -> Creds:
    base = server.base_url
    access = _login(base)
    ended = _login(base)
    r = httpx.post(
        f"{base}/api/auth/logout",
        headers={"Authorization": f"Bearer {ended}", "Origin": base},
        timeout=30,
    )
    assert r.status_code == 204, (r.status_code, r.text)
    sid = pyjwt.decode(access, env["VW_JWT_SECRET"], algorithms=["HS256"])["sid"]
    auth = {"Authorization": f"Bearer {access}"}

    def issue(name: str) -> tuple[str, str]:
        r = httpx.post(
            f"{base}/api/admin-tokens",
            json={"name": name, "expires_in_days": None},
            headers=auth,
            timeout=30,
        )
        assert r.status_code == 201, (r.status_code, r.text)
        return str(r.json()["id"]), str(r.json()["plaintext"])

    tokens = {
        role: issue(f"parity-{role}")
        for role in ("valid", "expired", "grace", "rotated", "revoked", "paused", "audit")
    }
    # Refreshed with an hour's grace: the old secret's revoked_at is in the future.
    # Refreshed with no grace: its revoked_at is the refresh's second, so the grace is
    # over by the time a case presents it (token_refusal compares with <=).
    for role, grace in (("grace", 1), ("rotated", 0)):
        r = httpx.post(
            f"{base}/api/admin-tokens/{tokens[role][0]}/rotate",
            json={"grace_hours": grace},
            headers=auth,
            timeout=30,
        )
        assert r.status_code == 201, (r.status_code, r.text)
    r = httpx.delete(f"{base}/api/admin-tokens/{tokens['revoked'][0]}", headers=auth, timeout=30)
    assert r.status_code == 204, (r.status_code, r.text)
    r = httpx.post(
        f"{base}/api/tokens", json={"name": "parity-inference"}, headers=auth, timeout=30
    )
    assert r.status_code in (200, 201), (r.status_code, r.text)
    issued = r.json()
    tokens["inference"] = (str(issued["id"]), str(issued.get("plaintext") or issued["token"]))
    assert tokens["inference"][1].startswith("vw_")
    # No API makes these states on purpose: written as the app would store them.
    with _db(server) as db:
        db.execute(
            "UPDATE api_tokens SET expires_at = '2000-01-01 00:00:00' WHERE id = ?",
            (tokens["expired"][0],),
        )
        db.execute(
            "UPDATE api_tokens SET paused_at = datetime('now') WHERE id = ?", (tokens["paused"][0],)
        )
    return Creds(
        admin=ADMIN,
        origin=base,
        jwt_secret=env["VW_JWT_SECRET"],
        cookie_secret=env["VW_COOKIE_SECRET"],
        access=access,
        sid=str(sid),
        ended_access=ended,
        tokens=tokens,
    )


def _send(server: Server, door: str, headers: dict[str, str]) -> httpx.Response:
    method, path = DOORS[server.which][door]
    kwargs: dict[str, Any] = {"headers": headers, "timeout": 30}
    if method == "POST":
        kwargs["json"] = {}
    return httpx.request(method, server.base_url + path, **kwargs)


def _assert_accepted(server: Server, case: Case, creds: Creds, r: httpx.Response) -> None:
    if server.which == "python":
        assert r.status_code == PYTHON_ACCEPTED[case.door], (case.name, r.status_code, r.text)
    else:
        assert case.principal is not None
        assert r.status_code == 200, (case.name, r.status_code, r.text)
        assert r.json() == {"user": creds.admin, "principal": case.principal(creds)}, case.name


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_case(auth_server: tuple[Server, Creds], case: Case) -> None:
    server, creds = auth_server
    r = _send(server, case.door, case.headers(creds))
    if case.status is None:
        _assert_accepted(server, case, creds, r)
        return
    assert case.body is not None
    assert (r.status_code, r.content) == (case.status, _wire(case.body)), case.name
    assert r.headers["content-type"] == "application/json"


def test_unknown_admin_tokens_lock_an_attributable_address(
    auth_server: tuple[Server, Creds],
) -> None:
    """app/auth/throttle.py::BearerThrottle: secrets matching no token, from one public
    address the trusted proxy vouches for (the test client's loopback is a trusted proxy by
    default, so X-Forwarded-For names the client), lock that address once the threshold
    is reached; a secret already seen to match still gets in from it."""
    server, creds = auth_server
    xff = {"X-Forwarded-For": "192.0.2.77"}
    # A known secret, matched once from elsewhere first (it is then never throttled).
    r = _send(server, "jwt", {"Authorization": f"Bearer {creds.token('valid')}"})
    assert r.status_code == 200, r.text
    for i in range(BEARER_LOCK_THRESHOLD):
        r = _send(server, "jwt", {"Authorization": f"Bearer vwa_{i:056d}", **xff})
        assert (r.status_code, r.content) == (401, _wire(detail("unknown token"))), i
    r = _send(server, "jwt", {"Authorization": "Bearer vwa_" + "f" * 56, **xff})
    assert (r.status_code, r.content) == (429, _wire(BEARER_THROTTLED))
    assert r.headers["retry-after"] == "30"
    # The lock is per address: another one is not refused, and the session door shares it.
    r = _send(server, "session", {"Authorization": "Bearer vwa_" + "f" * 56, **xff})
    assert (r.status_code, r.content) == (429, _wire(BEARER_THROTTLED))
    r = _send(
        server, "jwt", {"Authorization": "Bearer vwa_" + "f" * 56, "X-Forwarded-For": "192.0.2.78"}
    )
    assert (r.status_code, r.content) == (401, _wire(detail("unknown token")))
    # A secret that has matched a row is never throttled.
    r = _send(server, "jwt", {"Authorization": f"Bearer {creds.token('valid')}", **xff})
    assert r.status_code == 200, r.text
    # A session JWT is not a bearer secret: never throttled.
    r = _send(server, "jwt", {"Authorization": f"Bearer {creds.access}", **xff})
    assert r.status_code == 200


def _audit_rows(server: Server, token_id: str) -> list[tuple[Any, ...]]:
    with _db(server) as db:
        return db.execute(
            "SELECT token_id, username, method, path, status, client_ip, peer_ip, duration_ms, ts"
            " FROM admin_audit WHERE token_id = ? ORDER BY id",
            (token_id,),
        ).fetchall()


def _wait_rows(server: Server, token_id: str, n: int) -> list[tuple[Any, ...]]:
    """The Python app writes its audit rows in batches, up to a second late."""
    deadline = time.monotonic() + 10
    while True:
        rows = _audit_rows(server, token_id)
        if len(rows) >= n or time.monotonic() > deadline:
            return rows
        time.sleep(0.2)


def test_admin_token_use_is_audited_alike(auth_server: tuple[Server, Creds]) -> None:
    """app/auth/admin_audit.py: one admin_audit row per request an identified admin token
    makes -- accepted or refused -- with the forgeable client address and the socket peer;
    none for a session. On lmw the test route writes it with ``Verifier::audit``."""
    server, creds = auth_server
    token_id, plaintext = creds.tokens["audit"]
    started = time.time()
    r = _send(
        server,
        "jwt",
        {"Authorization": f"Bearer {plaintext}", "X-Forwarded-For": "192.0.2.9, 10.0.0.5"},
    )
    assert r.status_code == 200
    r = _send(
        server, "session", {"Authorization": f"Bearer {plaintext}", "X-Real-Ip": "192.0.2.10"}
    )
    assert r.status_code == 403
    rows = _wait_rows(server, token_id, 2)
    jwt_path = DOORS[server.which]["jwt"][1].split("?")[0]
    session_path = DOORS[server.which]["session"][1].split("?")[0]
    assert [r[:7] for r in rows] == [
        (token_id, ADMIN, "GET", jwt_path, 200, "192.0.2.9", "127.0.0.1"),
        (token_id, ADMIN, "POST", session_path, 403, "192.0.2.10", "127.0.0.1"),
    ]
    for row in rows:
        assert isinstance(row[7], int) and 0 <= row[7] < 10_000
        assert started - 1 <= row[8] <= time.time() + 1
    # A refused but identified token is filed too; a session never is. (Rows of earlier
    # tests are flushed first.)
    time.sleep(1.5)
    with _db(server) as db:
        before = db.execute("SELECT count(*) FROM admin_audit").fetchone()[0]
    r = _send(server, "jwt", {"Authorization": f"Bearer {creds.token('revoked')}"})
    assert r.status_code == 401
    revoked = _wait_rows(server, creds.tokens["revoked"][0], 1)
    assert [r[2:5] for r in revoked][-1] == ("GET", jwt_path, 401)
    r = _send(server, "jwt", {"Authorization": f"Bearer {creds.access}"})
    assert r.status_code == 200
    time.sleep(1.5)
    with _db(server) as db:
        after = db.execute("SELECT count(*) FROM admin_audit").fetchone()[0]
    assert after == before + 1


#: Where a change is made, per target: Python's key update, whose KV isolation change is
#: filed by app/kv/isolation.py::audit_change, and lmw's test route filing the same change
#: with ``Verifier::record_change``. (method, path for ``token_id``, the route template.)
CHANGE_DOORS: dict[str, tuple[str, str, str]] = {
    "python": ("PATCH", "/api/tokens/{token_id}", "/api/tokens/{token_id}"),
    "lmw": ("PATCH", "/__test/auth?need=any&change={token_id}&action={action}", "/__test/auth"),
}


def _change(server: Server, token_id: str, isolation: str, headers: dict[str, str]) -> int:
    method, path, _ = CHANGE_DOORS[server.which]
    url = server.base_url + path.format(token_id=token_id, action=f"kv:{isolation}")
    r = httpx.request(method, url, json={"kv_isolation": isolation}, headers=headers, timeout=30)
    return r.status_code


def test_a_sessions_change_is_filed_alike(auth_server: tuple[Server, Creds]) -> None:
    """app/kv/isolation.py::audit_change: a change a signed-in admin makes is one
    admin_audit row -- token_id the thing changed, the admin, the method, the route
    template and the action, the status, the forgeable client address and the socket
    peer -- and an admin token's change only the middleware's row, under the route alone.
    On lmw the test route files it with ``Verifier::record_change`` (lmw measures
    duration_ms where Python writes 0)."""
    server, creds = auth_server
    key_id = creds.tokens["inference"][0]
    _, _, template = CHANGE_DOORS[server.which]
    started = time.time()
    status = _change(
        server,
        key_id,
        "isolated",
        {"Authorization": f"Bearer {creds.access}", "X-Forwarded-For": "192.0.2.11, 10.0.0.5"},
    )
    assert status == 200
    rows = _wait_rows(server, key_id, 1)
    assert [r[:7] for r in rows] == [
        (key_id, ADMIN, "PATCH", f"{template} kv:isolated", 200, "192.0.2.11", "127.0.0.1")
    ]
    duration_ms, ts = rows[0][7], rows[0][8]
    assert isinstance(duration_ms, int) and 0 <= duration_ms < 10_000
    assert isinstance(ts, float) and started - 1 <= ts <= time.time() + 1
    # An admin token's change: the request's own row, no change row.
    token_id, plaintext = creds.tokens["valid"]
    before = len(_audit_rows(server, token_id))
    status = _change(server, key_id, "sharing", {"Authorization": f"Bearer {plaintext}"})
    assert status == 200
    after = _wait_rows(server, token_id, before + 1)
    assert [r[2:5] for r in after[before:]] == [("PATCH", template, 200)]
    time.sleep(1.5)
    assert len(_audit_rows(server, key_id)) == 1


def test_a_database_error_is_answered_as_python_does(auth_server: tuple[Server, Creds]) -> None:
    """The admin-token lookup raising (here: its table is missing) is Starlette's own
    500 (starlette/middleware/errors.py::ServerErrorMiddleware.error_response:
    ``PlainTextResponse("Internal Server Error", status_code=500)``), on both targets.
    Runs last: the table is renamed away for one request and put back."""
    server, creds = auth_server
    with _db(server) as db:
        db.execute("ALTER TABLE api_tokens RENAME TO api_tokens_parity_gone")
    try:
        r = _send(server, "jwt", {"Authorization": f"Bearer {creds.token('valid')}"})
    finally:
        with _db(server) as db:
            db.execute("ALTER TABLE api_tokens_parity_gone RENAME TO api_tokens")
    assert (r.status_code, r.content) == (500, b"Internal Server Error")
    assert r.headers["content-type"] == "text/plain; charset=utf-8"
    r = _send(server, "jwt", {"Authorization": f"Bearer {creds.token('valid')}"})
    assert r.status_code == 200, r.text
