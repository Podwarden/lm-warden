"""Every route under /api/setup/ is classified: it needs the setup code, or it
is code-free for a stated reason (lifecycle.bootstrap-admin@1).

Before setup, the wizard's routes are reachable by anyone who can reach the
box. ``GET /api/setup/gpus`` once answered with no code at all and so told
anyone on the LAN the GPU inventory. This file walks ``app.routes`` and fails
on any setup route that is not in the table below, so a new one cannot ship
until somebody decides which side it is on.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from tests.conftest import setup_code_header

PREFIX = "/api/setup/"
ADMIN = {"username": "owner", "password": "a-long-enough-password"}

#: (METHOD, path) -> the JSON body a request needs (None: no body). Every one of
#: these refuses a missing or wrong ``X-Setup-Code`` with 403.
CODE_REQUIRED: dict[tuple[str, str], Any] = {
    ("GET", "/api/setup/gpus"): None,
    ("POST", "/api/setup/welcome"): None,
    ("POST", "/api/setup/gpus"): {"allowed_gpu_indices": [0]},
    ("POST", "/api/setup/hf_token"): {"hf_token": None},
    ("POST", "/api/setup/admin"): ADMIN,
}

#: (METHOD, path) -> why it takes no code.
CODE_FREE: dict[tuple[str, str], str] = {
    ("GET", "/api/setup/state"): (
        "the setup page reads it to learn whether to ask for the code at all; it "
        "answers step, done, code_required and code_source, and nothing else"
    ),
}

REFUSALS = {"setup code required", "setup code invalid"}


def setup_routes(app: Any) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith(PREFIX):
            continue
        assert isinstance(route, APIRoute), f"{path}: a setup route the inventory cannot read"
        for method in route.methods:
            found.add((method, path))
    return found


def unclassified(app: Any) -> list[tuple[str, str]]:
    return sorted(setup_routes(app) - CODE_REQUIRED.keys() - CODE_FREE.keys())


@pytest.fixture
def one_gpu(monkeypatch):
    from app.system import gpu as gpu_mod
    from app.system.gpu import GpuInfo

    async def fake_query():
        return [GpuInfo(0, "A4000", 16376, 0, 0)]

    monkeypatch.setattr(gpu_mod, "detect_gpus", fake_query)


def _quiet_throttle(client: TestClient) -> None:
    """A fresh setup-code throttle that does not sleep: wrong codes are held
    back in production, which would only slow this file down."""
    from app.auth.throttle import LoginThrottle

    async def no_sleep(_s: float) -> None:
        return None

    client.app.state.setup_code_throttle = LoginThrottle(sleep=no_sleep)


def _call(client: TestClient, method: str, path: str, headers: dict[str, str]) -> Any:
    body = CODE_REQUIRED.get((method, path))
    if body is None:
        return client.request(method, path, headers=headers)
    return client.request(method, path, headers=headers, json=body)


def test_every_setup_route_is_classified(client):
    assert unclassified(client.app) == [], (
        "a setup route that is neither code_required nor code_free: classify it in "
        "tests/unit/setup/test_setup_route_inventory.py"
    )
    # And the table names no route that is gone.
    assert set(CODE_REQUIRED) | set(CODE_FREE) == setup_routes(client.app)


def test_only_the_state_probe_is_code_free():
    assert set(CODE_FREE) == {("GET", "/api/setup/state")}
    assert not set(CODE_FREE) & set(CODE_REQUIRED)


def test_a_new_setup_route_fails_until_it_is_classified(client):
    @client.app.get("/api/setup/new-thing")
    async def new_thing() -> dict[str, str]:
        return {}

    assert unclassified(client.app) == [("GET", "/api/setup/new-thing")]


def test_the_state_probe_says_nothing_but_the_wizard_lock(client):
    client.get("/healthz")
    body = client.get("/api/setup/state").json()
    assert set(body) == {"step", "done", "code_required", "code_source"}


@pytest.mark.parametrize(("method", "path"), list(CODE_REQUIRED), ids=lambda v: str(v))
def test_a_code_required_route_refuses_a_missing_or_wrong_code(
    tmp_data_dir, client, one_gpu, method, path
):
    client.get("/healthz")
    _quiet_throttle(client)
    missing = _call(client, method, path, {})
    assert missing.status_code == 403, missing.text
    assert missing.json() == {"detail": "setup code required"}

    wrong = _call(client, method, path, {"X-Setup-Code": "WRONG-WRONG-WRONG-0000"})
    assert wrong.status_code == 403, wrong.text
    assert wrong.json() == {"detail": "setup code invalid"}

    right = _call(client, method, path, setup_code_header(client))
    # Accepted by the lock: whatever the step answers next (200, or the step's
    # own 400 when the wizard is elsewhere), it is not a refusal of the code.
    assert right.status_code != 403, right.text
    body = right.json()
    assert not isinstance(body, dict) or body.get("detail") not in REFUSALS


def test_with_the_code_the_gpu_list_answers(client, one_gpu):
    client.get("/healthz")
    r = client.get("/api/setup/gpus", headers=setup_code_header(client))
    assert r.status_code == 200, r.text
    assert [g["name"] for g in r.json()] == ["A4000"]


# ---------------------------------------------------------------------------
# The macOS app's own window keeps its exemption on the GET as on the POSTs
# ---------------------------------------------------------------------------

SHELL_TOKEN = "s" * 40


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "peer,needs_code",
    [
        ("127.0.0.1", False),  # the Mac app's own window
        ("192.168.1.20", True),  # Share on Local Network: a LAN peer
    ],
)
async def test_mac_app_window_lists_gpus_without_the_code_and_a_lan_peer_does_not(
    tmp_data_dir, migrated_db_template, monkeypatch, one_gpu, peer, needs_code
):
    import shutil

    # Imported before VW_SHELL_TOKEN is set: the module's own `app = build_app()`
    # reads and pops that variable on first import.
    from app.main import build_app

    monkeypatch.setenv("VW_SHELL_TOKEN", SHELL_TOKEN)

    shutil.copyfile(migrated_db_template, tmp_data_dir / "vllm-warden.db")
    with TestClient(build_app()) as c:
        transport = httpx.ASGITransport(app=c.app, client=(peer, 50123))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8080") as h:
            r = await h.get("/api/setup/gpus")
    assert (r.status_code == 403) is needs_code, r.text
