# ruff: noqa: F811  (the daemon fixture is imported, then used as an argument)
"""Keeping a conversation warm: ``POST /api/kv/warm``, its settings, and the after-a-turn hook
(``app.kv.warm``). The daemon is a fake that records the ``pin`` it is sent."""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from typing import Any

import pytest

from app.kv import warm
from app.kv.warm import WarmConfig
from app.proxy import kv as proxy_kv
from tests.conftest import csrf_header, seed_admin_token
from tests.unit.lmw_kv.test_daemon import running  # noqa: F401  (fixture)
from tests.unit.stats.test_forest_routes import _ready_key

SESSION = "ab12cd34" * 4


class FakePin:
    def __init__(self, reply: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.reply = {"pinned": 3, "ram": 3, "nvme": 0, "missing": 0, "refused": 0,
                      "released": 0, "preload_queued": 0, "session_known": True,
                      "chain_blocks": 3, "tenant_ram_bytes": 300, "tenant_nvme_bytes": 0,
                      "ram_bytes": 300, "nvme_bytes": 0} if reply is None else reply  # fmt: skip

    def pin(
        self, ns_id: bytes, keys: list[bytes], ttl_s: float, **kw: Any
    ) -> dict[str, Any] | None:
        self.calls.append((ns_id, keys, ttl_s, kw))
        return self.reply or None


class Sup:
    def __init__(self, client: Any) -> None:
        self._c = client

    def client(self) -> Any:
        return self._c

    async def stop(self) -> None:
        return None


def _on(
    client: Any, tmp_data_dir: Any, pin: FakePin | None = None, **cfg: Any
) -> tuple[dict[str, str], FakePin, Any]:
    db_path, plain, admin = _ready_key(client, tmp_data_dir)
    admin = {**admin, **csrf_header(client)}
    client.inference_secret = plain  # type: ignore[attr-defined]
    fake = pin or FakePin()
    client.app.state.kv_store = Sup(fake)
    client.app.state.kv_warm = WarmConfig(**{"enabled": True, **cfg})
    return admin, fake, db_path


def _post(client: Any, admin: dict[str, str], **body: Any) -> Any:
    payload = {"session": SESSION, "token_id": "tok1", "ttl_min": 10, **body}
    return client.post("/api/kv/warm", json=payload, headers=admin)


def _tenant_of_tok1(client: Any, db_path: Any) -> bytes:
    from lmw_kv import scopes

    with sqlite3.connect(db_path) as db:
        (tid,) = db.execute("SELECT kv_tenant_id FROM api_tokens WHERE id = 'tok1'").fetchone()
    return scopes.tenant_tag(client.app.state.kvsig_key.secret, tid or "internal")


# ---- the endpoint ----------------------------------------------------------------------


def test_the_endpoint_needs_an_admin_credential(tmp_data_dir: Any, client: Any) -> None:
    _admin, fake, db_path = _on(client, tmp_data_dir)
    assert client.post("/api/kv/warm", json={}).status_code in (401, 403)
    _id, vwa = seed_admin_token(db_path)  # an admin token is a credential here (no session)
    r = client.post(
        "/api/kv/warm",
        json={"session": SESSION, "token_id": "tok1", "ttl_min": 5},
        headers={"Authorization": f"Bearer {vwa}"},
    )
    assert r.status_code == 200, r.text
    # an inference key's own secret is not an admin credential
    plain = client.inference_secret  # type: ignore[attr-defined]
    r = client.post(
        "/api/kv/warm",
        json={"session": SESSION, "token_id": "tok1"},
        headers={"Authorization": f"Bearer {plain}"},
    )
    assert r.status_code in (401, 403) and len(fake.calls) == 1


def test_a_warm_request_reaches_the_daemon_with_the_keys_tenant_and_a_session_tag(
    tmp_data_dir: Any, client: Any
) -> None:
    from lmw_kv import scopes

    admin, fake, db_path = _on(client, tmp_data_dir)
    r = _post(client, admin, preload=True)
    assert r.status_code == 200, r.text
    ns, keys, ttl_s, kw = fake.calls[0]
    tenant = _tenant_of_tok1(client, db_path)
    assert (ns, keys, ttl_s) == (b"", [], 600.0)
    assert kw == {
        "tenant": tenant, "preload": True, "session": scopes.session_tag(tenant, SESSION)
    }  # fmt: skip
    body = r.json()
    assert body["pinned"] == 3 and body["session_known"] is True and body["ttl_s"] == 600.0
    assert "ram_bytes" not in body  # only the key's own figures come back
    assert SESSION not in str(fake.calls)  # the id itself never reaches the daemon


def test_ttl_is_capped_by_the_setting_and_zero_releases(tmp_data_dir: Any, client: Any) -> None:
    admin, fake, _ = _on(client, tmp_data_dir, max_ttl_min=30)
    assert _post(client, admin, ttl_min=500).json()["ttl_s"] == 1800.0
    assert _post(client, admin, ttl_min=0).json()["ttl_s"] == 0.0
    assert [c[2] for c in fake.calls] == [1800.0, 0.0]
    assert _post(client, admin, ttl_min=1441).status_code == 422
    assert _post(client, admin, ttl_min=-1).status_code == 422


def test_off_by_default_is_a_409_and_the_daemon_hears_nothing(
    tmp_data_dir: Any, client: Any
) -> None:
    admin, fake, _ = _on(client, tmp_data_dir)
    client.app.state.kv_warm = WarmConfig()  # what a fresh install has
    r = _post(client, admin)
    assert r.status_code == 409 and "kv_warm_sessions" in r.json()["detail"]
    assert fake.calls == []


def test_bad_bodies_are_refused(tmp_data_dir: Any, client: Any) -> None:
    admin, fake, _ = _on(client, tmp_data_dir)
    assert _post(client, admin, session="short").status_code == 422
    assert _post(client, admin, session="req:" + "a" * 40).status_code == 422
    assert _post(client, admin, session=SESSION + "\n").status_code == 422  # fullmatch
    assert _post(client, admin, surprise=1).status_code == 422  # extra="forbid"
    assert _post(client, admin, token_id="nope").status_code == 404
    assert fake.calls == []


def test_the_store_down_or_too_old_is_a_503_not_a_500(tmp_data_dir: Any, client: Any) -> None:
    admin, fake, _ = _on(client, tmp_data_dir)
    client.app.state.kv_store = Sup(None)
    assert _post(client, admin).status_code == 503
    client.app.state.kv_store = Sup(FakePin({}))  # pin() gives None: unknown_op or a failure
    assert _post(client, admin).status_code == 503

    class Boom:
        def pin(self, *a: Any, **k: Any) -> None:
            raise OSError("socket")

    client.app.state.kv_store = Sup(Boom())
    assert _post(client, admin).status_code == 503


def test_a_session_the_store_never_heard_of_is_not_an_error(tmp_data_dir: Any, client: Any) -> None:
    admin, _, _ = _on(client, tmp_data_dir, pin=FakePin({"pinned": 0, "session_known": False}))
    r = _post(client, admin)
    assert r.status_code == 200 and r.json()["session_known"] is False and r.json()["pinned"] == 0
    assert warm.COUNTS["unknown_session"] >= 1


def test_the_route_is_in_the_openapi_with_a_forbidding_body(client: Any) -> None:
    spec = client.app.openapi()
    body = spec["components"]["schemas"]["WarmBody"]
    assert body["additionalProperties"] is False and "/api/kv/warm" in spec["paths"]


# ---- the settings -----------------------------------------------------------------------


def test_parse_config_defaults_are_off_and_bad_values_are_the_default() -> None:
    assert warm.parse_config({}) == WarmConfig()
    assert WarmConfig().pin_pct == 0 and WarmConfig(enabled=True).pin_pct == 10
    cfg = warm.parse_config(
        {
            "kv_warm_sessions": "true",
            "kv_warm_after_turn_min": "15",
            "kv_pin_max_pct": "30",
            "kv_pin_max_ttl_min": "120",
        }  # fmt: skip
    )
    assert cfg == WarmConfig(True, 15, 30, 120, 512) and cfg.pin_pct == 30
    junk = warm.parse_config(
        {
            "kv_warm_sessions": "maybe",
            "kv_warm_after_turn_min": "-3",
            "kv_pin_max_pct": "99",
            "kv_pin_max_ttl_min": "x",
        }  # fmt: skip
    )
    assert junk == WarmConfig()


def test_patch_runtime_takes_the_warm_settings_with_bounds(tmp_data_dir: Any, client: Any) -> None:
    _db, _plain, admin = _ready_key(client, tmp_data_dir)
    admin = {**admin, **csrf_header(client)}
    ok = {"kv_warm_sessions": True, "kv_warm_after_turn_min": 20, "kv_pin_max_pct": 25,
          "kv_pin_max_ttl_min": 90}  # fmt: skip
    assert client.patch("/api/settings/runtime", json=ok, headers=admin).status_code == 200
    got = client.get("/api/settings/runtime", headers=admin).json()
    assert got["kv_warm_sessions"] in (True, "true") and int(got["kv_pin_max_pct"]) == 25
    for bad in ({"kv_pin_max_pct": 51}, {"kv_pin_max_ttl_min": 0}, {"kv_warm_after_turn_min": 1441},
                {"kv_warm_sessions": "maybe"}, {"kv_pin_floor_mb": 65537}, {"kv_pin_floor_mb": -1}):  # fmt: skip
        assert client.patch("/api/settings/runtime", json=bad, headers=admin).status_code == 422


# ---- the automatic hook ------------------------------------------------------------------


def _state(fake: Any, cfg: WarmConfig, db_path: Any, nk: bytes) -> Any:
    return SimpleNamespace(
        kv_store=Sup(fake),
        kv_warm=cfg,
        settings=SimpleNamespace(db_path=db_path),
        kvsig_key=SimpleNamespace(secret=nk),
    )


def test_after_a_turn_the_session_is_kept_warm_only_when_both_settings_are_on(
    tmp_data_dir: Any, client: Any
) -> None:
    _admin, fake, db_path = _on(client, tmp_data_dir)
    nk = client.app.state.kvsig_key.secret

    def run(cfg: WarmConfig, token: str | None = "tok1", session: str | None = SESSION) -> int:
        fake.calls.clear()
        asyncio.run(warm.after_turn(_state(fake, cfg, db_path, nk), token, session))
        return len(fake.calls)

    assert run(WarmConfig()) == 0  # the master switch is off
    assert run(WarmConfig(enabled=True)) == 0  # after_turn_min 0: off
    assert run(WarmConfig(enabled=True, after_turn_min=5), token=None) == 0
    assert run(WarmConfig(enabled=True, after_turn_min=5), session=None) == 0
    assert run(WarmConfig(enabled=True, after_turn_min=5), token="gone") == 0
    assert run(WarmConfig(enabled=True, after_turn_min=5)) == 1
    assert fake.calls[0][2] == 300.0  # five minutes


def test_the_hook_asks_again_once_when_the_session_was_not_noted_yet(
    tmp_data_dir: Any, client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _admin, _fake, db_path = _on(client, tmp_data_dir)
    fake = FakePin({"pinned": 0, "session_known": False})
    nk = client.app.state.kvsig_key.secret

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr(warm.asyncio, "sleep", no_sleep)
    asyncio.run(
        warm.after_turn(_state(fake, WarmConfig(enabled=True, after_turn_min=5), db_path, nk),
                        "tok1", SESSION)
    )  # fmt: skip
    assert len(fake.calls) == 2


def test_the_hook_never_raises(tmp_data_dir: Any, client: Any) -> None:
    _admin, _fake, db_path = _on(client, tmp_data_dir)
    nk = client.app.state.kvsig_key.secret

    class Boom:
        def pin(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("x")

    asyncio.run(
        warm.after_turn(
            _state(Boom(), WarmConfig(enabled=True, after_turn_min=5), db_path, nk), "tok1", SESSION
        )
    )


def test_the_proxy_marks_requests_warm_only_when_asked() -> None:
    body: dict[str, Any] = {}
    proxy_kv.set_kv_params(body, req_id="r", conv=None, session="s")
    assert "lmw_warm" not in body["kv_transfer_params"]  # the wire shape is unchanged
    proxy_kv.set_kv_params(body, req_id="r", conv=None, session="s", warm="ref")
    assert body["kv_transfer_params"]["lmw_warm"] == "ref"


# ---- end to end: a proxied request, the engine's note, the endpoint -----------------------


def test_the_id_the_live_page_shows_warms_the_session_the_engine_noted(running: Any) -> None:
    """The proxy marks the request with the session's lookup ref (what ``/api/kv/live`` shows),
    the connector notes where the prefix ends when the request finishes, and ``warm`` named by
    that same id pins the stored blocks of the real store daemon."""
    import time

    from app.sessions.refs import sess_ref
    from lmw_kv import connector_logic as cl
    from lmw_kv.fair import Policy
    from tests.unit.lmw_kv.test_window_chunks import BS, CFG, GROUPS, MODEL_ID, MODEL_NS, SECRET

    tenant = b"\x09" * 16
    # the proxy's side: the ref of (key, session), and the request's kv_transfer_params
    ref = sess_ref("cookie-secret", "tok1", "client-session-id-1")
    assert ref is not None and warm.SESSION_RE.fullmatch(ref)
    body: dict[str, Any] = {}
    proxy_kv.set_kv_params(
        body, req_id="r1", conv=None, session="client-session-id-1", tenant=tenant.hex(), warm=ref
    )
    params = body["kv_transfer_params"]
    # the engine's side, against the real daemon
    c = running.client()
    g = GROUPS[0]
    ns = c.register_ns(cl.store_namespace(MODEL_NS, g, 0), {cl.store_group_name(g, 0): 1000})
    assert ns is not None
    sched = cl.SchedulerLogic(c, SECRET, CFG, MODEL_ID, [g], {0: ns}, BS)
    toks = list(range(40 * BS))
    sched.match("r1", toks, params, 0)
    req = sched._reqs["r1"]
    parent = req.root
    for i, key in enumerate(req.keys):  # what the saves of the step did
        assert c.begin_save(ns, key, parent, b"", tenant=tenant, depth=i) is not None
        c.commit_save(ns, key)
        parent = key
    running.store.flush()
    req.saved_upto = len(req.keys)
    sched.finished("r1")
    end = time.monotonic() + 5
    while not running.store._sessions and time.monotonic() < end:
        time.sleep(0.01)
    assert running.store._sessions, "the engine never noted the session"
    # the api's side: the id the operator copies from /api/kv/live
    running.store.set_policy(Policy(pin_max_pct=50))
    state = SimpleNamespace(kv_store=Sup(c), kv_warm=WarmConfig(enabled=True))
    tag_tenant = tenant  # what warm.tenant_of_token derives for this key
    got = asyncio.run(warm.warm(state, tag_tenant, "s_" + ref, 10, preload=True))
    # the daemon fixture's pool is small, so the walk ends at the RAM limit, and says so
    assert got["session_known"] is True and got["chain_blocks"] == 40
    assert got["pinned"] > 0 and got["pinned"] + got["refused"] == 40
    assert got["refused_reason"] == "global" and got["ram_limit_bytes"] > 0
    assert got["ram"] > 0 and got["tenant_ram_bytes"] <= got["ram_limit_bytes"]
    assert running.store.stats()["pins"]["ram_blocks"] == got["ram"]
    # the same id under another key is another session: the store knows nothing of it
    other = asyncio.run(warm.warm(state, b"\x0a" * 16, ref, 10))
    assert other["session_known"] is False and other["pinned"] == 0
