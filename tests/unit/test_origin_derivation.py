"""An unconfigured deployment must accept its own public origin, not localhost.

Behind any reverse proxy — which is how LM Warden is normally deployed —
`VW_FRONTEND_ORIGIN` is usually unset, because nothing in the deploy flow knows
the public URL at container-build time. `load_settings` then falls back to
`("http://localhost:3000",)`, which is never the browser's origin, so
`require_matching_origin` 403s every request that carries one.

Observed on a live install at https://ultra86.vxloc.com. Login succeeded (it
carries no refresh cookie yet), then every page reload logged the operator out,
because the reload's `POST /api/auth/refresh` was rejected before it could read
the cookie:

    Origin: https://ultra86.vxloc.com  ->  403   origin mismatch
    Origin: http://localhost:3000      ->  401   (reached the handler)

The existing code already knows how to derive the origin from the request, but
only under `trust_proxy_origin`, which defaults False and must be set by hand —
so it does not help the case where nothing was configured at all.

Deriving is safe, and is the same reasoning as PodWarden Core's OIDC redirect
base (core#2599): the browser sets both `Origin` and `Host`, and a page cannot
forge `Host` on a cross-site fetch. Comparing them therefore still answers the
question CSRF protection actually asks — "did this request originate from the
same place it was sent to?" — while a hardcoded localhost answers a question
nobody asked.

The Settings-level fail-closed guarantee is deliberately preserved: constructing
`Settings(allowed_origins=(), derive_origin_from_request=False)` still blocks
everything. Derivation is opt-in state that only `load_settings` turns on, and
only when the operator configured no origin.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from app.auth.origin import require_matching_origin
from app.config import load_settings


class _Req:
    """Minimal Request stand-in: headers plus a url.scheme."""

    def __init__(self, headers: dict[str, str], scheme: str = "http"):
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.url = type("U", (), {"scheme": scheme})()


# --------------------------------------------------------------------------
# The live failure
# --------------------------------------------------------------------------


def test_unconfigured_deployment_accepts_its_own_public_origin():
    req = _Req(
        {
            "origin": "https://ultra86.vxloc.com",
            "host": "ultra86.vxloc.com",
            "x-forwarded-proto": "https",
            "x-forwarded-host": "ultra86.vxloc.com",
        },
        scheme="http",
    )
    # No configured allowlist — exactly what an un-templated deploy produces.
    require_matching_origin(req, (), derive_from_request=True)


def test_it_works_without_forwarded_headers_too():
    """Not every proxy sets X-Forwarded-*; the request's own Host still answers."""
    req = _Req({"origin": "https://ultra86.vxloc.com", "host": "ultra86.vxloc.com"}, scheme="https")
    require_matching_origin(req, (), derive_from_request=True)


# --------------------------------------------------------------------------
# Derivation must not become a hole
# --------------------------------------------------------------------------


def test_a_foreign_origin_is_still_rejected():
    """The whole point: an attacker's page cannot forge Host on a cross-site
    fetch, so Origin != Host and the request is refused."""
    req = _Req({"origin": "https://evil.example", "host": "ultra86.vxloc.com"}, scheme="https")
    with pytest.raises(HTTPException) as exc:
        require_matching_origin(req, (), derive_from_request=True)
    assert exc.value.status_code == 403


def test_a_missing_origin_is_still_rejected():
    req = _Req({"host": "ultra86.vxloc.com"}, scheme="https")
    with pytest.raises(HTTPException) as exc:
        require_matching_origin(req, (), derive_from_request=True)
    assert exc.value.status_code == 403


def test_scheme_mismatch_is_rejected():
    """http://host must not satisfy a request that arrived over https."""
    req = _Req(
        {
            "origin": "http://ultra86.vxloc.com",
            "host": "ultra86.vxloc.com",
            "x-forwarded-proto": "https",
        },
        scheme="https",
    )
    with pytest.raises(HTTPException):
        require_matching_origin(req, (), derive_from_request=True)


# --------------------------------------------------------------------------
# The existing fail-closed contract is untouched
# --------------------------------------------------------------------------


def test_settings_level_fail_closed_still_blocks_everything():
    """`Settings(allowed_origins=())` with derivation off blocks all origins.

    config.py documents this as a deliberate guarantee, separate from
    env-parse leniency. Derivation must be opt-in state, not a new default
    that quietly reopens it.
    """
    req = _Req({"origin": "https://ultra86.vxloc.com", "host": "ultra86.vxloc.com"}, scheme="https")
    with pytest.raises(HTTPException):
        require_matching_origin(req, (), derive_from_request=False)


def test_an_explicit_allowlist_still_wins():
    req = _Req(
        {"origin": "https://configured.example", "host": "ultra86.vxloc.com"}, scheme="https"
    )
    require_matching_origin(req, ("https://configured.example",), derive_from_request=True)


# --------------------------------------------------------------------------
# load_settings wiring
# --------------------------------------------------------------------------


def _base_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VW_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("VW_COOKIE_SECRET", "x" * 40)


def test_unset_origin_enables_derivation(monkeypatch, tmp_path):
    _base_env(monkeypatch, tmp_path)
    monkeypatch.delenv("VW_FRONTEND_ORIGIN", raising=False)
    s = load_settings()
    assert s.derive_origin_from_request is True
    # The localhost default is KEPT, not replaced: local development runs the
    # frontend on :3000 against this API on :8080, which is genuinely
    # cross-origin, so derivation alone would reject every dev request.
    assert s.allowed_origins == ("http://localhost:3000",)


def test_blank_origin_enables_derivation(monkeypatch, tmp_path):
    """A blank-but-set value is what the deploy template actually produces."""
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("VW_FRONTEND_ORIGIN", "")
    s = load_settings()
    assert s.derive_origin_from_request is True
    assert s.allowed_origins == ("http://localhost:3000",)


def test_an_explicit_origin_disables_derivation(monkeypatch, tmp_path):
    """Configuring an allowlist is a deliberate act — honour it exactly."""
    _base_env(monkeypatch, tmp_path)
    monkeypatch.setenv("VW_FRONTEND_ORIGIN", "https://configured.example")
    s = load_settings()
    assert s.allowed_origins == ("https://configured.example",)
    assert s.derive_origin_from_request is False


# --------------------------------------------------------------------------
# Many domains per workload — the case a single env var cannot express
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain",
    [
        "https://ultra86.vxloc.com",
        "https://flint88.ichinichi.ai",
        "https://a-third-name.example",
    ],
)
def test_every_attached_domain_is_accepted(domain):
    """A workload may answer on several domains, and the set changes over time.

    That is the case a configured allowlist handles worst: `VW_FRONTEND_ORIGIN`
    would have to be re-templated every time an operator attaches or removes a
    domain, and nothing in the deploy flow does that. Derivation needs no
    knowledge of the set at all — each request answers for the host it arrived
    on, so a domain attached tomorrow works without redeploying.
    """
    host = domain.split("://", 1)[1]
    req = _Req(
        {"origin": domain, "host": host, "x-forwarded-proto": "https", "x-forwarded-host": host}
    )
    require_matching_origin(req, (), derive_from_request=True)


def test_one_attached_domain_does_not_authorise_another():
    """Derivation is per-request, not a union: a request that arrived on one
    host still refuses an Origin claiming a different one."""
    req = _Req(
        {
            "origin": "https://flint88.ichinichi.ai",
            "host": "ultra86.vxloc.com",
            "x-forwarded-proto": "https",
            "x-forwarded-host": "ultra86.vxloc.com",
        }
    )
    with pytest.raises(HTTPException) as exc:
        require_matching_origin(req, (), derive_from_request=True)
    assert exc.value.status_code == 403


# --------------------------------------------------------------------------
# #372: a TLS edge LM Warden does not trust for X-Forwarded-Proto
# --------------------------------------------------------------------------
#
# The edge (LM Warden OS's own Caddy, a load balancer, Cloudflare) speaks https
# to the browser and plain http to LM Warden, and sends no X-Forwarded-Proto
# LM Warden believes. The derived origin is then http://H while the browser's
# Origin is https://H. Same host, same port as sent: accepted. Upgrade only.

H = "lmw.example.com"


def _allowed(origin: str, host: str, *, configured=(), derive=True, trust=False, **extra) -> bool:
    from app.auth.origin import origin_allowed

    headers = {"origin": origin, "host": host, **extra}
    return origin_allowed(
        _Req(headers, scheme="http"),
        origin,
        configured,
        trust_proxy_origin=trust,
        derive_from_request=derive,
    )


def test_https_origin_matches_the_derived_http_origin_of_the_same_host():
    assert _allowed(f"https://{H}", H)


def test_https_origin_matches_under_trust_proxy_origin_without_forwarded_proto():
    # The forwarded host alone, no X-Forwarded-Proto: the derived origin is http.
    assert _allowed(
        f"https://{H}", "10.0.0.5:8080", derive=False, trust=True, **{"x-forwarded-host": H}
    )


def test_http_origin_against_a_derived_https_origin_is_refused():
    # A downgrade, never an upgrade.
    assert not _allowed(f"http://{H}", H, **{"x-forwarded-proto": "https"})


def test_https_origin_for_another_host_is_refused():
    assert not _allowed("https://evil.example", H)
    assert not _allowed(f"https://{H}.evil.example", H)
    assert not _allowed(f"https://sub.{H}", H)


@pytest.mark.parametrize("origin", ["null", "", "garbage", "https://", "https:///", "file://x"])
def test_null_or_garbage_origin_is_refused(origin):
    assert not _allowed(origin, H)


@pytest.mark.parametrize(
    "origin",
    [
        f"https://user@{H}",
        f"https://user:pw@{H}",
        f"https://{H}/path",
        f"https://{H}?q=1",
        f"https://{H}#f",
        f"https://{H}:notaport",
        f"https://{H}:99999",
        f"wss://{H}",
        "https://lmw.ex\tample.com",
        f"https://{H}\n",
        f"https://{H}\r",
        f"https://{H} ",
    ],
)
def test_an_origin_that_is_not_scheme_host_port_is_refused(origin):
    assert not _allowed(origin, H)


def test_configured_frontend_origin_is_unchanged():
    # VW_FRONTEND_ORIGIN set: derivation is off, and the upgrade with it.
    assert not _allowed(f"https://{H}", H, configured=("https://other.example",), derive=False)
    assert _allowed("https://other.example", H, configured=("https://other.example",), derive=False)


def test_derivation_off_refuses_the_upgrade():
    assert not _allowed(f"https://{H}", H, derive=False, trust=False)


# Ports: compared by effective value. No port in Origin means 443 (https).
# On the derived side, a bare Host means the port the browser sent to, which
# for an https page is 443.


def test_host_with_port_443_matches_https_origin_without_port():
    assert _allowed(f"https://{H}", f"{H}:443")


def test_host_with_another_port_does_not_match_https_origin_without_port():
    assert not _allowed(f"https://{H}", f"{H}:8080")
    assert not _allowed(f"https://{H}", f"{H}:80")


def test_same_explicit_port_on_both_sides_matches():
    assert _allowed(f"https://{H}:8443", f"{H}:8443")


def test_explicit_origin_port_against_a_bare_host_is_refused():
    assert not _allowed(f"https://{H}:8443", H)
    assert not _allowed(f"https://{H}:8443", f"{H}:8444")


def test_explicit_default_port_in_origin_matches_a_bare_host():
    assert _allowed(f"https://{H}:443", H)


def test_ip_literal_hosts_upgrade_too():
    assert _allowed("https://10.0.0.5", "10.0.0.5")
    assert _allowed("https://[fd00::5]", "[fd00::5]")
    assert not _allowed("https://[fd00::5]", "[fd00::6]")


def test_host_names_compare_case_insensitively():
    assert _allowed(f"https://{H}", H.upper())
