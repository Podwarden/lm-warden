"""The auth parity cases: one request each, and the answer the Python app gives it.

Two doors, the same on both targets:

* ``jwt``: a ``require_jwt`` GET -- on Python ``GET /api/edition``
  (app/editions/routes_api.py), on lmw ``GET /__test/auth?need=any``;
* ``session``: a ``require_session`` POST behind the CSRF layer -- on Python
  ``POST /api/admin-tokens`` (app/admin_tokens/routes_api.py) with an empty JSON
  body, on lmw ``POST /__test/auth?need=session``.

A refusal is pinned exactly: status, the body's bytes and, for a 429, ``Retry-After``.
An accepted request is answered by the route itself, so it is pinned per target: on
lmw 200 ``{"user": ..., "principal": ...}``; on Python the route's own answer once the
auth layer let it through (200 for the GET; 422 for the POST, whose empty body fails
validation only after ``require_session`` has run, so nothing is created).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jwt as pyjwt

SESSION_ONLY_MESSAGE = (
    "This endpoint needs a signed-in session; admin tokens are refused here. "
    "An admin token cannot issue, refresh, revoke or inspect admin tokens, "
    "sign a session out, or mint SSE tickets, so a leaked one cannot copy, "
    "extend or hide itself."
)
SESSION_ONLY: dict[str, Any] = {
    "detail": {"error_code": "session_only", "message": SESSION_ONLY_MESSAGE}
}
#: A foreign origin, from the IETF documentation names.
FOREIGN_ORIGIN = "https://attacker.example"


def detail(text: str) -> dict[str, Any]:
    return {"detail": text}


@dataclass
class Creds:
    """Everything the cases need, made through the Python app's own API at fixture time."""

    admin: str
    #: The server's own origin, as a browser on it would send it.
    origin: str
    jwt_secret: str
    cookie_secret: str
    #: A live session's access token, and its session id.
    access: str
    sid: str
    #: An access token whose session was signed out.
    ended_access: str
    #: Admin tokens by role: ``(id, plaintext)``.
    tokens: dict[str, tuple[str, str]] = field(default_factory=dict)

    def forge(
        self, claims: dict[str, Any], *, secret: str | None = None, alg: str = "HS256"
    ) -> str:
        return pyjwt.encode(claims, secret or self.jwt_secret, algorithm=alg)

    def claims(self, **over: Any) -> dict[str, Any]:
        now = int(time.time())
        base: dict[str, Any] = {
            "sub": self.admin,
            "typ": "access",
            "sid": self.sid,
            "iat": now,
            "exp": now + 600,
        }
        for k, v in over.items():
            if v is None:
                base.pop(k, None)
            else:
                base[k] = v
        return base

    def csrf(self, binding: str) -> str:
        """app/auth/csrf.py::generate_csrf_token."""
        return hmac.new(self.cookie_secret.encode(), binding.encode(), hashlib.sha256).hexdigest()

    def token(self, role: str) -> str:
        return self.tokens[role][1]

    def principal(self, role: str) -> str:
        return f"admin_token:{self.tokens[role][0]}"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def unsigned(claims: dict[str, Any]) -> str:
    """An ``alg: none`` token."""
    header = _b64(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    return f"{header}.{_b64(json.dumps(claims).encode())}."


Headers = dict[str, str]


@dataclass(frozen=True)
class Case:
    name: str
    door: str  # "jwt" | "session"
    headers: Callable[[Creds], Headers]
    #: None: accepted, as ``principal`` (a callable of the creds). Else the refusal.
    status: int | None = None
    body: dict[str, Any] | None = None
    principal: Callable[[Creds], str] | None = None


def ok(
    name: str, door: str, headers: Callable[[Creds], Headers], principal: Callable[[Creds], str]
) -> Case:
    return Case(name, door, headers, principal=principal)


def refused(
    name: str, door: str, headers: Callable[[Creds], Headers], status: int, body: dict[str, Any]
) -> Case:
    return Case(name, door, headers, status=status, body=body)


def bearer(token: str, **extra: str) -> Headers:
    return {"Authorization": f"Bearer {token}", **extra}


def session(c: Creds) -> str:
    return "session"


def _admin(role: str) -> Callable[[Creds], str]:
    return lambda c: c.principal(role)


CASES: list[Case] = [
    # --- require_jwt: a session access JWT ------------------------------------------------
    ok("session_valid", "jwt", lambda c: bearer(c.access), session),
    ok(
        "session_scheme_case_insensitive",
        "jwt",
        lambda c: {"Authorization": f"bEaReR {c.access}"},
        session,
    ),
    ok("session_forged_with_the_secret", "jwt", lambda c: bearer(c.forge(c.claims())), session),
    refused(
        "session_expired",
        "jwt",
        lambda c: bearer(c.forge(c.claims(exp=int(time.time()) - 60))),
        401,
        detail("invalid token"),
    ),
    refused(
        "session_wrong_signature",
        "jwt",
        lambda c: bearer(c.forge(c.claims(), secret="not-the-secret-" + "x" * 32)),
        401,
        detail("invalid token"),
    ),
    refused(
        "session_alg_hs512",
        "jwt",
        lambda c: bearer(c.forge(c.claims(), alg="HS512")),
        401,
        detail("invalid token"),
    ),
    refused(
        "session_alg_none",
        "jwt",
        lambda c: bearer(unsigned(c.claims())),
        401,
        detail("invalid token"),
    ),
    refused(
        "session_not_yet_valid",
        "jwt",
        lambda c: bearer(c.forge(c.claims(nbf=int(time.time()) + 600))),
        401,
        detail("invalid token"),
    ),
    refused(
        "session_with_audience",
        "jwt",
        lambda c: bearer(c.forge(c.claims(aud="someone"))),
        401,
        detail("invalid token"),
    ),
    refused(
        "typ_refresh",
        "jwt",
        lambda c: bearer(c.forge(c.claims(typ="refresh"))),
        401,
        detail("wrong token type"),
    ),
    refused(
        "typ_forest",
        "jwt",
        lambda c: bearer(c.forge(c.claims(typ="forest"))),
        401,
        detail("wrong token type"),
    ),
    refused(
        "typ_missing",
        "jwt",
        lambda c: bearer(c.forge(c.claims(typ=None))),
        401,
        detail("wrong token type"),
    ),
    refused(
        "sub_missing",
        "jwt",
        lambda c: bearer(c.forge(c.claims(sub=None))),
        401,
        detail("missing subject"),
    ),
    refused(
        "sub_empty",
        "jwt",
        lambda c: bearer(c.forge(c.claims(sub=""))),
        401,
        detail("missing subject"),
    ),
    refused("sid_revoked", "jwt", lambda c: bearer(c.ended_access), 401, detail("session ended")),
    refused(
        "sid_unknown",
        "jwt",
        lambda c: bearer(c.forge(c.claims(sid="no-such-session"))),
        401,
        detail("session ended"),
    ),
    refused(
        "sid_missing",
        "jwt",
        lambda c: bearer(c.forge(c.claims(sid=None))),
        401,
        detail("session ended"),
    ),
    refused(
        "sid_of_another_subject",
        "jwt",
        lambda c: bearer(c.forge(c.claims(sub="someone-else"))),
        401,
        detail("session ended"),
    ),
    # --- require_jwt: an admin token ----------------------------------------------------------
    ok("admin_token_valid", "jwt", lambda c: bearer(c.token("valid")), _admin("valid")),
    refused(
        "admin_token_expired",
        "jwt",
        lambda c: bearer(c.token("expired")),
        401,
        detail("token expired"),
    ),
    ok("admin_token_revoked_in_grace", "jwt", lambda c: bearer(c.token("grace")), _admin("grace")),
    # Refreshed with no grace: the predecessor's revoked_at is not in the future.
    refused(
        "admin_token_rotated_grace_over",
        "jwt",
        lambda c: bearer(c.token("rotated")),
        401,
        detail("token revoked"),
    ),
    refused(
        "admin_token_revoked",
        "jwt",
        lambda c: bearer(c.token("revoked")),
        401,
        detail("token revoked"),
    ),
    refused(
        "admin_token_paused",
        "jwt",
        lambda c: bearer(c.token("paused")),
        403,
        detail("token paused"),
    ),
    refused(
        "admin_token_unknown",
        "jwt",
        lambda c: bearer("vwa_" + "a" * 56),
        401,
        detail("unknown token"),
    ),
    # An inference key never unlocks /api: it is not an admin token, so it is read as a JWT.
    refused(
        "inference_key", "jwt", lambda c: bearer(c.token("inference")), 401, detail("invalid token")
    ),
    refused(
        "inference_key_vwi",
        "jwt",
        lambda c: bearer("vwi_" + "b" * 56),
        401,
        detail("invalid token"),
    ),
    # --- the header itself ----------------------------------------------------------------------
    refused("header_missing", "jwt", lambda c: {}, 401, detail("missing bearer token")),
    refused(
        "header_basic_scheme",
        "jwt",
        lambda c: {"Authorization": "Basic YWRtaW46YWRtaW4="},
        401,
        detail("missing bearer token"),
    ),
    refused(
        "header_bearer_without_value",
        "jwt",
        lambda c: {"Authorization": "Bearer"},
        401,
        detail("missing bearer token"),
    ),
    refused(
        "header_bearer_garbage", "jwt", lambda c: bearer("not.a.jwt"), 401, detail("invalid token")
    ),
    refused(
        "header_bearer_one_segment",
        "jwt",
        lambda c: bearer("garbage"),
        401,
        detail("invalid token"),
    ),
    # A safe method skips the CSRF layer even with the app's cookies.
    ok(
        "get_with_cookies_without_csrf",
        "jwt",
        lambda c: bearer(c.access, Cookie="vw_csrf_id=abc"),
        session,
    ),
    # --- require_session, and the CSRF layer in front of it ----------------------------------
    ok("post_session_without_cookies", "session", lambda c: bearer(c.access), session),
    refused(
        "post_csrf_missing",
        "session",
        lambda c: bearer(c.access, Cookie="vw_csrf_id=abc"),
        403,
        detail("csrf token invalid"),
    ),
    refused(
        "post_csrf_wrong",
        "session",
        lambda c: bearer(c.access, Cookie="vw_csrf_id=abc", **{"X-CSRF-Token": "0" * 64}),
        403,
        detail("csrf token invalid"),
    ),
    ok(
        "post_csrf_right",
        "session",
        lambda c: bearer(c.access, Cookie="vw_csrf_id=abc", **{"X-CSRF-Token": c.csrf("abc")}),
        session,
    ),
    ok(
        "post_csrf_bound_to_the_session_cookie",
        "session",
        lambda c: bearer(
            c.access, Cookie="vw_csrf_id=abc; vw_session=sess1", **{"X-CSRF-Token": c.csrf("sess1")}
        ),
        session,
    ),
    refused(
        "post_csrf_of_the_csrf_cookie_when_a_session_cookie_is_there",
        "session",
        lambda c: bearer(
            c.access, Cookie="vw_csrf_id=abc; vw_session=sess1", **{"X-CSRF-Token": c.csrf("abc")}
        ),
        403,
        detail("csrf token invalid"),
    ),
    refused(
        "post_refresh_cookie_only",
        "session",
        lambda c: bearer(c.access, Cookie="vw_refresh=x"),
        403,
        detail("csrf token invalid"),
    ),
    refused(
        "post_foreign_origin",
        "session",
        lambda c: bearer(
            c.access,
            Cookie="vw_csrf_id=abc",
            Origin=FOREIGN_ORIGIN,
            **{"X-CSRF-Token": c.csrf("abc")},
        ),
        403,
        detail("origin mismatch"),
    ),
    refused(
        "post_foreign_referer",
        "session",
        lambda c: bearer(
            c.access,
            Cookie="vw_csrf_id=abc",
            Referer=FOREIGN_ORIGIN + "/page?x=1",
            **{"X-CSRF-Token": c.csrf("abc")},
        ),
        403,
        detail("origin mismatch"),
    ),
    refused(
        "post_origin_null",
        "session",
        lambda c: bearer(
            c.access, Cookie="vw_csrf_id=abc", Origin="null", **{"X-CSRF-Token": c.csrf("abc")}
        ),
        403,
        detail("origin mismatch"),
    ),
    refused(
        "post_foreign_origin_before_the_token",
        "session",
        lambda c: bearer(c.access, Cookie="vw_csrf_id=abc", Origin=FOREIGN_ORIGIN),
        403,
        detail("origin mismatch"),
    ),
    ok(
        "post_own_origin",
        "session",
        lambda c: bearer(
            c.access,
            Cookie="vw_csrf_id=abc",
            Origin=c.origin + "/",
            **{"X-CSRF-Token": c.csrf("abc")},
        ),
        session,
    ),
    ok(
        "post_own_referer",
        "session",
        lambda c: bearer(
            c.access,
            Cookie="vw_csrf_id=abc",
            Referer=c.origin + "/ui/tokens",
            **{"X-CSRF-Token": c.csrf("abc")},
        ),
        session,
    ),
    ok(
        "post_dev_origin",
        "session",
        lambda c: bearer(
            c.access,
            Cookie="vw_csrf_id=abc",
            Origin="http://localhost:3000",
            **{"X-CSRF-Token": c.csrf("abc")},
        ),
        session,
    ),
    ok(
        "post_foreign_origin_without_cookies",
        "session",
        lambda c: bearer(c.access, Origin=FOREIGN_ORIGIN),
        session,
    ),
    refused(
        "post_cookies_without_bearer_without_csrf",
        "session",
        lambda c: {"Cookie": "vw_csrf_id=abc"},
        403,
        detail("csrf token invalid"),
    ),
    refused(
        "post_cookies_without_bearer_with_csrf",
        "session",
        lambda c: {"Cookie": "vw_csrf_id=abc", "X-CSRF-Token": c.csrf("abc")},
        401,
        detail("missing bearer token"),
    ),
    refused("post_admin_token", "session", lambda c: bearer(c.token("valid")), 403, SESSION_ONLY),
    refused(
        "post_expired_admin_token",
        "session",
        lambda c: bearer(c.token("expired")),
        403,
        SESSION_ONLY,
    ),
    # A key bearer is the credential, whatever cookies ride along: no CSRF check.
    refused(
        "post_admin_token_with_cookies_without_csrf",
        "session",
        lambda c: bearer(c.token("valid"), Cookie="vw_csrf_id=abc"),
        403,
        SESSION_ONLY,
    ),
    refused(
        "post_unknown_admin_token",
        "session",
        lambda c: bearer("vwa_" + "c" * 56),
        401,
        detail("unknown token"),
    ),
    refused(
        "post_inference_key_with_cookies_without_csrf",
        "session",
        lambda c: bearer(c.token("inference"), Cookie="vw_csrf_id=abc"),
        401,
        detail("invalid token"),
    ),
    refused(
        "post_refresh_jwt",
        "session",
        lambda c: bearer(c.forge(c.claims(typ="refresh"))),
        401,
        detail("wrong token type"),
    ),
    refused(
        "post_ended_session",
        "session",
        lambda c: bearer(c.ended_access),
        401,
        detail("session ended"),
    ),
]
