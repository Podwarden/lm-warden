"""Which credential each route takes -- the control API's auth policy as data.

Read by tests/unit/auth/test_auth_matrix.py, which walks every mounted route,
sorts it into a bucket and fails when the route's dependencies do
not carry that bucket's guard (or a constant names a route that is gone), and
by app/openapi_spec.py, which marks the public routes and /v1 with `security: []`.

  inference  path starts with INFERENCE_PREFIX   require_bearer (vw_ keys)
  session    SESSION_ONLY_ROUTES, or under a     require_session
             SESSION_ONLY_PREFIXES path
  public     app/auth/public_routes.py           no credential
  key_stream KEY_STREAM_ROUTES                   require_key_ticket: a key holder's
                                                 single-use ticket, no header
  admin      every other route                   require_jwt / require_sse_ticket /
                                                 require_operator: a session JWT
                                                 or an admin token (vwa_...)

Keys are (METHOD, route.path) -- the template as declared, converters included.
Spec: docs/superpowers/specs/2026-09-19-admin-tokens-design.md.
"""

#: The OpenAI-compatible data plane. Inference tokens only; never an admin
#: token (decision 2).
INFERENCE_PREFIX = "/v1/"

#: Control-plane routes that take an INFERENCE key (vw_...) rather than a
#: control-plane credential: the key holder's forest login trades one for a
#: forest-only JWT. Sorted into the inference bucket (require_bearer, no admin
#: token, no session JWT).
INFERENCE_KEY_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/api/forest/login"),
        # The engine facts of the models the key may use (app/tokens/routes_me_engine.py): the
        # key as /v1 takes it, for a CLI that has nothing else. Needs the key's engine_facts flag.
        ("GET", "/api/me/engine"),
    }
)


def is_inference(method: str, path: str) -> bool:
    """Whether (METHOD, route.path) takes an inference key: /v1, or INFERENCE_KEY_ROUTES."""
    return path.startswith(INFERENCE_PREFIX) or (method, path) in INFERENCE_KEY_ROUTES


#: The Prompt Lens API for a key holder (app/lens/auth.py): every route under this prefix takes
#: an inference key (``vw_``, as /v1 takes it) OR the key holder's forest JWT, and an admin
#: credential gets 403 (``/api/lens/admin/*`` is the admin's, an ordinary admin route).
LENS_KEY_PREFIX = "/api/lens/me/"
#: The MCP endpoint: the same two credentials, and an admin credential too (the admin tool set).
LENS_MCP_ROUTE: tuple[str, str] = ("POST", "/api/lens/mcp")


def is_lens_key(method: str, path: str) -> bool:
    """Whether (METHOD, route.path) is a Prompt Lens key route (an inference key or a sign-in)."""
    return path.startswith(LENS_KEY_PREFIX)


def is_lens_mcp(method: str, path: str) -> bool:
    return (method, path) == LENS_MCP_ROUTE


#: The only routes a key holder's forest JWT (typ="forest") may open. Every
#: other route refuses it (tests/unit/auth/test_auth_matrix.py enforces both
#: directions).
FOREST_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/stats/forest"),
        ("GET", "/api/stats/requests"),
        # Sessions pages: read-only, scoped to the key's own token.
        ("GET", "/api/sessions"),
        ("GET", "/api/sessions/{session_id}"),
        ("GET", "/api/requests/{request_id}"),
        ("POST", "/api/forest/logout"),
    }
    | {
        # The key holder's own area (app/tokens/routes_me.py): see KEY_HOLDER_ROUTES.
        ("GET", "/api/me/key"),
        ("PATCH", "/api/me/key"),
        ("POST", "/api/me/key/kv-reset"),
        ("GET", "/api/me/key/cache"),
        ("POST", "/api/me/key/rotate"),
        ("POST", "/api/me/key/revoke"),
        ("GET", "/api/me/usage"),
        ("GET", "/api/me/cache"),
        ("GET", "/api/me/guard/events"),
        # The key holder's Stats view (app/tokens/routes_me_stats.py): own rows
        # only, bound to the signed-in key, nothing fleet-wide.
        ("GET", "/api/me/stats/speed"),
        ("GET", "/api/me/stats/tokens"),
        ("GET", "/api/me/stats/cache"),
        ("GET", "/api/me/stats/requests"),
        ("GET", "/api/me/requests/{request_id}/capture"),
        # The key holder's live Prompt Lens stream: the ticket mint (G7). The
        # stream itself is ticket-only, see KEY_STREAM_ROUTES.
        ("POST", "/api/me/prompt-lens/ticket"),
        # One whole section of an own request (G9), from memory or the key's
        # kept captures.
        ("GET", "/api/me/prompt-lens/requests/{req_id}/section/{kind}"),
        # The key's own kept captures (keep_captures, an admin's switch).
        ("GET", "/api/me/prompt-lens/kept"),
        ("GET", "/api/me/prompt-lens/kept/{req_id}"),
        # The findings on one of the key's own requests (app/lens/routes_ui.py),
        # own lens only, nothing fleet-wide.
        ("GET", "/api/me/prompt-lens/requests/{req_id}/findings"),
        # The key's own scored sessions and one scorecard (app/lens/routes_ui.py):
        # own lens only, never a fleet figure (D-4).
        ("GET", "/api/me/prompt-lens/sessions"),
        ("GET", "/api/me/prompt-lens/sessions/{ref}/scorecard"),
        # One session's downloadable report (HTML or JSON), own sessions only.
        ("GET", "/api/me/prompt-lens/sessions/{ref}/report"),
        # The key's own trends, prompt versions, version comparison and won't-fix
        # marks (app/lens/routes_ui.py): the key is the sign-in's, a ``key=`` is
        # refused, nothing fleet-wide (D-4).
        ("GET", "/api/me/prompt-lens/trends"),
        ("GET", "/api/me/prompt-lens/versions"),
        ("GET", "/api/me/prompt-lens/compare"),
        ("GET", "/api/me/prompt-lens/wontfix"),
        ("PUT", "/api/me/prompt-lens/wontfix/{rule}"),
        ("DELETE", "/api/me/prompt-lens/wontfix/{rule}"),
    }
    | {
        # Chat (app/chat2/identity.py): a key holder's own chats, on their own key. An admin
        # session or admin token opens these too (its own chats, on the playground key).
        ("GET", "/api/chat2/_whoami"),
        ("POST", "/api/chat2/chats"),
        ("GET", "/api/chat2/chats"),
        ("GET", "/api/chat2/chats/{chat_id}"),
        ("PATCH", "/api/chat2/chats/{chat_id}"),
        ("DELETE", "/api/chat2/chats/{chat_id}"),
        ("DELETE", "/api/chat2/chats"),
        ("POST", "/api/chat2/chats/{chat_id}/fork"),
        ("GET", "/api/chat2/defaults"),
        ("PUT", "/api/chat2/defaults"),
        ("GET", "/api/chat2/models"),
        ("GET", "/api/chat2/budget"),
        ("POST", "/api/chat2/chats/{chat_id}/turns"),
        ("POST", "/api/chat2/chats/{chat_id}/turn/abort"),
        ("GET", "/api/chat2/chats/{chat_id}/turn/live"),
        ("POST", "/api/chat2/attachments"),
        ("DELETE", "/api/chat2/attachments/{attachment_id}"),
    }
)

#: The key holder's ticket streams (ruling G-F2): a single-use ticket minted by
#: the key's sign-in (``POST /api/me/prompt-lens/ticket``) and nothing else --
#: ``require_key_ticket``. A header credential is refused: a forest sign-in or
#: an inference key 401, an admin session or admin token 403 (the admin
#: watches every key on /api/admin/prompt-lens/stream).
KEY_STREAM_ROUTES: frozenset[tuple[str, str]] = frozenset({("GET", "/api/me/prompt-lens/stream")})

#: Routes ONLY a key holder's sign-in opens: the key's own area. An admin session or admin token
#: gets 403 there (the admin manages keys under /api/tokens).
KEY_HOLDER_ROUTES: frozenset[tuple[str, str]] = frozenset(
    r for r in FOREST_ROUTES if r[1].startswith("/api/me/")
)

#: Session-only (decision 3): an admin token gets 403 `session_only`. It must
#: not sign a session out, mint SSE tickets, or issue, refresh, revoke or read
#: the audit of admin tokens -- so a leaked one cannot copy, extend or hide
#: itself.
SESSION_ONLY_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("POST", "/api/auth/logout"),
        ("POST", "/api/auth/sse-ticket"),
        ("GET", "/api/admin-tokens"),
        ("POST", "/api/admin-tokens"),
        ("POST", "/api/admin-tokens/{token_id}/rotate"),
        ("DELETE", "/api/admin-tokens/{token_id}"),
        ("GET", "/api/admin-tokens/{token_id}/audit"),
    }
)

#: Session-only by prefix: EVERY route at or under one of these paths is
#: session-only, whether or not it is listed above -- so a new admin-token
#: management route cannot land in the admin bucket by being forgotten.
SESSION_ONLY_PREFIXES: tuple[str, ...] = ("/api/admin-tokens",)


def is_session_only(method: str, path: str) -> bool:
    """Whether (METHOD, route.path) is session-only: listed in
    SESSION_ONLY_ROUTES, or at/under a SESSION_ONLY_PREFIXES path."""
    return (method, path) in SESSION_ONLY_ROUTES or any(
        path == prefix or path.startswith(prefix + "/") for prefix in SESSION_ONLY_PREFIXES
    )
