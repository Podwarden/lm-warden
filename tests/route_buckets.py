"""Which credential bucket a route belongs to (app/auth/policy.py), for tests that walk
every mounted route: the auth matrix (tests/unit/auth/test_auth_matrix.py) and the Prompt
Lens admin text inventory (tests/unit/proxy/test_prompt_lens_text_free.py)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.routing import APIRoute

from app.auth.policy import (
    KEY_HOLDER_ROUTES,
    KEY_STREAM_ROUTES,
    is_inference,
    is_lens_key,
    is_lens_mcp,
    is_session_only,
)
from app.auth.public_routes import public_routes


def endpoints(app: FastAPI) -> list[tuple[str, str, APIRoute]]:
    """(method, path, route) for every APIRoute, HEAD left out."""
    return [
        (method, route.path, route)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in sorted(route.methods - {"HEAD"})
    ]


def bucket(app: FastAPI, method: str, path: str) -> str:
    """``inference``, ``lens_key``, ``lens_mcp``, ``key_holder``, ``key_stream``,
    ``session``, ``public`` or ``admin`` (every other route)."""
    if is_inference(method, path):
        return "inference"
    if is_lens_key(method, path):
        return "lens_key"
    if is_lens_mcp(method, path):
        return "lens_mcp"
    if (method, path) in KEY_HOLDER_ROUTES:
        return "key_holder"
    if (method, path) in KEY_STREAM_ROUTES:
        return "key_stream"
    if is_session_only(method, path):
        return "session"
    if (method, path) in public_routes(app):
        return "public"
    return "admin"
