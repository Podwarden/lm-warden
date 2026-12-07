"""Who owns a chat: an admin user, or a key holder signed in with their API key.

A key holder's chats belong to a hidden ``users`` row named ``key:<first key id>``: the
first key of the rotation lineage, so chats follow the key through rotations. That row
has a random password nobody knows and the login refuses its name, so it can never sign
in; it exists only so every chat table, file path and signed link keyed by ``users.id``
works for a key holder unchanged. A key holder's turns run on their own key
(``chat_token_id``), with its limits, models and usage.
"""

import asyncio
import secrets
from pathlib import Path

import bcrypt
from fastapi import Depends, HTTPException, Request, status

from app.auth.deps import key_stream_key
from app.db.database import open_db
from app.db.repos.tokens import TokenRepo
from app.db.repos.users import UserRepo
from app.stats.routes_forest import ForestViewer, forest_viewer

#: The name prefix of a key holder's chat owner row (``users.username``).
KEY_OWNER_PREFIX = "key:"


def is_key_owner(username: str) -> bool:
    return username.startswith(KEY_OWNER_PREFIX)


def chat_token_id(request: Request) -> str | None:
    """The key a key holder's chat runs on; None for an admin (the playground key)."""
    return getattr(request.state, "chat_token_id", None)


async def _lineage_root(repo: TokenRepo, token_id: str) -> str:
    seen = {token_id}
    row = await repo.get(token_id)
    while row is not None and row.rotated_from and row.rotated_from not in seen:
        seen.add(row.rotated_from)
        prev = await repo.get(row.rotated_from)
        if prev is None:
            return row.rotated_from
        row = prev
    return row.id if row is not None else token_id


def _unusable_hash() -> str:
    return bcrypt.hashpw(secrets.token_bytes(32).hex().encode(), bcrypt.gensalt()).decode()


async def key_owner_id(db_path: Path, token_id: str) -> int:
    """The chat owner row of a key's lineage, created on first use."""
    async with open_db(db_path) as db:
        root = await _lineage_root(TokenRepo(db), token_id)
        users = UserRepo(db)
        name = f"{KEY_OWNER_PREFIX}{root}"
        row = await users.get_by_username(name)
        if row is not None:
            return row.id
        return await users.ensure(name, await asyncio.to_thread(_unusable_hash))


async def current_user_id(request: Request, viewer: ForestViewer = Depends(forest_viewer)) -> int:
    """The chat owner of this request: the admin's ``users.id``, or the key holder's."""
    settings = request.app.state.settings
    if viewer.token_id is not None:
        request.state.chat_token_id = viewer.token_id
        # Revoking, rotating or pausing the key, or its sign-out, ends the turn's stream to the
        # browser. The detached turn runner finishes its current request; the next is refused.
        request.state.stream_key = key_stream_key(viewer.token_id)
        return await key_owner_id(settings.db_path, viewer.token_id)
    sub = getattr(request.state, "jwt_subject", None)
    async with open_db(settings.db_path) as db:
        row = await UserRepo(db).get_by_username(sub) if isinstance(sub, str) else None
    if row is None or is_key_owner(row.username):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unknown subject")
    return row.id
