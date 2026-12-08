"""Who owns a chat: an admin user, or a key holder signed in with their API key.

A key holder's chats belong to a hidden ``users`` row named ``key:<family id>``: the key's
``kv_tenant_id``, which rotation copies and nothing changes, so chats follow the key through
rotations, and deleting an older key of the family leaves them where they are. That row
has a random password nobody knows and the login refuses its name, so it can never sign
in; it exists only so every chat table, file path and signed link keyed by ``users.id``
works for a key holder unchanged. A key holder's turns run on their own key
(``chat_token_id``), with its limits, models and usage. When the family's last key is
deleted, ``purge_key_owner`` deletes its chats, attachments and the row.
"""

import asyncio
import secrets
import shutil
from pathlib import Path
from typing import Any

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


def _unusable_hash() -> str:
    return bcrypt.hashpw(secrets.token_bytes(32).hex().encode(), bcrypt.gensalt()).decode()


async def key_owner_id(db_path: Path, token_id: str) -> int:
    """The chat owner row of a key's family, created on first use."""
    async with open_db(db_path) as db:
        key = await TokenRepo(db).get(token_id)
        if key is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unknown key")
        users = UserRepo(db)
        family = key.kv_tenant_id or key.id
        name = f"{KEY_OWNER_PREFIX}{family}"
        owner = await users.get_by_username(name)
        if owner is not None:
            return owner.id
        if await _adopt_legacy_owner(db, family, name):
            owner = await users.get_by_username(name)
            if owner is not None:
                return owner.id
        return await users.ensure(name, await asyncio.to_thread(_unusable_hash))


async def _adopt_legacy_owner(db: Any, family: str, name: str) -> bool:
    """v2026.12.07.1 named the owner row after the first key of the rotation chain still
    present, which is a key of the family but not always its family id (the chain's first key
    may have been deleted). Rename such a row to the family's name, so its chats stay with
    the key. True when a row was renamed."""
    cur = await db.execute(
        "UPDATE users SET username = ? WHERE id = (SELECT u.id FROM users u JOIN api_tokens t "
        "ON u.username = ? || t.id WHERE t.kv_tenant_id = ? ORDER BY u.id LIMIT 1)",
        (name, KEY_OWNER_PREFIX, family),
    )
    await db.commit()
    return bool(cur.rowcount)


async def current_user_id(request: Request, viewer: ForestViewer = Depends(forest_viewer)) -> int:
    """The chat owner of this request: the admin's ``users.id``, or the key holder's."""
    settings = request.app.state.settings
    if viewer.token_id is not None:
        request.state.chat_token_id = viewer.token_id
        # Revoking, rotating or pausing the key, or its sign-out, ends the turn's stream to the
        # browser. Revoking, rotating or pausing it also cancels the turn itself
        # (``LiveTurns.cancel_key``); a sign-out leaves it running, as a closed tab does.
        request.state.stream_key = key_stream_key(viewer.token_id)
        return await key_owner_id(settings.db_path, viewer.token_id)
    sub = getattr(request.state, "jwt_subject", None)
    async with open_db(settings.db_path) as db:
        row = await UserRepo(db).get_by_username(sub) if isinstance(sub, str) else None
    if row is None or is_key_owner(row.username):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "unknown subject")
    return row.id


#: How long a purge waits for the family's cancelled turns to write their aborted tails.
PURGE_TURN_WAIT_S = 10.0


async def purge_key_owner(
    settings: Any, family_id: str, *, live: Any = None, locks: Any = None
) -> int | None:
    """Delete a key family's chats, attachments (rows and files), chat defaults and owner row,
    once no key of the family is left (``delete_token``, and the collector for a row a racing
    sign-in made again). Returns the owner's ``users.id``, or None when there is none. Usage
    ledger rows stay: they are the record of what was spent.

    A turn still running in one of its chats is cancelled (``live``), and the purge waits,
    up to ``PURGE_TURN_WAIT_S``, until its chat's turn lock is free (``locks``): the lock is
    released only once the turn's aborted tail is written, so nothing writes into a chat
    after it is deleted."""
    async with open_db(settings.db_path) as db:
        owner = await UserRepo(db).get_by_username(f"{KEY_OWNER_PREFIX}{family_id}")
    if owner is None:
        return None
    deadline = asyncio.get_running_loop().time() + PURGE_TURN_WAIT_S
    while True:
        async with open_db(settings.db_path) as db:
            cur = await db.execute("SELECT id FROM chats WHERE user_id = ?", (owner.id,))
            chat_ids = {r[0] for r in await cur.fetchall()}
        if live is not None:
            live.cancel_chats(chat_ids)
        busy = locks is not None and any(locks.held(c) for c in chat_ids)
        if not busy or asyncio.get_running_loop().time() >= deadline:
            break
        await asyncio.sleep(0.05)
    async with open_db(settings.db_path) as db:
        try:
            await db.execute("BEGIN IMMEDIATE")
            await db.execute("DELETE FROM attachments WHERE user_id = ?", (owner.id,))
            await db.execute("DELETE FROM chats WHERE user_id = ?", (owner.id,))
            await db.execute("DELETE FROM user_chat_defaults WHERE user_id = ?", (owner.id,))
            await db.execute("DELETE FROM users WHERE id = ?", (owner.id,))
            await db.commit()
        except Exception:
            await db.rollback()
            raise
    # The files; the collector (app/chat2/gc.py) removes any this misses.
    await asyncio.to_thread(
        shutil.rmtree, settings.data_dir / "chat2" / str(int(owner.id)), ignore_errors=True
    )
    return owner.id


async def orphan_key_families(db: Any) -> list[str]:
    """Families with an owner row but no key left: a sign-in that raced the last key's
    delete can make the row again after the purge."""
    n = len(KEY_OWNER_PREFIX) + 1
    cur = await db.execute(
        "SELECT substr(username, ?) FROM users WHERE username LIKE ? "
        "AND substr(username, ?) NOT IN (SELECT kv_tenant_id FROM api_tokens) "
        # a v2026.12.07.1 row named after a key still present: adopted on its next sign-in
        "AND substr(username, ?) NOT IN (SELECT id FROM api_tokens)",
        (n, f"{KEY_OWNER_PREFIX}%", n, n),
    )
    return [r[0] for r in await cur.fetchall()]
