"""The connector tells the store where a warm-marked session's prefix ends (protocol minor 9)."""

from __future__ import annotations

import time
from typing import Any

from lmw_kv import connector_logic as cl
from lmw_kv.scopes import session_tag
from tests.unit.lmw_kv.test_window_chunks import (
    BS,
    CFG,
    GROUPS,
    IDS,
    MODEL_ID,
    SECRET,
    TENANT,
    Client,
    _prompt,
)


class NoteClient(Client):
    def __init__(self) -> None:
        super().__init__()
        self.notes: list[tuple[Any, ...]] = []
        self.note_ok = True

    def note_session(self, *args: Any) -> bool | None:
        self.notes.append(args)
        return True if self.note_ok else None


def _sched(fc: Client) -> cl.SchedulerLogic:
    return cl.SchedulerLogic(fc, SECRET, CFG, MODEL_ID, GROUPS, IDS, BS)


def _wait(fc: NoteClient, n: int = 1) -> None:
    end = time.monotonic() + 5
    while len(fc.notes) < n and time.monotonic() < end:
        time.sleep(0.01)


def _run(s: cl.SchedulerLogic, rid: str, params: dict[str, Any], blocks: int = 100) -> list[bytes]:
    toks = _prompt(blocks * BS, blocks * BS, 1)
    s.match(rid, toks, params, 0)
    req = s._reqs[rid]
    req.saved_upto = blocks
    keys = list(req.keys)
    s.finished(rid)
    return keys


def test_a_warm_marked_session_is_noted_with_a_few_keys_ending_at_the_prefix() -> None:
    fc = NoteClient()
    keys = _run(_sched(fc), "r", {"lmw_tenant": TENANT.hex(), "lmw_warm": "sess-1234"})
    _wait(fc)
    tag, tenant, ns, tips = fc.notes[0]
    assert tag == session_tag(TENANT, "sess-1234") and tenant == TENANT and ns == IDS[0]
    assert tips == [keys[99 - 32 * i] for i in (3, 2, 1, 0)]  # the deepest last
    assert len(tips) <= cl.SESSION_TIPS


def test_a_request_not_marked_warm_notes_nothing() -> None:
    fc = NoteClient()
    _run(_sched(fc), "r", {"lmw_tenant": TENANT.hex(), "lmw_session": "sess-1234"})
    _run(_sched(fc), "q", {"lmw_tenant": TENANT.hex(), "lmw_warm": ""})  # no session ref
    _run(_sched(fc), "p", {"lmw_tenant": TENANT.hex(), "lmw_warm": True})  # not a ref
    time.sleep(0.1)
    assert fc.notes == []


def test_an_older_daemon_pauses_the_notes() -> None:
    fc = NoteClient()
    fc.note_ok = False
    s = _sched(fc)
    p = {"lmw_tenant": TENANT.hex(), "lmw_warm": "sess-1234"}
    _run(s, "a", p)
    _wait(fc)
    time.sleep(0.05)
    _run(s, "b", p)
    time.sleep(0.1)
    assert len(fc.notes) == 1
