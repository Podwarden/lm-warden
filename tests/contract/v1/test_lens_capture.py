"""Prompt Lens capture of a /v1 request, in the key holder's and the admin's live streams.

A request publishes ``request_start`` (``app/proxy/routes.py:2203``), ``kvsig`` (``3068``), a
``delta`` per text or tool-call fragment (``530-600``, ``3752-3777``), live-only ``progress``
(``698-750``) and exactly one ``request_end`` (``618-689``, ``753-830``; ruling G-F1) into the
in-memory hub (``app/proxy/prompt_lens.py``). Each ``lens_`` case is played with both views
open (``harness.LensReader``): the holder's ``GET /api/me/prompt-lens/stream``
(``app/tokens/routes_me_prompt_lens.py:162-207``: ``for_key_holder``, frames numbered per
connection) and the admin's ``GET /api/admin/prompt-lens/stream?token_ids=<key>``
(``app/proxy/routes_prompt_lens.py:300-329``: ``admin_view``, the hub's global seq).

``lens.jsonl`` pins both views. The holder view is checked against the admin view through
``prompt_lens_scope.for_key_holder``'s rules (``app/proxy/prompt_lens_scope.py:37-116``),
restated here rather than imported: the port must reproduce them, not call them.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case, recorded_names
from tests.contract.v1.harness import DataPlane, Recorded, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

CASES = case_names("lens_")
#: The files test_lens_sections.py and test_lens_kept.py compare.
READ_FILES = frozenset({"sections.json", "kept.json", "kept_admin.json"})

#: prompt_lens_scope._DROP, restated: dropped from every event a key holder receives.
HOLDER_DROP = frozenset(
    {
        "client_ip",
        "token_label",
        "reusable_any",
        "cached_tokens",
        "cache",
        "reusable_tokens",
        "reusable_tokens_fleet",
        "cache_outcome",
        "divergence_cause",
        "other_key_label",
        "seq",
        "parts_key",
    }
)
#: prompt_lens_scope._ADMIN_ONLY_CAUSES: a kvsig ``lens.cause`` the holder reads as null.
ADMIN_ONLY_CAUSES = frozenset({"misrouted"})
#: Frames only the admin stream sends (prompt_lens_stream.py: ``ring_meta``).
ADMIN_ONLY_TYPES = frozenset({"ring"})


def _view(rec: Recorded, view: str) -> list[dict[str, Any]]:
    return [line["event"] for line in rec.lens if line["view"] == view]


def _as_holder(event: dict[str, Any]) -> dict[str, Any]:
    """An admin event through the restated holder rules (no ``other`` part reaches a fresh
    key: no other key shares its prompt, so ``parts`` passes as it is)."""
    out = {k: v for k, v in event.items() if k not in HOLDER_DROP}
    lens = out.get("lens")
    if out.get("type") == "kvsig" and isinstance(lens, dict):
        if lens.get("cause") in ADMIN_ONLY_CAUSES:
            out["lens"] = {**lens, "cause": None}
    return out


@pytest.mark.parametrize("case", CASES)
def test_lens_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.lens, f'{case} is a lens_ case without "lens": true'
    assert spec.server == "main", f"{case} names server {spec.server!r}; this test runs on main"
    files = normalise(recorded_case(dp, case), spec)
    diffs = compare(case, files, only=(set(files) | set(recorded_names(case))) - READ_FILES)
    assert diffs == [], "\n".join(diffs)


@pytest.mark.parametrize("case", CASES)
def test_holder_view_drops_other_key_fields(dp: DataPlane, case: str) -> None:
    rec = recorded_case(dp, case)
    holder = _view(rec, "holder")
    assert holder, f"{case}: the holder stream received nothing"
    for e in holder:
        leaked = sorted({"client_ip", "token_label", "reusable_any", "parts_key"} & set(e))
        assert not leaked, f"{case}: holder {e.get('type')} carries {leaked}"
        assert e.get("type") not in ADMIN_ONLY_TYPES, f"{case}: holder got a {e['type']} frame"
    # The holder's seq numbers its own connection's frames from 1 (prompt_lens_stream.py,
    # review M1), progress frames included: never the hub's global count.
    assert [e.get("seq") for e in holder] == list(
        range(1, len(holder) + 1)
    ), f"{case}: holder seqs {[e.get('seq') for e in holder]}"


@pytest.mark.parametrize("case", CASES)
def test_holder_is_admin_through_scope_rules(dp: DataPlane, case: str) -> None:
    """Both streams get the same events in the same order (one fan-out per publish), and the
    holder's differ from the admin's only by ``for_key_holder``'s rules: the dropped keys and
    the admin-only cause. Not checked: the kvsig ``parts_key`` substitution and the ``other``
    backstop merge (``app/proxy/prompt_lens_scope.py:104-111``). The admin view strips
    ``parts_key`` (``admin_view``), so the holder's parts cannot be derived from the admin's
    events; with a fresh key and unique content no part is ``other``, and ``parts`` pass
    unchanged."""
    rec = recorded_case(dp, case)
    admin = [e for e in _view(rec, "admin") if e.get("type") not in ADMIN_ONLY_TYPES]
    holder = _view(rec, "holder")
    assert [e.get("type") for e in holder] == [e.get("type") for e in admin], case
    for i, (h, a) in enumerate(zip(holder, admin, strict=True)):
        want = _as_holder(a)
        got = {k: v for k, v in h.items() if k != "seq"}
        assert got == want, f"{case}: event {i} ({a.get('type')}): holder {got} != rules {want}"
    # The admin events carry the hub's seq, increasing.
    seqs = [e["seq"] for e in admin]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs), f"{case}: admin seqs {seqs}"


@pytest.mark.parametrize("case", CASES)
def test_every_start_has_one_end(dp: DataPlane, case: str) -> None:
    """G-F1: exactly one ``request_end`` per ``request_start`` in each view, also when the
    engine drops the connection mid-stream (``lens_chat_engine_dies``: an ``abort`` after two
    frames ends as ``error``). The events are those received by the time the case's history
    rows were read and every request_end had arrived (``harness._record_lens``); an end
    published after that read would be missed. That bound is enough for today's Python:
    one ``_GmEnd`` is built per request (``app/proxy/routes.py:2232``), and the only call of
    ``_gm_end`` (``routes.py:805``) is inside ``_GmEnd.end``, which ``self.done`` guards
    (``routes.py:795-797``), so every later path (the settle callback, the outer ``finally``)
    is a no-op."""
    rec = recorded_case(dp, case)
    for view in ("holder", "admin"):
        events = _view(rec, view)
        starts = Counter(e["req_id"] for e in events if e.get("type") == "request_start")
        ends = Counter(e["req_id"] for e in events if e.get("type") == "request_end")
        assert starts, f"{case}: no {view} request_start"
        assert set(starts.values()) == {1}, f"{case}: {view} starts {dict(starts)}"
        assert ends == starts, f"{case}: {view} starts {dict(starts)}, ends {dict(ends)}"
        # The end is the last kept event of its request (no delta after it).
        last = {
            e["req_id"]: e.get("type")
            for e in events
            if "req_id" in e and e.get("type") != "progress"
        }
        assert set(last.values()) == {"request_end"}, f"{case}: {view} last events {last}"


def test_engine_dies_ends_as_error(dp: DataPlane) -> None:
    rec = recorded_case(dp, "lens_chat_engine_dies")
    for view in ("holder", "admin"):
        ends = [e for e in _view(rec, view) if e.get("type") == "request_end"]
        assert [e["finish_reason"] for e in ends] == ["error"], (view, ends)
        deltas = [e.get("text") for e in _view(rec, view) if e.get("type") == "delta"]
        assert deltas == ["half"], (view, deltas)
