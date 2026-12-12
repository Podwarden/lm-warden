"""Prompt Lens kept captures: a key with ``keep_captures`` on keeps its finished requests on disk.

At ``request_end`` the section store hands the request's record to
``KeptCaptures.offer`` (``app/proxy/prompt_lens_kept.py``), whose background writer inserts one
``prompt_lens_kept`` row while the key still has the generation the request started under. The
row stores the events as the admin sees them; the holder's reads strip them with
``for_key_holder``. Today the text is kept on disk.

``lens_chat_json`` runs on a ``keep_captures`` key. After its row lands (polled in the
database, ``harness.wait_kept_rows``), the recording holds the holder's
``GET /api/me/prompt-lens/kept`` and ``kept/{req_id}`` (``kept.json``), the admin's
``GET /api/admin/prompt-lens/kept/{req_id}`` (``kept_admin.json``) and the key's row count.
"""

from __future__ import annotations

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import case_names, compare, load_case
from tests.contract.v1.harness import DataPlane, recorded_case
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

CASES = [c for c in case_names("lens_") if load_case(c).key.get("keep_captures")]


def test_the_json_case_keeps_captures() -> None:
    assert CASES == ["lens_chat_json"], CASES


@pytest.mark.parametrize("case", CASES)
def test_kept_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    files = normalise(recorded_case(dp, case), spec)
    diffs = compare(case, files, only={"kept.json", "kept_admin.json"})
    assert diffs == [], "\n".join(diffs)


@pytest.mark.parametrize("case", CASES)
def test_kept_lists_the_request_once(dp: DataPlane, case: str) -> None:
    """The holder's list names the request once, both captures hold its three events, and the
    key has one row. The row count is read right after ``wait_kept_rows`` saw at least one
    row: a second row written later than that read would be missed (the case makes one
    request, so the writer has one record to write)."""
    rec = recorded_case(dp, case)
    assert rec.kept is not None and rec.kept_admin is not None
    starts = [
        line["event"]
        for line in rec.lens
        if line["view"] == "holder" and line["event"].get("type") == "request_start"
    ]
    assert len(starts) == 1, starts
    lens_id, request_id = starts[0]["req_id"], starts[0]["request_id"]
    listed = rec.kept["list"]
    assert listed["status"] == 200, listed
    assert [(k["req_id"], k["request_id"]) for k in listed["body"]["kept"]] == [
        (lens_id, request_id)
    ]
    assert "token_id" not in listed["body"]["kept"][0]
    for name, reply in (("holder", rec.kept["capture"]), ("admin", rec.kept_admin)):
        assert reply["status"] == 200, (name, reply)
        assert reply["body"]["req_id"] == lens_id, (name, reply)
        types = [e.get("type") for e in reply["body"]["events"]]
        assert types == ["request_start", "kvsig", "request_end"], (name, types)
    # The admin's copy names the key and keeps what the holder's view drops.
    assert rec.kept_admin["body"]["token_id"] == rec.key_id
    admin_start = rec.kept_admin["body"]["events"][0]
    holder_start = rec.kept["capture"]["body"]["events"][0]
    assert {"client_ip", "token_label", "seq"} <= set(admin_start), sorted(admin_start)
    assert not {"client_ip", "token_label", "seq"} & set(holder_start), sorted(holder_start)
    assert rec.kept_rows == 1, f"the key has {rec.kept_rows} prompt_lens_kept rows, want 1"
