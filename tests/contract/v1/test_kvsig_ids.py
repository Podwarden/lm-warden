"""kvsig ids, pinned against today's Python.

kvsig ids are HMACs under the network key in ``<data dir>/kvsig_network_key`` (``v1:<hex>``;
``app/kvsig_layer/keys.py:90-92,125-160``), which the harness seeds with a fixed value, so the
ids themselves are stable and every case's ``kvsig.json`` pins them with the chat body Python
sent the engine (S2-7's ``lmw/tests/kvsig_golden.rs`` recomputes them from it). The lineage step
(``routes.py:2987-3051``, ``lineage.py``) links a turn to the one it continues.

The values keyed by the server's cookie secret (``kvsig_sess_ref``, ``kvsig_toolset``, the
tool hashes, the fallback ``kvsig_session``) change per server, and the normaliser masks them
in every golden. ``test_cookie_keyed_values_recompute`` recomputes two of them from the
secret, so their derivation is pinned and not just their shape.

The recordings are the golden tests' own (``harness.recorded_case``, see test_history_rows.py).
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any

import pytest

from tests.contract.conftest import needs_lmw
from tests.contract.v1.goldens import DATAPLANE, case_names, compare, load_case
from tests.contract.v1.harness import (
    NETWORK_KEY_FILE,
    NETWORK_KEY_HEX,
    DataPlane,
    cases_on,
    recorded_case,
)
from tests.contract.v1.normalise import normalise

pytestmark = [pytest.mark.contract, needs_lmw]

TWO_TURNS = "kvsig_two_turns"
#: app/kvsig_layer/keys.py:42 KEY_EPOCH: every id starts with the byte 0x02.
EPOCH_HEX = "02"


def _golden_kvsig(case: str) -> dict[str, Any] | None:
    path = DATAPLANE / case / "kvsig.json"
    if not path.exists():
        return None
    out: dict[str, Any] = json.loads(path.read_text("utf-8"))
    return out


def _check(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    files = normalise(recorded_case(dp, case, load_models=True), spec)
    want = _golden_kvsig(case)
    got = json.loads(files["kvsig.json"]) if "kvsig.json" in files else None
    if want is None or got is None:
        assert want == got, f"{case}: kvsig.json golden {want is not None}, now {got is not None}"
        return
    assert got["network_key_hex"] == want["network_key_hex"]
    assert len(got["steps"]) == len(want["steps"]), (got["steps"], want["steps"])
    diffs: list[str] = []
    for w, g in zip(want["steps"], got["steps"], strict=True):
        if w["engine_bodies"] != g["engine_bodies"]:
            diffs.append(f"step {w['step']}: engine bodies {g['engine_bodies']}")
        wc, gc = w["columns"] or {}, g["columns"] or {}
        if (w["columns"] is None) != (g["columns"] is None):
            diffs.append(f"step {w['step']}: columns golden {w['columns']}, now {g['columns']}")
        for col in sorted(set(wc) | set(gc)):
            if wc.get(col, "<absent>") != gc.get(col, "<absent>"):
                diffs.append(
                    f"step {w['step']}: {col}: golden {wc.get(col, '<absent>')!r}, "
                    f"now {gc.get(col, '<absent>')!r}"
                )
    assert diffs == [], f"{case}:\n" + "\n".join(diffs)


@pytest.mark.parametrize("case", case_names("kvsig_"))
def test_golden(dp: DataPlane, case: str) -> None:
    spec = load_case(case)
    assert spec.server == "main" and not spec.models, f"{case}: main server, no extra models"
    diffs = compare(case, normalise(recorded_case(dp, case), spec))
    assert diffs == [], "\n".join(diffs)


@pytest.mark.parametrize("case", cases_on("main"))
def test_kvsig_golden(dp: DataPlane, case: str) -> None:
    _check(dp, case)


@pytest.mark.parametrize("case", cases_on("tuned"))
def test_kvsig_golden_tuned(tuned_dp: DataPlane, case: str) -> None:
    _check(tuned_dp, case)


def test_two_turns_link(dp: DataPlane) -> None:
    """Turn 2 carries turn 1's prompt and reply on the same key: it continues turn 1's node."""
    rec = recorded_case(dp, TWO_TURNS)
    assert [s.status for s in rec.steps] == [200, 200], [(s.status, s.body) for s in rec.steps]
    first, second = rec.history
    assert first["kvsig_edge"] == "new", first["kvsig_edge"]
    assert first["kvsig_node"], first
    assert second["kvsig_edge"] == "continue", second["kvsig_edge"]
    assert second["kvsig_parent_node"] == first["kvsig_node"], (second, first)
    assert second["kvsig_parent_req"] == first["id"], (second["kvsig_parent_req"], first["id"])
    assert second["kvsig_session"] == first["kvsig_session"], (second, first)
    assert second["kvsig_node"] != first["kvsig_node"]


def test_ids_carry_epoch_2() -> None:
    """Every recorded ``kvsig_head`` starts with the key epoch byte."""
    heads = []
    for case in case_names():
        golden = _golden_kvsig(case)
        for step in (golden or {}).get("steps", []):
            head = (step["columns"] or {}).get("kvsig_head")
            if head is not None:
                heads.append((case, head))
    assert heads, "no kvsig_head in any golden"
    bad = [(c, h) for c, h in heads if not h.startswith(EPOCH_HEX)]
    assert bad == [], bad


def test_network_key_is_the_seeded_one(dp: DataPlane) -> None:
    """The server read the seeded key and left it as it was (an existing key is never
    rewritten, keys.py:125-160)."""
    assert dp.es.server.data_dir is not None
    text = (dp.es.server.data_dir / NETWORK_KEY_FILE).read_text()
    assert text.strip() == f"v1:{NETWORK_KEY_HEX}", text


def _hkey(secret: str, raw: str, n: int) -> str:
    """app/proxy/forest_fields.py:64-75 ``hkey``, restated: an HMAC-SHA256 hex prefix."""
    return hmac.new(secret.encode(), raw.encode(), hashlib.sha256).hexdigest()[:n]


def test_cookie_keyed_values_recompute(dp: DataPlane) -> None:
    """Two of the cookie-keyed values the goldens mask, recomputed from the server's secret:
    ``kvsig_sess_ref`` = ``hkey(secret, "<key id>|<kvsig_session>", 32)``
    (``app/sessions/refs.py:28-32``, called at ``routes.py:3041-3044``), and a tool name's hash
    in ``tools_out`` = ``hkey(secret, name, 8)`` (a stream's: ``ToolsOutAccumulator.result``,
    ``forest_fields.py:243-247``)."""
    secret = dp.es.server.cookie_secret
    assert secret, "the server's cookie secret is unknown"
    rec = recorded_case(dp, "chat_stream_reasoning_tools")
    (row,) = rec.history
    assert row["kvsig_session"], row
    assert row["kvsig_sess_ref"] == _hkey(secret, f"{rec.key_id}|{row['kvsig_session']}", 32), row[
        "kvsig_sess_ref"
    ]
    tools_out = json.loads(row["tools_out"])
    assert [t[:2] for t in tools_out] == [["other", _hkey(secret, "get_weather", 8)]], tools_out
