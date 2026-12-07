# ruff: noqa: F811  (the shared fixtures are imported, then used as arguments)
"""``stats.lookups``: what lookups asked for and found, by tier (feeds the metrics endpoint)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.lmw_kv.test_store import _cfg, _chain, _open, _save, opened  # noqa: F401


def test_lookups_count_what_was_asked_and_found_by_tier(tmp_path: Path, opened: list[Any]) -> None:
    s, ns, c = _open(opened, _cfg(tmp_path, nvme=False))
    chain = _chain(["a", "b", "c"])
    for key, parent in chain:
        assert _save(s, c, ns, key, parent)
    keys = [k for k, _ in chain]
    assert s.stats()["lookups"] == dict.fromkeys(
        ("queries", "queries_hit", "blocks_asked", "blocks_ram", "blocks_nvme", "blocks_untiered"),
        0,
    )
    assert s.lookup_tiers(ns, keys)[0] == 3  # three in RAM
    assert s.lookup_tiers(ns, [b"\x01" * 32])[0] == 0  # a miss
    assert s.lookup(ns, keys[:2]) == 2  # the plain lookup does not tell the tiers apart
    got = s.stats()["lookups"]
    assert got == {
        "queries": 3, "queries_hit": 2, "blocks_asked": 6, "blocks_ram": 3, "blocks_nvme": 0,
        "blocks_untiered": 2,
    }  # fmt: skip
