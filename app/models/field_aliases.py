"""Setting names that were renamed: the old name stays accepted for one release."""

from __future__ import annotations

from typing import Any

#: old name -> new name (the unified cache settings, migration 0070)
RENAMED_FIELDS: dict[str, str] = {
    "slot_disk_tier": "cache_tier",
    "slot_disk_min_tokens": "cache_min_tokens",
    "slot_disk_max_gb": "cache_max_gb",
}


def translate_renamed(body: dict[str, Any]) -> dict[str, Any]:
    """``body`` with each old name turned into its new one (the new name wins when both are set)."""
    out = dict(body)
    for old, new in RENAMED_FIELDS.items():
        if old in out:
            val = out.pop(old)
            out.setdefault(new, val)
    return out
