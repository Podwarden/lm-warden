"""The slot_disk_* settings were renamed cache_*; the old names stay accepted for one release."""

from __future__ import annotations

from app.models.field_aliases import translate_renamed
from app.models.schemas import ModelCreate

BASE = {"id": "m", "served_model_name": "m", "hf_repo": "o/r", "gpu_indices": [0]}


def test_old_names_are_accepted_on_create():
    m = ModelCreate(**BASE, slot_disk_tier="off", slot_disk_min_tokens=2048, slot_disk_max_gb=5)
    assert (m.cache_tier, m.cache_min_tokens, m.cache_max_gb) == ("off", 2048, 5)


def test_new_names_work():
    n = ModelCreate(**BASE, cache_tier="on", cache_min_tokens=4096, cache_max_gb=7)
    assert (n.cache_tier, n.cache_min_tokens, n.cache_max_gb) == ("on", 4096, 7)


def test_patch_bodies_are_translated_and_the_new_name_wins():
    assert translate_renamed({"slot_disk_tier": "off", "x": 1}) == {"cache_tier": "off", "x": 1}
    assert translate_renamed({"slot_disk_tier": "off", "cache_tier": "on"}) == {"cache_tier": "on"}
