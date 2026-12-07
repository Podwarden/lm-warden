"""Lens tests seed ``request_history`` with rows dated 2023 (``seed.T0``).

The app's lifespan starts the stats pruner (app/runtime/stats_pruner.py), whose first real
prune runs at boot on its own task, concurrently with whatever the test does next. Under the
default 30-day retention it treats the seeds as expired: when that prune landed after a fixture
had seeded, it deleted some or all of the requests, and the test saw a 404, an empty session
list or a short score count (an intermittent CI failure, worst under xdist on a busy runner).

Retention is the product's own knob for this, so set it to cover the seeds: the pruner still
runs, and a late prune is a no-op on them
(test_routes_ui.py::test_the_boot_prune_keeps_the_seeded_sessions).
"""

from __future__ import annotations

from pathlib import Path

import pytest

#: Covers seed.T0 (2023-11-14) for as long as this suite will plausibly live.
SEED_RETENTION_DAYS = 100 * 365


@pytest.fixture
def tmp_data_dir(tmp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Overrides tests/conftest.py's: ``client`` builds the app from the environment, so this
    # must be set before it, which depending on tmp_data_dir guarantees.
    monkeypatch.setenv("VW_REQUEST_HISTORY_RETENTION_DAYS", str(SEED_RETENTION_DAYS))
    return tmp_data_dir
