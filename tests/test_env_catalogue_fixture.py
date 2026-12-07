"""The frontend checks that every catalogue entry has a home in the Settings menu
(frontend/tests/component/settings-catalogue.test.tsx). It reads this list, so it must match
``app/settings/env_catalog.py``. Regenerate with ``LMW_UPDATE_FIXTURES=1 pytest <this file>``."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.settings import env_catalog as ec

FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "frontend"
    / "tests"
    / "fixtures"
    / "env-catalogue.json"
)


def _current() -> list[dict[str, object]]:
    return [
        {
            "name": s.name,
            "group": s.group,
            "editable": s.editable,
            "managed_by": s.managed_by or None,
            "secret": s.secret,
        }
        for s in ec.CATALOGUE
    ]


def test_frontend_catalogue_fixture_is_current() -> None:
    text = json.dumps(_current(), indent=2) + "\n"
    if os.environ.get("LMW_UPDATE_FIXTURES") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(text)
    assert FIXTURE.read_text() == text, (
        "frontend/tests/fixtures/env-catalogue.json is stale; "
        "run LMW_UPDATE_FIXTURES=1 pytest tests/test_env_catalogue_fixture.py"
    )
