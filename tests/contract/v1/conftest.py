"""The /v1 data-plane fixtures (tests/contract/v1/harness.py).

``dp``: the data-plane server with the default environment. ``tuned_dp``: one with the runaway
detector enforcing, a small think budget and a short upstream idle limit. Both come from one
package-scoped ``Switcher`` (the last server stops when tests/contract/v1 ends), so at most one
server is alive at a time (two would share engine port 10000), the same way generate.py records
the server kinds in turn. Tests that use ``tuned_dp`` run after all the others, so the switch
happens once. A test uses one of the two, never both.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.contract.v1.harness import DataPlane, Switcher

TUNED = "tuned_dp"


#: Modules that read the golden tests' recordings (harness.recorded_case): each runs after
#: every other test on its server, so it finds the recordings made and plays no case twice.
READERS = frozenset(
    {
        "test_history_rows.py",
        "test_kvsig_ids.py",
        "test_lens_capture.py",
        "test_lens_kept.py",
        "test_lens_sections.py",
        "test_usage_counters.py",
    }
)


def _order(item: pytest.Item) -> tuple[bool, bool]:
    return (TUNED in getattr(item, "fixturenames", ()), item.path.name in READERS)


HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # A sub-conftest's hook sees every item of the session, so only the v1 items move, and
    # only among their own slots: the package stays where it was collected, contiguous.
    # Stable: the tuned tests run after every other v1 test, and in each server's group the
    # readers of recordings come last; otherwise every test keeps its order.
    slots = [i for i, item in enumerate(items) if HERE in Path(item.path).resolve().parents]
    for i, item in zip(slots, sorted((items[i] for i in slots), key=_order), strict=True):
        items[i] = item


@pytest.fixture(scope="package")
def dataplanes(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Switcher]:
    switcher = Switcher(tmp_path_factory)
    try:
        yield switcher
    finally:
        switcher.close()


@pytest.fixture
def dp(request: pytest.FixtureRequest, dataplanes: Switcher) -> DataPlane:
    if TUNED in request.fixturenames:
        pytest.fail("a test uses dp or tuned_dp, not both: one server runs at a time")
    return dataplanes.get("main")


@pytest.fixture
def tuned_dp(dataplanes: Switcher) -> DataPlane:
    return dataplanes.get("tuned")
