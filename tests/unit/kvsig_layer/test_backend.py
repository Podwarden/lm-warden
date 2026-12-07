"""Records which kvsig backend ran, and refuses a forced backend that did not.

``KVSIG_IMPL=python|native`` is read by kvsig itself. The whole unit suite is
backend-agnostic: run it once per backend and compare (see ``make test-unit-native``).
"""

from collections.abc import Callable

import kvsig

from tests import kvsig_backend


def test_the_requested_backend_is_a_known_one() -> None:
    assert kvsig_backend.requested() in kvsig_backend.VALID


def test_a_forced_backend_is_the_one_that_ran(
    record_property: Callable[[str, object], None],
) -> None:
    record_property("kvsig_version", kvsig.__version__)
    record_property("kvsig_backend", kvsig_backend.active())
    record_property("kvsig_impl_requested", kvsig_backend.requested())
    print(kvsig_backend.describe())
    want = kvsig_backend.requested()
    if want in ("python", "native"):
        assert kvsig_backend.active() == want, (
            f"KVSIG_IMPL={want} but kvsig reports {kvsig_backend.active()!r}: "
            "the run would not test the backend it claims to"
        )


def test_the_backend_produces_the_pinned_ids() -> None:
    """A tiny canary through kvsig's public API: whichever backend runs must agree
    with the vector set (the full set is test_vectors_pinned.py)."""
    c = kvsig.canonicalize(
        {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]},
        "openai.chat",
    )
    assert c is not None
    i = kvsig.ids(c, kvsig.TEST_KEY)
    assert i.head.startswith("00") and len(i.msgs) == 1 and i.conv is not None
