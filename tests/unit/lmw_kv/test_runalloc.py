"""The sub-slot run allocator: no overlap, no leaks, best fit, whole slots kept whole."""

from __future__ import annotations

import random

import pytest

from lmw_kv.runalloc import RunAllocator


def test_a_whole_slot_request_takes_exactly_a_free_slot() -> None:
    a = RunAllocator(3, 4)
    got = [a.alloc(4) for _ in range(3)]
    assert sorted(g // 4 for g in got if g is not None) == [0, 1, 2]
    assert all(g % 4 == 0 for g in got if g is not None)
    assert a.alloc(4) is None and a.alloc(1) is None and a.units_free == 0
    a.free(got[1] or 0, 4)
    assert a.whole_free == 1 and a.alloc(4) == got[1]


def test_small_runs_share_a_slot_and_never_cross_a_slot_boundary() -> None:
    a = RunAllocator(2, 4)
    r1, r2, r3 = a.alloc(3), a.alloc(1), a.alloc(2)
    assert r1 is not None and r2 is not None and r3 is not None
    assert r1 // 4 == r2 // 4  # the 1-unit run went into the partly used slot
    assert r3 // 4 != r1 // 4  # the slot is full: a new one is started
    for start, n in ((r1, 3), (r2, 1), (r3, 2)):
        assert start % 4 + n <= 4


def test_best_fit_keeps_whole_slots_whole() -> None:
    a = RunAllocator(4, 8)
    first = a.alloc(5)  # opens slot A, leaves a run of 3
    assert first is not None
    for _ in range(3):
        assert a.alloc(1) is not None  # all land in the leftover of the open slot
    assert a.whole_free == 3  # no other slot was touched
    assert a.alloc(8) is not None and a.whole_free == 2


def test_a_hole_is_reused_by_a_run_that_fits_it() -> None:
    a = RunAllocator(1, 8)
    x, y, z = a.alloc(3), a.alloc(2), a.alloc(3)
    assert (x, y, z) == (0, 3, 5)
    a.free(y or 0, 2)
    assert a.alloc(3) is None  # the hole is 2 units: a 3-unit run does not fit
    assert a.alloc(2) == 3
    assert a.largest_run() == 0


def test_freeing_coalesces_and_a_slot_becomes_whole_again() -> None:
    a = RunAllocator(1, 4)
    x, y = a.alloc(2), a.alloc(2)
    assert a.whole_free == 0 and a.largest_run() == 0
    a.free(x or 0, 2)
    assert a.largest_run() == 2
    a.free(y or 0, 2)
    assert a.whole_free == 1 and a.largest_run() == 4 and a.units_free == 4


def test_misuse_is_refused_and_changes_nothing() -> None:
    a = RunAllocator(2, 4)
    r = a.alloc(2)
    assert r is not None
    free_before = a.units_free
    for start, n in ((r, 3), (100, 1), (r, 0), (3, 2)):  # a free of units not allocated
        with pytest.raises(ValueError):
            a.free(start, n)
    assert a.units_free == free_before
    a.free(r, 2)
    with pytest.raises(ValueError):
        a.free(r, 2)  # a double free
    with pytest.raises(ValueError):
        a.alloc(0)
    with pytest.raises(ValueError):
        a.alloc(5)
    with pytest.raises(ValueError):
        RunAllocator(0, 4)


@pytest.mark.parametrize("seed", range(8))
def test_random_use_never_overlaps_leaks_or_loses_units(seed: int) -> None:
    rng = random.Random(seed)
    slots, units = 12, 8
    a = RunAllocator(slots, units)
    owner = [-1] * (slots * units)
    live: dict[int, tuple[int, int]] = {}
    next_id = 0
    for _ in range(4000):
        if live and (rng.random() < 0.45 or a.units_free == 0):
            ident = rng.choice(list(live))
            start, n = live.pop(ident)
            a.free(start, n)
            for u in range(start, start + n):
                owner[u] = -1
        else:
            n = rng.choice([1, 1, 2, 3, 4, 5, 6, 7, 8, 8])
            start = a.alloc(n)
            if start is None:
                continue
            assert start % units + n <= units, "a run crossed a slot"
            assert all(owner[u] == -1 for u in range(start, start + n)), "overlap"
            for u in range(start, start + n):
                owner[u] = next_id
            live[next_id] = (start, n)
            next_id += 1
        assert a.units_free == owner.count(-1)
        whole = sum(
            1 for s in range(slots) if all(o == -1 for o in owner[s * units : (s + 1) * units])
        )
        assert a.whole_free == whole
    for start, n in live.values():
        a.free(start, n)
    assert a.units_free == slots * units and a.whole_free == slots


def test_a_pool_of_compressed_blocks_holds_more_than_a_pool_of_slots() -> None:
    """The point of it: blocks of 0.77 of a slot, 16 units to the slot, take 13 units each."""
    a = RunAllocator(100, 16)
    n = 0
    while a.alloc(13) is not None:
        n += 1
    assert n >= 100 and a.units_free < 16 * 100 // 4  # whole slots would have held exactly 100
    b = RunAllocator(100, 16)
    m = 0
    while b.alloc(8) is not None:  # half-size blocks (a very compressible group)
        m += 1
    assert m == 200
