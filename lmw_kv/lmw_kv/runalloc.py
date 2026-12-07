"""Sub-slot allocator for the RAM tier: a pool of ``slots`` slots, each cut into ``units`` equal
units, from which a block takes a run of consecutive units inside one slot.

This is the allocator half of RAM packing (see ``ee/DESIGN-kv-gpu-codec.md``, "RAM packing"):
a block whose engine compressed it needs only ``ceil(stored / unit)`` units instead of a whole
slot, so the pool holds more blocks. It is codec-agnostic (it knows sizes in units, nothing
else) and is not wired into ``Store`` yet; ``RamPool`` still hands out whole slots.

Rules:

- A run never crosses a slot boundary, so a whole-slot request (``units`` == ``units`` per
  slot) is exactly "an entirely free slot", and the existing slot arithmetic stays valid.
- Small requests are best-fitted into the partly used slots first and only start a fresh slot
  when no partly used slot has a long enough run, so whole slots stay whole for as long as
  possible (a block that did not compress needs one).
- ``alloc``/``free`` are O(units per slot) and need no scan of the pool: the slots are indexed
  by the length of the free runs they hold.

Not thread safe: the store calls it under its own lock.
"""

from __future__ import annotations


class RunAllocator:
    def __init__(self, slots: int, units: int) -> None:
        if slots <= 0 or units <= 0:
            raise ValueError("slots and units must be positive")
        self.slots = slots
        self.units = units
        self._full = (1 << units) - 1
        self._mask = [self._full] * slots  # bit i set: unit i of the slot is free
        self._whole: list[int] = list(range(slots - 1, -1, -1))  # entirely free slots (a stack)
        #: free-run length (1 .. units-1) -> slots that have a maximal free run of that length
        self._runs: list[set[int]] = [set() for _ in range(units)]
        self._free_units = slots * units

    # ---- queries ------------------------------------------------------------------------

    @property
    def units_total(self) -> int:
        return self.slots * self.units

    @property
    def units_free(self) -> int:
        return self._free_units

    @property
    def whole_free(self) -> int:
        """Entirely free slots: what a block that did not compress can still get."""
        return len(self._whole)

    def largest_run(self) -> int:
        """The longest free run in units (``units`` when a whole slot is free)."""
        if self._whole:
            return self.units
        return max((n for n in range(self.units - 1, 0, -1) if self._runs[n]), default=0)

    # ---- allocation ---------------------------------------------------------------------

    def alloc(self, n: int) -> int | None:
        """A run of ``n`` units (1 <= n <= units): the index of its first unit in the pool
        (``slot * units + offset``), or None when no slot has a free run that long."""
        if not 1 <= n <= self.units:
            raise ValueError(f"a run is 1 to {self.units} units, not {n}")
        if n < self.units:
            for length in range(n, self.units):  # best fit: the shortest run that is long enough
                bucket = self._runs[length]
                if bucket:
                    slot = next(iter(bucket))
                    return self._carve(slot, n, self._run_start(slot, length))
        if not self._whole:
            return None
        slot = self._whole.pop()
        return self._carve(slot, n, 0)

    def free(self, start: int, n: int) -> None:
        """Give back the run ``alloc(n)`` returned ``start`` for. Freeing units that are
        already free (a double free, or a wrong length) raises and changes nothing."""
        slot, off = divmod(start, self.units)
        if not (0 <= slot < self.slots and 1 <= n <= self.units and off + n <= self.units):
            raise ValueError(f"bad run: start {start}, {n} units")
        bits = ((1 << n) - 1) << off
        if self._mask[slot] & bits:
            raise ValueError(f"units {start}..{start + n - 1} are not allocated")
        self._reindex(slot, self._mask[slot] | bits)
        self._free_units += n

    # ---- internals ----------------------------------------------------------------------

    def _carve(self, slot: int, n: int, off: int) -> int:
        bits = ((1 << n) - 1) << off
        self._reindex(slot, self._mask[slot] & ~bits)
        self._free_units -= n
        return slot * self.units + off

    def _run_start(self, slot: int, length: int) -> int:
        """Offset of the first maximal free run of exactly ``length`` units in ``slot``."""
        mask, i = self._mask[slot], 0
        while i < self.units:
            if mask >> i & 1:
                j = i
                while j < self.units and mask >> j & 1:
                    j += 1
                if j - i == length:
                    return i
                i = j
            else:
                i += 1
        raise AssertionError("the run index is out of step with the masks")

    def _runs_of(self, mask: int) -> list[int]:
        out, i = [], 0
        while i < self.units:
            if mask >> i & 1:
                j = i
                while j < self.units and mask >> j & 1:
                    j += 1
                out.append(j - i)
                i = j
            else:
                i += 1
        return out

    def _reindex(self, slot: int, new_mask: int) -> None:
        """Make ``new_mask`` the slot's mask and bring the indexes with it. A slot that was
        entirely free is on the whole-slot stack only until ``alloc`` pops it, so nothing of
        it is indexed by run length; one that becomes entirely free is pushed there."""
        old = self._mask[slot]
        if old != self._full:
            for length in self._runs_of(old):
                self._runs[length].discard(slot)
        self._mask[slot] = new_mask
        if new_mask == self._full:
            self._whole.append(slot)
        elif new_mask:
            for length in self._runs_of(new_mask):
                self._runs[length].add(slot)
