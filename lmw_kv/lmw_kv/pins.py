"""The book of keep-warm pins (pure; the store holds the lock and does the pinning).

A pin keeps one stored block where it is for a while: a RAM block cannot be evicted, an
NVMe record's segment is reclaimed only after every unpinned one. Every pin has an expiry,
a tenant that pays for it, and a size; the book knows which are due and how much each tenant
holds in each tier, and nothing else.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

#: ``(namespace id, block key)``, as the store's own index.
Ik = tuple[bytes, bytes]


@dataclass(slots=True)
class Pin:
    expiry: float  # the store's clock (``StoreConfig.clock``)
    tenant: bytes = field(repr=False)
    nbytes: int
    #: the RAM block pinned (identity checked at expiry), None for an NVMe pin
    block: Any = None
    #: NVMe pin: the segments of the record, to unmark at expiry
    segments: tuple[int, ...] = ()


class PinBook:
    TIERS = ("ram", "nvme")

    def __init__(self) -> None:
        self._pins: dict[str, dict[Ik, Pin]] = {t: {} for t in self.TIERS}
        self._bytes: dict[str, dict[bytes, int]] = {t: {} for t in self.TIERS}
        self.counts: dict[str, int] = dict.fromkeys(
            (
                "requests",
                "pinned_blocks",
                "extended",
                "released",
                "expired",
                "refused_global",
                "refused_tenant",
                "refused_off",
                "stale",
            ),
            0,
        )

    def get(self, tier: str, ik: Ik) -> Pin | None:
        return self._pins[tier].get(ik)

    def add(self, tier: str, ik: Ik, pin: Pin) -> None:
        self._pins[tier][ik] = pin
        by = self._bytes[tier]
        by[pin.tenant] = by.get(pin.tenant, 0) + pin.nbytes

    def remove(self, tier: str, ik: Ik) -> Pin | None:
        pin = self._pins[tier].pop(ik, None)
        if pin is not None:
            by = self._bytes[tier]
            left = by.get(pin.tenant, 0) - pin.nbytes
            if left > 0:
                by[pin.tenant] = left
            else:
                by.pop(pin.tenant, None)
        return pin

    def total(self, tier: str) -> int:
        return sum(self._bytes[tier].values())

    def of(self, tier: str, tenant: bytes) -> int:
        return self._bytes[tier].get(tenant, 0)

    def holders(self, tier: str) -> dict[bytes, int]:
        return dict(self._bytes[tier])

    def blocks(self, tier: str) -> int:
        return len(self._pins[tier])

    def due(self, now: float) -> list[tuple[str, Ik, Pin]]:
        return [
            (t, ik, p) for t in self.TIERS for ik, p in self._pins[t].items() if p.expiry <= now
        ]

    def items(self, tier: str) -> Iterator[tuple[Ik, Pin]]:
        return iter(list(self._pins[tier].items()))

    def __len__(self) -> int:
        return sum(len(p) for p in self._pins.values())
