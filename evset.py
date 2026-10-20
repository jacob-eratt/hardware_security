"""Eviction-set construction.

Stage 1 (this file): we KNOW the address mapping, so we read a same-slice,
same-set group of addresses straight off the hierarchy's LLC mapping. This
lets us develop the experiment + GRU pipeline without fighting address
discovery.

Stage 2 (later): hide the mapping and discover eviction sets from timing only
(group-testing reduction), then check the discovered set against this
ground-truth version. That rehearses the hardest hardware step.
"""
from __future__ import annotations

from hierarchy import Hierarchy, LINE_BYTES


def known_eviction_set(h: Hierarchy, count: int,
                       target_slice: int = 0, target_set: int = 0,
                       start_block: int = 0) -> list[int]:
    """Return `count` byte addresses that all map to (target_slice, target_set)
    in the LLC. Addresses are distinct blocks.

    We scan block numbers and keep those whose LLC mapping matches the target.
    Because the mapping is transparent here, this is exact and fast.
    """
    llc = h.llc
    out: list[int] = []
    block = start_block
    # Safety bound: never scan forever if the config can't supply enough.
    limit = start_block + count * llc.sets * llc.slices * 4 + 1000
    while len(out) < count and block < limit:
        if llc.locate(block) == (target_slice, target_set):
            out.append(block * LINE_BYTES)
        block += 1
    if len(out) < count:
        raise RuntimeError(
            f"could only find {len(out)}/{count} same-set addresses; "
            "increase scan range or check config")
    return out


def verify_same_set(h: Hierarchy, addresses: list[int]) -> bool:
    """Confirm every address maps to the same LLC (slice, set)."""
    keys = {h.llc.locate(h.block_of(a)) for a in addresses}
    return len(keys) == 1
