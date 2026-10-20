"""Single-set cache replacement policies.

Each policy manages the replacement metadata for ONE cache set of a fixed
number of ways. The cache set (in hierarchy.py) owns which ways hold which
blocks; the policy only decides *which way to evict* and updates its own
metadata on hits and inserts.

Interface (duck-typed, no ABC to keep it dependency-free):

    p = LRU(ways)
    p.on_hit(way)             # a resident block in `way` was accessed
    victim = p.on_insert(way) # a new block is being installed into `way`;
                              # return value is advisory only -- the set tells
                              # the policy which way it chose. See note below.
    way = p.choose_victim(valid_ways)  # pick a way to evict among occupied ways

Design note on victim selection
-------------------------------
The *set* decides where a new line goes:
  - if there is an empty way, it fills that (cold miss), no eviction;
  - otherwise it asks the policy via choose_victim() for the way to replace.
So the flow for an insert on a full set is:
    victim_way = policy.choose_victim(all_ways)
    ... set installs the new block into victim_way ...
    policy.on_insert(victim_way)
This mirrors real hardware: replacement metadata is consulted to pick a
victim, then updated for the newly inserted line.

These policies are deterministic (except Random) so the GRU has a clean,
noise-free target to learn in the first PoC stage.
"""
from __future__ import annotations

import random


class LRU:
    """Least Recently Used. Exact stack order (not an approximation)."""

    name = "lru"

    def __init__(self, ways: int):
        self.ways = ways
        # order[0] = least recently used, order[-1] = most recently used.
        self.order: list[int] = list(range(ways))

    def _touch(self, way: int) -> None:
        self.order.remove(way)
        self.order.append(way)

    def on_hit(self, way: int) -> None:
        self._touch(way)

    def choose_victim(self, valid_ways: list[int]) -> int:
        # Evict the least-recently-used way that is currently occupied.
        for way in self.order:
            if way in valid_ways:
                return way
        return valid_ways[0]

    def on_insert(self, way: int) -> None:
        self._touch(way)


class FIFO:
    """First-In First-Out. Eviction by install order, ignores hits."""

    name = "fifo"

    def __init__(self, ways: int):
        self.ways = ways
        self.queue: list[int] = []  # install order, oldest first

    def on_hit(self, way: int) -> None:
        pass  # FIFO does not react to hits -- this is what distinguishes it

    def choose_victim(self, valid_ways: list[int]) -> int:
        for way in self.queue:
            if way in valid_ways:
                return way
        return valid_ways[0]

    def on_insert(self, way: int) -> None:
        if way in self.queue:
            self.queue.remove(way)
        self.queue.append(way)


class TreePLRU:
    """Tree-based pseudo-LRU. Intel L1D uses this (8-way).

    One bit per internal node of a binary tree over the ways. A bit points
    to the half that is the pseudo-LRU candidate. On access, bits along the
    path are flipped to point AWAY from the accessed way.
    """

    name = "plru"

    def __init__(self, ways: int):
        if ways & (ways - 1) != 0:
            raise ValueError("TreePLRU requires a power-of-two way count")
        self.ways = ways
        self.tree = [0] * (ways - 1)  # internal node bits

    def _access(self, way: int) -> None:
        node, lo, hi = 0, 0, self.ways
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if way < mid:
                self.tree[node] = 1  # point to the other (right) half
                node, hi = 2 * node + 1, mid
            else:
                self.tree[node] = 0  # point to the other (left) half
                node, lo = 2 * node + 2, mid

    def on_hit(self, way: int) -> None:
        self._access(way)

    def choose_victim(self, valid_ways: list[int]) -> int:
        # Follow the tree bits to the pseudo-LRU leaf, ignoring validity.
        # (With cold fills handled by the set, a full set has all ways valid.)
        node, lo, hi = 0, 0, self.ways
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.tree[node] == 0:
                node, hi = 2 * node + 1, mid
            else:
                node, lo = 2 * node + 2, mid
        if lo in valid_ways:
            return lo
        return valid_ways[0]

    def on_insert(self, way: int) -> None:
        self._access(way)


class SRRIP:
    """Static Re-Reference Interval Prediction (SRRIP-HP), M-bit RRPV.

    Each way has a Re-Reference Prediction Value in [0, 2^M - 1].
    - insert with RRPV = 2^M - 2 ("long" re-reference, not longest)
    - on hit, set RRPV = 0 (near-immediate re-reference)
    - victim: a way with RRPV == 2^M - 1; if none, age all (increment) and retry
    This is the canonical cache-friendly RRIP from Jaleel et al., ISCA 2010.
    """

    name = "srrip"

    def __init__(self, ways: int, m: int = 2):
        self.ways = ways
        self.m = m
        self.max_rrpv = (1 << m) - 1
        self.long_rrpv = self.max_rrpv - 1
        self.rrpv = [self.max_rrpv] * ways

    def on_hit(self, way: int) -> None:
        self.rrpv[way] = 0

    def choose_victim(self, valid_ways: list[int]) -> int:
        while True:
            for way in valid_ways:
                if self.rrpv[way] == self.max_rrpv:
                    return way
            # No victim at max RRPV: age every valid way and retry.
            for way in valid_ways:
                self.rrpv[way] = min(self.rrpv[way] + 1, self.max_rrpv)

    def on_insert(self, way: int) -> None:
        self.rrpv[way] = self.long_rrpv


class RandomPolicy:
    """Uniform random victim. Useful as a 'mystery' / floor policy."""

    name = "random"

    def __init__(self, ways: int, seed: int = 0):
        self.ways = ways
        self.rng = random.Random(seed)

    def on_hit(self, way: int) -> None:
        pass

    def choose_victim(self, valid_ways: list[int]) -> int:
        return self.rng.choice(valid_ways)

    def on_insert(self, way: int) -> None:
        pass


POLICIES = {
    "lru": LRU,
    "fifo": FIFO,
    "plru": TreePLRU,
    "srrip": SRRIP,
    "random": RandomPolicy,
}


def make_policy(name: str, ways: int):
    """Factory: make_policy('lru', 16) -> LRU(16)."""
    try:
        return POLICIES[name](ways)
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; have {sorted(POLICIES)}")
