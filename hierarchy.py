"""L1 / L2 / LLC cache hierarchy with an inclusive LLC.

This is the simulator backend. It knows the ground truth (exact contents of
every set) but the *experiment* code (harness, later) is only allowed to use
the hit/miss interface -- so that the labeling pipeline we develop here
transfers to real hardware, where we cannot read cache contents directly.

Scope for this step
-------------------
- Single logical requester (coherence/multi-core is off until the GRU works).
- Inclusive LLC: when the LLC evicts a block, that block is back-invalidated
  from L1 and L2 (this is the property that makes an LLC probe-miss a reliable
  signal of an LLC eviction on real inclusive Intel client parts).
- Known address -> (slice, set) mapping, so eviction sets can be read off
  directly in evset.py. Timing-based discovery comes in a later step.

Address model
-------------
A byte address splits as:  [ tag | slice | set | offset ]
  - offset: log2(LINE_BYTES) bits, selects byte in line
  - set:    log2(sets) bits, selects the set within a slice
  - slice:  log2(slices) bits (LLC only)
The block number is address // LINE_BYTES. For L1/L2 we index by block % sets.
For the LLC we use a transparent (set, slice) split so experiments are
reproducible; a hidden hash is a later extension for discovery work.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from policies import make_policy

LINE_BYTES = 64


@dataclass
class Line:
    tag: int           # block number
    valid: bool = True


class CacheSet:
    """One set of `ways` lines plus its replacement policy."""

    def __init__(self, ways: int, policy_name: str):
        self.ways = ways
        self.lines: list[Line | None] = [None] * ways
        self.policy = make_policy(policy_name, ways)

    def _find(self, block: int) -> int | None:
        for i, line in enumerate(self.lines):
            if line is not None and line.tag == block:
                return i
        return None

    def contains(self, block: int) -> bool:
        return self._find(block) is not None

    def access(self, block: int) -> tuple[bool, int | None]:
        """Access `block`. Returns (hit, evicted_block_or_None).

        On a hit, updates policy and returns (True, None).
        On a miss, installs the block, evicting a victim if the set is full,
        and returns (False, victim_block_or_None).
        """
        way = self._find(block)
        if way is not None:
            self.policy.on_hit(way)
            return True, None

        # Miss. Prefer an empty way (cold fill), else ask the policy.
        empty = next((i for i, ln in enumerate(self.lines) if ln is None), None)
        if empty is not None:
            way = empty
            evicted = None
        else:
            all_ways = list(range(self.ways))
            way = self.policy.choose_victim(all_ways)
            old = self.lines[way]
            evicted = None if old is None else old.tag

        self.lines[way] = Line(block)
        self.policy.on_insert(way)
        return False, evicted

    def invalidate(self, block: int) -> bool:
        """Remove `block` if present. Returns True if it was there."""
        way = self._find(block)
        if way is None:
            return False
        self.lines[way] = None
        return True

    def occupancy(self) -> int:
        return sum(1 for ln in self.lines if ln is not None)


class Cache:
    """A cache level: a dict of sets keyed by set index (+ slice for LLC)."""

    def __init__(self, ways: int, sets: int, policy: str,
                 slices: int = 1, name: str = ""):
        self.ways = ways
        self.sets = sets
        self.slices = slices
        self.policy = policy
        self.name = name
        self._sets: dict[tuple[int, int], CacheSet] = {}

    def locate(self, block: int) -> tuple[int, int]:
        """Map a block number to (slice, set_index)."""
        set_index = block % self.sets
        if self.slices == 1:
            slice_index = 0
        else:
            slice_index = (block // self.sets) % self.slices
        return slice_index, set_index

    def _set_for(self, block: int) -> CacheSet:
        key = self.locate(block)
        cs = self._sets.get(key)
        if cs is None:
            cs = CacheSet(self.ways, self.policy)
            self._sets[key] = cs
        return cs

    def contains(self, block: int) -> bool:
        key = self.locate(block)
        cs = self._sets.get(key)
        return cs is not None and cs.contains(block)

    def access(self, block: int) -> tuple[bool, int | None]:
        return self._set_for(block).access(block)

    def invalidate(self, block: int) -> bool:
        key = self.locate(block)
        cs = self._sets.get(key)
        return False if cs is None else cs.invalidate(block)

    def set_state(self, block: int) -> list[int | None]:
        """Ground-truth snapshot of the set holding `block` (tags per way)."""
        key = self.locate(block)
        cs = self._sets.get(key)
        if cs is None:
            return [None] * self.ways
        return [None if ln is None else ln.tag for ln in cs.lines]


@dataclass
class Config:
    # Defaults model an Intel client part (e.g. Skylake i7); adjust once the
    # LRC CPU is known.
    l1_ways: int = 8
    l1_sets: int = 64
    l1_policy: str = "plru"
    l2_ways: int = 4
    l2_sets: int = 1024
    l2_policy: str = "plru"
    llc_ways: int = 16
    llc_sets: int = 1024
    llc_slices: int = 4
    llc_policy: str = "lru"   # the policy the GRU will try to identify
    inclusive_llc: bool = True


class Hierarchy:
    """L1 -> L2 -> LLC with an inclusive LLC.

    access() models a demand access from the single requester. The experiment
    harness (later) should mostly use probe()/clflush(), which expose only
    hit/miss and explicit flushing -- the operations available on hardware.
    """

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.l1 = Cache(self.cfg.l1_ways, self.cfg.l1_sets, self.cfg.l1_policy,
                        name="L1")
        self.l2 = Cache(self.cfg.l2_ways, self.cfg.l2_sets, self.cfg.l2_policy,
                        name="L2")
        self.llc = Cache(self.cfg.llc_ways, self.cfg.llc_sets,
                         self.cfg.llc_policy, slices=self.cfg.llc_slices,
                         name="LLC")
        self.stats = {"accesses": 0, "l1_miss": 0, "l2_miss": 0,
                      "llc_miss": 0, "llc_evictions": 0, "inclusion_invals": 0}

    # ---- block-level helpers -------------------------------------------
    @staticmethod
    def block_of(address: int) -> int:
        return address // LINE_BYTES

    def _llc_evict(self, victim_block: int) -> None:
        """Enforce inclusion: an LLC eviction removes the block from L1/L2."""
        self.stats["llc_evictions"] += 1
        if self.cfg.inclusive_llc:
            removed = False
            if self.l1.invalidate(victim_block):
                removed = True
            if self.l2.invalidate(victim_block):
                removed = True
            if removed:
                self.stats["inclusion_invals"] += 1

    # ---- the demand access path ----------------------------------------
    def access(self, address: int) -> str:
        """Demand access. Returns the serving level: 'L1'/'L2'/'LLC'/'DRAM'."""
        block = self.block_of(address)
        self.stats["accesses"] += 1

        hit, _ = self.l1.access(block)
        if hit:
            return "L1"
        self.stats["l1_miss"] += 1

        hit, _ = self.l2.access(block)
        if hit:
            # Fill L1 on the way back up. L1 eviction has no inclusion duty
            # here (L2 is not modeled as strictly inclusive of L1).
            self.l1.access(block)
            return "L2"
        self.stats["l2_miss"] += 1

        hit, victim = self.llc.access(block)
        if not hit:
            self.stats["llc_miss"] += 1
            if victim is not None:
                self._llc_evict(victim)
            source = "DRAM"
        else:
            source = "LLC"
        # Fill the private levels.
        self.l2.access(block)
        self.l1.access(block)
        return source

    # ---- hardware-like experiment interface ----------------------------
    def clflush(self, address: int) -> None:
        """Flush a line from the whole hierarchy (like x86 CLFLUSH)."""
        block = self.block_of(address)
        self.l1.invalidate(block)
        self.l2.invalidate(block)
        self.llc.invalidate(block)

    def flush_private(self, address: int) -> None:
        """Evict a block from L1 and L2 only, leaving the LLC untouched.

        On hardware this is approximated by thrashing the relevant L1/L2 sets.
        Here it is exact. It lets a history access reach the LLC replacement
        state without being absorbed by the private caches.
        """
        block = self.block_of(address)
        self.l1.invalidate(block)
        self.l2.invalidate(block)

    def probe(self, address: int) -> bool:
        """Return True if `address` is cached anywhere (a 'hit' on probe).

        NOTE: a real probe (timed reload) also *installs* the line and perturbs
        state; here we expose a side-effect-free check for the residency vector.
        The harness must still replay per probe, matching hardware, because on
        hardware the probe is destructive. We keep probe() non-mutating so the
        simulator can also be used to validate the harness's replay logic.
        """
        block = self.block_of(address)
        return self.l1.contains(block) or self.l2.contains(block) \
            or self.llc.contains(block)

    def in_llc(self, address: int) -> bool:
        return self.llc.contains(self.block_of(address))
