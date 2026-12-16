"""Simulator of the Tiger Lake (i7-1185G7) L2 + L3, as far as we understand it (2026-12-04).

What is MEASURED (docs/lab_notebook/RESULTS_2026-12-04.md, section 2) is built in; what is NOT measured is a
setting with a placeholder default, listed below. Change the defaults as measurements come in.

Structure (one core; prefetchers off, as in our measurements):
  * L2: 1,024 sets x 20 ways, private, set = physical-address bits 6..15.
  * L3: 4 slices x 4,096 sets x 12 ways. Per-slice set = bits 6..17; slice = a published hash
    of the physical address (``slice_hash``). Non-inclusive (CPUID).
  * A load that misses L2 looks up the L3. An L3 hit moves the line into L2; a miss brings it
    from DRAM into L2 only (``fill_l3_on_dram``). The L3 is filled by L2 VICTIMS.
  * Keep/drop of L2 victims (measured): 64 per-slice set indexes are LEADERS (12-bit index:
    bits 5..9 equal bits 0..4 and bit 1 is 0; the same indexes in every slice). A leader set
    always keeps the L2 victims that map to it. Every other (FOLLOWER) set keeps or drops them
    by one shared mode. Drop means the victim is not put in the L3 at all: a later load of it
    goes to DRAM even if nothing else touched its L3 set (measured).
  * The mode follows how useful keeping is in the leaders (measured: fresh, never-reused lines
    in the leaders -> followers drop; reuse of what the leaders keep -> followers keep;
    with no leader traffic, drop relaxes back to keep). Modelled as one saturating counter
    (like DRRIP's PSEL): +1 on every L3 miss in a leader set, -1 on every L3 hit in a leader
    set; followers drop while the counter is at or above its midpoint; with ``decay_period``
    > 0, the counter also steps 1 toward 0 (keep) every ``decay_period`` follower L3 lookups.

NOT measured yet (settings; defaults are placeholders):
  * ``l2_policy`` (L2 replacement): unknown on this chip. Default "srrip".
  * ``l3_policy`` (replacement inside an L3 set): unknown; the measured probabilistic
    eviction (about 3 x 12 congruent lines needed in random order) fits RRIP-style. Default
    "srrip". Whether it is itself adaptive (DRRIP-style) is an open question.
  * ``mode_bits`` / ``decay_period``: counter size, steps and decay are next on the measuring
    list. Defaults 10 bits and 32 lookups are guesses of the right order: from saturated drop
    the mode relaxes after ~16k follower lookups (measured: ~10,000 accesses).
  * ``mode_event``: what moves the counter ("leader_lookup": leader L3 hits/misses, as above).
  * ``mode_scope``: one mode for the whole L3 ("global", default) or one per slice.
  * ``l3_keep_on_hit``: on an L3 hit, the L3 keeps its copy (True, default) or gives it up.
  * ``slice_hash``: "gerlach2024" (Gerlach et al., S&P 2024, s. 6.2.1, the Tiger Lake function;
    default) or "maurice2015" (the older 4-slice function in cpl.data.l3_engine). They agree on
    slice bit 0 and DIFFER on bit 1; which one this chip uses is not settled (both were
    "confirmed" on hardware, by different tests, while the keep/drop mode was not controlled).

Lines are physical addresses (any int); the line id is ``pa >> 6``.
``mode()``, ``counter`` and ``contents()`` are the hidden truth: for grading and for
demonstrations of "what is in the cache", never as input to a method that runs on hardware.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from . import make_policy

L2_SETS, L2_WAYS = 1024, 20
L3_SLICES, L3_SETS, L3_WAYS = 4, 4096, 12
HIT_L2, HIT_L3, DRAM = 0, 1, 2
LEVEL_NAMES = ("L2", "L3", "DRAM")

SLICE_HASHES = {
    "gerlach2024": (
        (6, 10, 12, 14, 16, 17, 18, 20, 22, 24, 25, 26, 27, 28, 30, 32, 33, 35, 36),
        (9, 12, 16, 17, 19, 21, 22, 23, 25, 26, 27, 29, 31, 32, 33, 34, 35),
    ),
    "maurice2015": (
        (6, 10, 12, 14, 16, 17, 18, 20, 22, 24, 25, 26, 27, 28, 30, 32, 33, 35, 36),
        (7, 11, 13, 15, 17, 19, 20, 21, 22, 23, 24, 26, 28, 29, 31, 33, 34, 35, 37),
    ),
}


def _masks(bits) -> tuple[int, ...]:
    return tuple(sum(1 << b for b in sel) for sel in bits)


def is_leader(idx: int) -> bool:
    """Measured leader rule on the 12-bit per-slice set index."""
    return ((idx >> 5) & 31) == (idx & 31) and not (idx >> 1) & 1


LEADER_INDEXES = tuple(i for i in range(L3_SETS) if is_leader(i))
assert len(LEADER_INDEXES) == 64


class TigerLakeSim:
    def __init__(self, *, l2_policy: str = "srrip", l3_policy: str = "srrip",
                 slice_hash: str = "gerlach2024", mode_bits: int = 10, mode_init: int | None = None,
                 decay_period: int = 32, mode_event: str = "leader_lookup", mode_scope: str = "global",
                 l3_keep_on_hit: bool = True, fill_l3_on_dram: bool = False, seed: int = 0) -> None:
        if mode_event != "leader_lookup":
            raise ValueError(f"unknown mode_event {mode_event!r}")
        if mode_scope not in ("global", "per_slice"):
            raise ValueError(f"mode_scope must be 'global' or 'per_slice', got {mode_scope!r}")
        if slice_hash not in SLICE_HASHES:
            raise ValueError(f"slice_hash must be one of {sorted(SLICE_HASHES)}")
        self.l2_policy, self.l3_policy, self.seed = l2_policy, l3_policy, seed
        self.slice_hash, self._masks = slice_hash, _masks(SLICE_HASHES[slice_hash])
        self.mode_max = (1 << mode_bits) - 1
        self.mode_mid = 1 << (mode_bits - 1)
        start = self.mode_mid - 1 if mode_init is None else int(mode_init)   # default: keep
        if not 0 <= start <= self.mode_max:
            raise ValueError(f"mode_init {mode_init} outside [0, {self.mode_max}]")
        self.counter = [start] * (1 if mode_scope == "global" else L3_SLICES)
        self.mode_scope, self.decay_period = mode_scope, decay_period
        self.l3_keep_on_hit, self.fill_l3_on_dram = l3_keep_on_hit, fill_l3_on_dram
        self._l2: dict[int, object] = {}
        self._l3: dict[tuple[int, int], object] = {}
        self._follower_lookups = 0
        self.stats = {"L2": 0, "L3": 0, "DRAM": 0, "l2_victims": 0, "kept": 0, "dropped": 0}

    # ---- address decoding ---------------------------------------------------
    def slice_of(self, pa: int) -> int:
        return sum((bin(pa & m).count("1") & 1) << b for b, m in enumerate(self._masks))

    @staticmethod
    def l2_set(pa: int) -> int:
        return (pa >> 6) & (L2_SETS - 1)

    @staticmethod
    def l3_index(pa: int) -> int:
        return (pa >> 6) & (L3_SETS - 1)

    def l3_set(self, pa: int) -> tuple[int, int]:
        return self.slice_of(pa), self.l3_index(pa)

    # ---- global keep/drop mode ---------------------------------------------
    def _ci(self, slc: int) -> int:
        return 0 if self.mode_scope == "global" else slc

    def mode(self, slc: int = 0) -> str:
        """'keep' or 'drop': what follower sets (in slice ``slc``) do with L2 victims now."""
        return "drop" if self.counter[self._ci(slc)] >= self.mode_mid else "keep"

    def _count(self, slc: int, idx: int, hit: bool) -> None:
        c = self._ci(slc)
        if is_leader(idx):
            self.counter[c] = max(self.counter[c] - 1, 0) if hit else min(self.counter[c] + 1, self.mode_max)
        elif self.decay_period:
            self._follower_lookups += 1
            if self._follower_lookups % self.decay_period == 0:
                for k in range(len(self.counter)):
                    self.counter[k] = max(self.counter[k] - 1, 0)

    # ---- sets ---------------------------------------------------------------
    def _l2set(self, s: int):
        if s not in self._l2:
            self._l2[s] = make_policy(self.l2_policy, L2_WAYS, seed=self.seed + s)
        return self._l2[s]

    def _l3set(self, key: tuple[int, int]):
        if key not in self._l3:
            self._l3[key] = make_policy(self.l3_policy, L3_WAYS, seed=self.seed + 7919 * (key[0] * L3_SETS + key[1]))
        return self._l3[key]

    @staticmethod
    def _remove(p, line: int) -> bool:
        if line in p.ways:
            p.ways[p.ways.index(line)] = None
            return True
        return False

    # ---- the hardware-like interface ---------------------------------------
    def access(self, pa: int) -> int:
        """Load ``pa``. Returns HIT_L2, HIT_L3 or DRAM (where the data came from)."""
        line = pa >> 6
        l2 = self._l2set(self.l2_set(pa))
        if line in l2.ways:
            l2.access(line)
            self.stats["L2"] += 1
            return HIT_L2
        slc, idx = self.l3_set(pa)
        l3 = self._l3set((slc, idx))
        hit = line in l3.ways
        self._count(slc, idx, hit)
        if hit:
            l3.access(line)                                  # promote
            if not self.l3_keep_on_hit:
                self._remove(l3, line)
            level = HIT_L3
        else:
            if self.fill_l3_on_dram:
                l3.access(line)
            level = DRAM
        victim = l2.access(line)
        if victim is not None:
            self._l2_victim(victim)
        self.stats[LEVEL_NAMES[level]] += 1
        return level

    def _l2_victim(self, line: int) -> None:
        pa = line << 6
        slc, idx = self.l3_set(pa)
        self.stats["l2_victims"] += 1
        l3 = self._l3set((slc, idx))
        if line in l3.ways:                                  # the L3 still holds a copy
            return
        if is_leader(idx) or self.mode(slc) == "keep":
            l3.access(line)                                  # insert; an L3 victim goes to DRAM
            self.stats["kept"] += 1
        else:
            self.stats["dropped"] += 1

    def flush(self, pa: int) -> None:
        """clflush: the line leaves L2 and L3; replacement state is left as it is."""
        line = pa >> 6
        if self.l2_set(pa) in self._l2:
            self._remove(self._l2[self.l2_set(pa)], line)
        key = self.l3_set(pa)
        if key in self._l3:
            self._remove(self._l3[key], line)

    def run(self, pas: Iterable[int]) -> np.ndarray:
        return np.array([self.access(int(p)) for p in pas], np.int8)

    # ---- hidden truth (grading / demonstrations only) ------------------------
    def contents(self) -> dict:
        """Every resident line (as an address), by L2 set and by L3 (slice, set)."""
        l2 = {s: [b << 6 for b in p.ways if b is not None] for s, p in self._l2.items()}
        l3 = {k: [b << 6 for b in p.ways if b is not None] for k, p in self._l3.items()}
        return {"L2": {s: v for s, v in l2.items() if v}, "L3": {k: v for k, v in l3.items() if v}}

    def where(self, pa: int) -> list[str]:
        line, out = pa >> 6, []
        if line in self._l2set(self.l2_set(pa)).ways:
            out.append("L2")
        if line in self._l3set(self.l3_set(pa)).ways:
            out.append("L3")
        return out


def congruent_lines(sim: TigerLakeSim, slc: int, idx: int, n: int, seed: int = 0,
                    exclude: Iterable[int] = ()) -> list[int]:
    """n addresses (inside one 1 GiB region) that ``sim``'s hash puts in L3 (slc, idx):
    bits 6..17 = idx, bits 18..29 searched in random order (like l3probe's ``hset``)."""
    rng = np.random.default_rng(seed)
    ex, out = set(exclude), []
    for hi in rng.permutation(1 << 12):
        pa = (int(hi) << 18) | (idx << 6)
        if pa not in ex and sim.slice_of(pa) == slc:
            out.append(pa)
            if len(out) == n:
                return out
    raise ValueError(f"only {len(out)} lines for slice {slc}, index {idx}")


def l2_pushers(sim: TigerLakeSim, pa: int, n: int, seed: int = 0) -> list[int]:
    """n addresses in pa's L2 set but another L3 set (bit 16 or 17 flipped, as the engine's
    pushers): loading them pushes pa out of L2 without touching pa's L3 set."""
    rng = np.random.default_rng(seed)
    base = pa & ((1 << 16) - 1)
    out = []
    for hi in rng.permutation(1 << 14):
        q = (int(hi) << 16) | base
        if sim.l3_index(q) != sim.l3_index(pa):
            out.append(q)
            if len(out) == n:
                return out
    raise ValueError("not enough pushers")
