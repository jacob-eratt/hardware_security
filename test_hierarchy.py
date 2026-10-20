"""Tests that define 'the simulator is working' for this step.

Run:  python -m unittest -v test_hierarchy.py
"""
import unittest

from evset import known_eviction_set, verify_same_set
from hierarchy import Config, Hierarchy, LINE_BYTES
from policies import LRU, FIFO, TreePLRU, SRRIP


class PolicyVictimTests(unittest.TestCase):
    """A single set, filled in order 0..W-1, then one more insert."""

    def _fill_and_victim(self, policy, ways, history=()):
        from hierarchy import CacheSet
        cs = CacheSet(ways, policy)
        for b in range(ways):           # cold fill ways 0..W-1 with blocks 0..W-1
            cs.access(b)
        for b in history:               # optional re-accesses
            cs.access(b)
        hit, evicted = cs.access(ways)  # trigger: new block -> forces eviction
        self.assertFalse(hit)
        return evicted

    def test_lru_evicts_oldest_untouched(self):
        # No history: block 0 is LRU.
        self.assertEqual(self._fill_and_victim("lru", 16), 0)

    def test_lru_history_spares_touched(self):
        # Re-access block 0, so block 1 becomes LRU.
        self.assertEqual(self._fill_and_victim("lru", 16, history=[0]), 1)

    def test_fifo_ignores_history(self):
        # FIFO evicts first-installed (block 0) regardless of re-access.
        self.assertEqual(self._fill_and_victim("fifo", 16, history=[0]), 0)

    def test_plru_is_powers_of_two_only(self):
        with self.assertRaises(ValueError):
            TreePLRU(12)

    def test_srrip_evicts_a_valid_block(self):
        victim = self._fill_and_victim("srrip", 16)
        self.assertIn(victim, range(16))


class EvictionSetTests(unittest.TestCase):
    def test_known_set_is_same_set(self):
        h = Hierarchy(Config(llc_ways=16))
        evset = known_eviction_set(h, 17, target_slice=0, target_set=0)
        self.assertEqual(len(evset), 17)
        self.assertTrue(verify_same_set(h, evset))

    def test_targeting_a_nonzero_set(self):
        h = Hierarchy(Config(llc_ways=16, llc_sets=1024, llc_slices=4))
        evset = known_eviction_set(h, 5, target_slice=2, target_set=7)
        for a in evset:
            self.assertEqual(h.llc.locate(h.block_of(a)), (2, 7))


class HierarchyTests(unittest.TestCase):
    def test_serving_levels(self):
        h = Hierarchy()
        self.assertEqual(h.access(0x1000), "DRAM")  # cold
        self.assertEqual(h.access(0x1000), "L1")    # now in L1

    def test_llc_eviction_counts_once(self):
        h = Hierarchy(Config(llc_ways=16, llc_slices=4))
        evset = known_eviction_set(h, 17, target_slice=0, target_set=0)
        for a in evset:
            h.access(a)
            h.flush_private(a)  # keep accesses hitting the LLC, not L1/L2
        self.assertEqual(h.stats["llc_evictions"], 1)
        # 16 ways occupied after inserting 17 same-set blocks.
        occ = sum(1 for t in h.llc.set_state(h.block_of(evset[0])) if t is not None)
        self.assertEqual(occ, 16)

    def test_inclusive_back_invalidation(self):
        h = Hierarchy(Config(llc_ways=16, llc_slices=4, inclusive_llc=True))
        evset = known_eviction_set(h, 17, target_slice=0, target_set=0)
        # Access first 16 normally so they populate L1/L2/LLC.
        for a in evset[:16]:
            h.access(a)
        victim_addr = evset[0]
        # Fill private levels with the victim so it sits in L1 too.
        h.access(victim_addr)
        self.assertTrue(h.l1.contains(h.block_of(victim_addr)))
        # Now force the LLC to evict the victim via the 17th block.
        # Replay the whole set to the LLC (flush private so LLC order is clean),
        # then trigger.
        h2 = Hierarchy(Config(llc_ways=16, llc_slices=4, inclusive_llc=True))
        ev = known_eviction_set(h2, 17, target_slice=0, target_set=0)
        for a in ev[:16]:
            h2.access(a)
            h2.flush_private(a)
        # Pull victim (ev[0]) back into L1 without touching LLC order materially:
        h2.access(ev[0])
        self.assertTrue(h2.l1.contains(h2.block_of(ev[0])))
        before = h2.stats["inclusion_invals"]
        # Trigger: new block evicts the LLC-LRU block. With LRU and the touch
        # above, ev[0] is MRU, so evicted will be ev[1]; assert inclusion fires
        # for whichever block leaves by checking the counter increments when the
        # evicted block was also private. Instead, directly test the mechanism:
        h2._llc_evict(h2.block_of(ev[0]))
        self.assertFalse(h2.l1.contains(h2.block_of(ev[0])))
        self.assertFalse(h2.l2.contains(h2.block_of(ev[0])))
        self.assertEqual(h2.stats["inclusion_invals"], before + 1)


if __name__ == "__main__":
    unittest.main()
