"""cpl.policies.tigerlake: the simulator reproduces the measured Tiger Lake L3 facts
(docs/lab_notebook/RESULTS_2026-12-04.md, section 2)."""
from __future__ import annotations

import numpy as np

from cpl.policies.tigerlake import (DRAM, HIT_L2, HIT_L3, LEADER_INDEXES, TigerLakeSim, congruent_lines,
                                    is_leader, l2_pushers)

FOLLOWER = 100                     # not a leader index
LEADER = LEADER_INDEXES[5]


def trial(sim, pa, seed=0):
    """Load pa, push it out of L2 (pushers in another L3 set), reload: where did it come from?"""
    sim.access(pa)
    for q in l2_pushers(sim, pa, 40, seed) * 2:
        sim.access(q)
    assert "L2" not in sim.where(pa)
    return sim.access(pa)


def test_decoding():
    assert len(LEADER_INDEXES) == 64 and not is_leader(FOLLOWER) and is_leader(LEADER)
    sim = TigerLakeSim()
    s = [sim.slice_of(int(p) << 6) for p in np.random.default_rng(0).integers(0, 1 << 30, 4000)]
    assert np.all(np.bincount(s, minlength=4) > 800)
    for slc in range(4):
        for pa in congruent_lines(sim, slc, FOLLOWER, 30, seed=slc):
            assert sim.l3_set(pa) == (slc, FOLLOWER) and sim.l2_set(pa) == FOLLOWER


def test_hashes_differ_on_bit1_only():
    g, m = TigerLakeSim(slice_hash="gerlach2024"), TigerLakeSim(slice_hash="maurice2015")
    pas = [int(p) << 6 for p in np.random.default_rng(1).integers(0, 1 << 30, 2000)]
    assert all((g.slice_of(p) & 1) == (m.slice_of(p) & 1) for p in pas)
    assert any(g.slice_of(p) != m.slice_of(p) for p in pas)


def test_keep_mode_keeps_l2_victims():
    sim = TigerLakeSim()
    pa = congruent_lines(sim, 0, FOLLOWER, 1)[0]
    assert sim.mode() == "keep"
    assert sim.access(pa) == DRAM and sim.access(pa) == HIT_L2
    assert trial(sim, pa) == HIT_L3


def test_drop_mode_drops_followers_but_leaders_keep():
    sim = TigerLakeSim(mode_init=1023, decay_period=0)
    assert sim.mode() == "drop"
    f = congruent_lines(sim, 1, FOLLOWER, 1)[0]
    l = congruent_lines(sim, 1, LEADER, 1)[0]
    assert trial(sim, f) == DRAM                 # nothing else touched its L3 set
    assert trial(sim, l) == HIT_L3


def test_fresh_lines_in_leaders_switch_to_drop_and_reuse_switches_back():
    sim = TigerLakeSim(decay_period=0)
    leaders = [congruent_lines(sim, i % 4, LEADER_INDEXES[i], 1, seed=i)[0] for i in range(64)]
    fresh = 0
    while sim.mode() == "keep":                  # never-reused lines: every leader lookup misses
        for pa in leaders:
            sim.access(pa + (fresh << 30))       # bits >= 30: new line, same L3 set index
        fresh += 1
        assert fresh < 1000
    assert trial(sim, congruent_lines(sim, 2, FOLLOWER, 1)[0]) == DRAM
    # reuse that reaches the L3 and fits there: 48 lines in one L2 set (> 20 ways), spread over
    # 12 leader L3 sets (index bits 10/11 are free in the leader rule, slices vary)
    r0 = congruent_lines(sim, 0, LEADER, 8, seed=9)
    reused = r0 + l2_pushers(sim, r0[0], 40, seed=9)
    assert all(is_leader(sim.l3_index(pa)) for pa in reused)
    for _ in range(200):
        for pa in reused:
            sim.access(pa)
        if sim.mode() == "keep":
            break
    assert sim.mode() == "keep"
    assert trial(sim, congruent_lines(sim, 3, FOLLOWER, 1)[0], seed=5) == HIT_L3


def test_drop_relaxes_to_keep_with_follower_traffic_only():
    sim = TigerLakeSim(mode_init=1023, decay_period=32)
    rng = np.random.default_rng(3)
    n = 0
    while sim.mode() == "drop":
        sim.access(int(rng.integers(0, 1 << 30)) << 6 | 0)
        n += 1
        assert n < 200_000
    assert 10_000 < n < 40_000                   # order of the measured ~10,000 accesses


def test_flush_and_contents():
    sim = TigerLakeSim()
    pa = congruent_lines(sim, 2, FOLLOWER, 1)[0]
    trial(sim, pa)
    assert sim.where(pa) == ["L2", "L3"]         # L3 kept its copy on the hit
    c = sim.contents()
    assert pa in c["L2"][sim.l2_set(pa)] and pa in c["L3"][sim.l3_set(pa)]
    sim.flush(pa)
    assert sim.where(pa) == [] and sim.access(pa) == DRAM
