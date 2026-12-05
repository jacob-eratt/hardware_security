"""Tiger Lake L3 keep/drop duel: can miss traffic in one group of sets swing the followers?

Group A (found by tl_set_sweep): per-slice index bits 5-9 == bits 0-4 and bit 1 == 0 -> always keep.
Membership depends only on index bits 0-9, so a trial's pushers (bit 16/17 flipped) stay inside
its group, and A and non-A traffic never mix.

Phases, one engine process:
  missA    : burst of guaranteed misses (flush, load) in group A sets only
  missRest : same burst in non-A sets only
  idle     : no burst
After each burst, a probe: follower trials on random non-A sets, plus trials on A sets.
If the selector counts misses in leaders, missRest (which hits the unknown group B) should push the
followers toward A's policy (keep), and missA should push them the other way.

    python tl_duel_flip.py [burst] [phase ...]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]


def trials(rng, n, sets, k):
    prog = []
    for s in rng.choice(sets, k):
        s, x = int(s), int(rng.integers(n))
        prog += [("f", s, x), ("l", s, x)]
        prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
        prog += [("a", s, x)]
    return prog


def burst(rng, n, sets, k):
    prog = []
    for s, x in zip(rng.choice(sets, k), rng.integers(n, size=k)):
        prog += [("f", int(s), int(x)), ("l", int(s), int(x))]
    return prog


def main():
    b = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    phases = sys.argv[2:] or ["idle", "missRest", "missRest", "idle", "missA", "missA", "idle", "missRest", "missA"]
    rng = np.random.default_rng(3)
    with L3Engine() as e:
        n = e.npages * 8
        for ph in phases:
            if ph != "idle":
                e.ops(burst(rng, n, A_SETS if ph == "missA" else REST, b), npush=1)
            fol = (e.ops(trials(rng, n, REST, 256), npush=1) >= THR).mean()
            lead = (e.ops(trials(rng, n, A_SETS, 64), npush=1) >= THR).mean()
            print(f"after {ph:8s}: follower drop {fol:.2f}   group-A drop {lead:.2f}", flush=True)


if __name__ == "__main__":
    main()
