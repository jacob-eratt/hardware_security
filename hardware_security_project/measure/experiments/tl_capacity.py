"""Tiger Lake L3: how many lines of one set can dead lines use, and how many reused lines?

Pushers use only ^0x400 / ^0xC00 (an earlier version used ^0x800 too, which shares the set).

tl_victim.py: after clearing a set (24 fillers, then clflush) and inserting 12 dead lines, ~4.7 are
already gone, oldest first: dead lines behave like a FIFO of ~7-8 places, not 12 ways. Here: clear,
then insert M lines (M = 4..14) and probe them all, with the lines either
  dead  : loaded once and pushed out of L2
  reused: each inserted, then hit (reloaded) and pushed out again, before the next line
  mixed : first 6 reused, then M-6 dead (do dead lines get their own places next to reused ones?)
Prints the average number of the M lines gone, and the gone rate by position.

    python tl_capacity.py [trials] [targets]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import THR, A_SETS

SAFE = (0x400, 0xC00)   # pushers never in the target's L3 set (tl_flip_check.py: ^0x800 is)

MS = [4, 6, 7, 8, 9, 10, 12, 14]


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    ntarg = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    rng = np.random.default_rng(231)
    with L3Engine() as e:
        n = e.npages * 8

        def ins(T, a):
            return [("l", T, a)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]

        for T in [int(t) for t in rng.choice(A_SETS, ntarg, replace=False)]:
            sl = set_of(e.phys(T, np.arange(n)))          # exact set: slice + hashed 12th index bit
            same = np.where(sl == sl[int(rng.integers(n))])[0]
            for kind in ("dead", "reused", "mixed"):
                for M in MS:
                    if kind == "mixed" and M <= 6:
                        continue
                    prog = []
                    for _ in range(trials):
                        pick = [int(a) for a in rng.choice(same, 24 + M, replace=False)]
                        Z, A = pick[:24], pick[24:]
                        for z in Z:
                            prog += ins(T, z)
                        prog += [("f", T, z) for z in Z]
                        for j, a in enumerate(A):
                            prog += ins(T, a)
                            if kind == "reused" or (kind == "mixed" and j < 6):
                                prog += ins(T, a)
                        prog += [("a", T, a) for a in A]
                        prog += [("f", T, a) for a in pick]
                    g = (e.ops(prog, npush=1).reshape(trials, M) >= THR)
                    print(f"set {T:4d} {kind:6s} M={M:2d}: gone {g.sum(1).mean():5.2f} of {M}  (kept {M - g.sum(1).mean():5.2f})   "
                          f"by position {' '.join(f'{v:.1f}' for v in g.mean(0))}", flush=True)


if __name__ == "__main__":
    main()
