"""Tiger Lake L3: is the ~6-7-way limit of tl_capacity.py foreign data that our clearing cannot evict?

If other, frequently reused data sits in the set and the L3 protects reused lines, dead fillers cannot
push it out, so it keeps ~5 ways. Clear variants before inserting M = 12 dead lines and probing them:
  dead24    : 24 dead fillers, then clflush (as before)
  reused24  : 24 fillers, each inserted, hit and re-inserted twice, then clflush
  reused48  : 48 such fillers
  none      : no clearing
Prints lines kept of 12.

    python tl_clear_check.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, FLIPS, A_SETS


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    rng = np.random.default_rng(241)
    with L3Engine() as e:
        n = e.npages * 8

        def ins(T, a):
            return [("l", T, a)] + [("l", T ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]

        for T in [int(t) for t in rng.choice(A_SETS, 2, replace=False)]:
            sl = slice_of(e.phys(T, np.arange(n)))
            same = np.where(sl == sl[int(rng.integers(n))])[0]
            for clear in ("none", "dead24", "reused24", "reused48"):
                nz = {"none": 0, "dead24": 24, "reused24": 24, "reused48": 48}[clear]
                reps = 1 if clear in ("none", "dead24") else 3
                prog = []
                for _ in range(trials):
                    pick = [int(a) for a in rng.choice(same, nz + 12, replace=False)]
                    Z, A = pick[:nz], pick[nz:]
                    for z in Z:
                        for _ in range(reps):
                            prog += ins(T, z)
                    prog += [("f", T, z) for z in Z]
                    for a in A:
                        prog += ins(T, a)
                    prog += [("a", T, a) for a in A]
                    prog += [("f", T, a) for a in pick]
                g = (e.ops(prog, npush=1).reshape(trials, 12) >= THR)
                print(f"set {T:4d} clear {clear:8s}: kept {12 - g.sum(1).mean():5.2f} of 12   "
                      f"by position {' '.join(f'{v:.1f}' for v in g.mean(0))}", flush=True)


if __name__ == "__main__":
    main()
