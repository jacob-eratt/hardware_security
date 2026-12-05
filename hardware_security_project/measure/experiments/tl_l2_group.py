"""Tiger Lake: evict x from L2 with a small pusher group touched over several rounds.

tl_l2_recipe.py: random one-shot pushers (up to 192) leave x in L2 ~25%: like an RRIP L2 whose fresh
fills keep replacing each other in one way. Here a group G of g lines in x's L2 set is loaded R rounds
in order (g > 12 so L1 misses every time and the L2 sees each access). Groups:
  safe  : index s ^ 0x400 / s ^ 0xC00, random slice
  s0oth : identical index s (PA bits 6-17 equal), slices other than x's (never x's L3 set)
Prints x still in L2 (<80), L3-like, DRAM-like.

    python tl_l2_group.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, REST


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng = np.random.default_rng(331)
    with L3Engine() as e:
        n = e.npages * 8
        for kind in ("safe", "s0oth"):
            for g, R in ((24, 1), (24, 2), (24, 4), (32, 2), (32, 4), (40, 3)):
                prog = []
                for _ in range(trials):
                    s = int(rng.choice(REST)) & 0x3FF
                    x = int(rng.integers(n))
                    if kind == "safe":
                        G = [(s ^ int(rng.choice((0x400, 0xC00))), int(i)) for i in rng.integers(n, size=g)]
                    else:
                        sl = slice_of(e.phys(s, np.arange(n)))
                        pool = np.where(sl != sl[x])[0]
                        G = [(s, int(i)) for i in rng.choice(pool, g, replace=False)]
                    prog += [("f", s, x), ("l", s, x)] + [("l", a, b) for a, b in G] * R + [("a", s, x)]
                v = e.ops(prog, npush=1).astype(int)
                print(f"{kind:5s} g={g} R={R}: in L2 {(v < 80).mean():.2f}   L3-like {((v >= 80) & (v < THR)).mean():.2f}   "
                      f"DRAM-like {(v >= THR).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
