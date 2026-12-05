"""Tiger Lake: a pusher recipe that reliably moves x out of L2 without touching x's L3 set.

tl_l2_mix.py: 40 pushers of one flip leave x in L2 ~60-70%, mixed {0x400,0xC00} ~30%. Sweep P for
mixed safe flips {0x400, 0xC00}, and the same pushers loaded in two passes (second pass re-touches all
P in order, after L1 has lost them). Prints x still in L2 (<80), L3-like (80-159), DRAM-like (>=160).

    python tl_l2_recipe.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, REST


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 120
    rng = np.random.default_rng(321)
    with L3Engine() as e:
        n = e.npages * 8
        for passes in (1, 2):
            for P in (28, 40, 64, 96, 128, 192):
                prog = []
                for _ in range(trials):
                    s = int(rng.choice(REST)) & 0x3FF
                    x = int(rng.integers(n))
                    lines = [(s ^ int(rng.choice((0x400, 0xC00))), int(i)) for i in rng.integers(n, size=P)]
                    prog += [("f", s, x), ("l", s, x)] + [("l", a, b) for a, b in lines] * passes + [("a", s, x)]
                v = e.ops(prog, npush=1).astype(int)
                print(f"passes {passes} P={P:3d}: in L2 {(v < 80).mean():.2f}   L3-like {((v >= 80) & (v < THR)).mean():.2f}   "
                      f"DRAM-like {(v >= THR).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
