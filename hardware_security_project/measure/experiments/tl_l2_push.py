"""Tiger Lake: how many pushers does it take to move a line out of L2 (20-way)?

tl_l2_flip.py: after 28-40 pushers in x's L2 set, x is still an L2 hit ~70% of the time, for every
flip (and not for the 0x200 control alone). Per trial: flush x, load x, P pushers at s ^ 0x400 (same L2
set, other L3 set), each loaded `rep` times, then time x. Also with sets unmasked (bits 9-11 as REST has
them). Prints the latency histogram per case.

    python tl_l2_push.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, REST


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    rng = np.random.default_rng(281)
    with L3Engine() as e:
        n = e.npages * 8
        for mask in (0x1FF, 0x7FF):
            for rep in (1, 2):
                for P in (0, 16, 24, 28, 40, 64, 128):
                    prog = []
                    for _ in range(trials):
                        s = int(rng.choice(REST)) & mask
                        x = int(rng.integers(n))
                        prog += [("f", s, x), ("l", s, x)]
                        for i in rng.integers(n, size=P):
                            prog += [("l", s ^ 0x400, int(i))] * rep
                        prog += [("a", s, x)]
                    v = e.ops(prog, npush=1).astype(int)
                    q = np.percentile(v, [10, 50, 90]).astype(int)
                    print(f"mask {mask:#05x} rep {rep} P={P:3d}: <80 {(v < 80).mean():.2f}  80-159 {((v >= 80) & (v < THR)).mean():.2f}  "
                          f">=160 {(v >= THR).mean():.2f}   p10/50/90 {q[0]}/{q[1]}/{q[2]}", flush=True)


if __name__ == "__main__":
    main()
