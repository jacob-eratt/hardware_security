"""Tiger Lake: does the L2 switch between keeping and dropping an older line under pushers?

tl_l2_push / tl_l2_index: with 64 pushers in x's L2 set, x was still an L2 hit 60-75% in one run and
~9% in the next. One engine call per block of 40 trials (flush x, load x, P=40 pushers at s ^ 0x400,
time x), many blocks in a row: prints the fraction still in L2 per block, to see if it jumps between
two levels (an adaptive L2 insertion policy) or drifts.

    python tl_l2_mode.py [blocks]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import REST


def main():
    blocks = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(301)
    with L3Engine() as e:
        n = e.npages * 8
        out = []
        for b in range(blocks):
            prog = []
            for _ in range(40):
                s = int(rng.choice(REST)) & 0x3FF
                x = int(rng.integers(n))
                prog += [("f", s, x), ("l", s, x)] + [("l", s ^ 0x400, int(i)) for i in rng.integers(n, size=40)] + [("a", s, x)]
            v = e.ops(prog, npush=1).astype(int)
            out.append(((v[:20] < 80).mean(), (v[20:] < 80).mean()))
        print("in L2 per block (first half / second half):")
        print("  ".join(f"{a:.2f}/{b:.2f}" for a, b in out))


if __name__ == "__main__":
    main()
