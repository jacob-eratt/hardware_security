"""Tiger Lake: do pushers at index ^0x800 (PA bit 17) push a line out of L2?

tl_drop_is_bypass.py: after 28 pushers at s ^ 0x800 the target is still an L2 hit ~60-85% of the time,
while ^0x400 / ^0xC00 pushers leave it in L2 only ~10-20%. Per trial: flush x, load x, load P pushers
at s ^ flip, time x. Flips: 0x200 (PA bit 15, another L2 set: control, x should stay in L2), 0x400,
0x800, 0xC00. For 0x800, pushers also split by slice (same slice as x / other slices).
Prints the fraction of L2-like (<80), L3-like (80-159) and DRAM-like (>=160) probes.

    python tl_l2_flip.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, slice_of
from tl_counter import THR, REST


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(271)
    with L3Engine() as e:
        n = e.npages * 8
        cases = [(f, P, "any") for P in (28, 40) for f in (0x200, 0x400, 0x800, 0xC00)]
        cases += [(0x800, 28, "same"), (0x800, 28, "other")]
        for flip, P, sl in cases:
            prog = []
            for _ in range(trials):
                s = int(rng.choice(REST)) & 0x1FF       # keep bits 9-11 clear so all flips stay in range
                x = int(rng.integers(n))
                if sl == "any":
                    idx = rng.integers(n, size=P)
                else:
                    sx = slice_of(e.phys(s, [x]))[0]
                    cand = slice_of(e.phys(s ^ flip, np.arange(n)))
                    pool = np.where(cand == sx)[0] if sl == "same" else np.where(cand != sx)[0]
                    idx = rng.choice(pool, P)
                prog += [("f", s, x), ("l", s, x)] + [("l", s ^ flip, int(i)) for i in idx] + [("a", s, x)]
            v = e.ops(prog, npush=1).astype(int)
            print(f"flip {flip:#05x} P={P} pushers {sl:5s}: L2-like {(v < 80).mean():.2f}  "
                  f"L3-like {((v >= 80) & (v < THR)).mean():.2f}  DRAM-like {(v >= THR).mean():.2f}   median {int(np.median(v))}", flush=True)


if __name__ == "__main__":
    main()
