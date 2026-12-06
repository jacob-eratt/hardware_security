"""Tiger Lake: latency histograms (60-124 TSC, 4-cycle bins) for L1 / L2 / the usual 'into L3' recipes.

Same cases as tl_lat_levels.py plus the pusher recipes used by the L3 experiments, to set cut points
between L1, L2 and L3 hits.

    python tl_lat_hist.py [trials]
"""
import sys

import os

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import REST

BINS = np.arange(60, 129, 4)

NPUSH = int(os.environ.get("NPUSH", "1"))   # engine helper loads per op; 0 = none (engine >= npush-0 build)


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    rng = np.random.default_rng(351)
    with L3Engine() as e:
        n = e.npages * 8
        print("case          " + " ".join(f"{b:4d}" for b in BINS[:-1]) + "   >=128")
        for case in ("L1", "L2_64", "push28_all", "push64_safe", "group32x4", "group32x4_l1"):
            prog = []
            for _ in range(trials):
                s = int(rng.choice(REST)) & 0x3FF
                x = int(rng.integers(n))
                prog += [("f", s, x), ("l", s, x)]
                if case == "L2_64":
                    for h, i in zip(rng.integers(1, 16, size=64), rng.integers(n, size=64)):
                        prog.append(("l", (s & 0x3F) | (int(h) << 6), int(i)))
                elif case == "push28_all":
                    prog += [("l", s ^ int(rng.choice((0x400, 0x800, 0xC00))), int(i)) for i in rng.integers(n, size=28)]
                elif case == "push64_safe":
                    prog += [("l", s ^ int(rng.choice((0x400, 0xC00))), int(i)) for i in rng.integers(n, size=64)]
                elif case.startswith("group32x4"):
                    G = [(s ^ int(rng.choice((0x400, 0xC00))), int(i)) for i in rng.integers(n, size=32)]
                    prog += [("l", a, b) for a, b in G] * 4
                    if case.endswith("_l1"):                       # then 64 lines in x's L1 set only
                        for h, i in zip(rng.integers(1, 16, size=64), rng.integers(n, size=64)):
                            prog.append(("l", (s & 0x3F) | (int(h) << 6), int(i)))
                prog += [("a", s, x)]
            v = e.ops(prog, npush=NPUSH).astype(int)
            h, _ = np.histogram(v, BINS)
            print(f"{case:13s} " + " ".join(f"{c / trials:4.2f}" for c in h) + f"   {(v >= 128).mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
