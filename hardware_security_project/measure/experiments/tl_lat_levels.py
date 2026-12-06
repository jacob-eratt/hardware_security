"""Tiger Lake: latency of each level, measured directly (the engine's 'a' op, clocks pinned).

  L1   : flush x, load x, time x
  L2   : flush x, load x, 32 lines sharing x's L1 set (PA bits 6-11) but not its L2 set (bits 12-15
         differ), time x
  L2b  : as L2 with 64 such lines
  L3?  : flush x, load x, 64 lines sharing PA bits 6-15 (safe flips), time x  (the usual recipe)
  DRAM : flush x, time x
Prints p5/p25/p50/p75/p95 per case.

    python tl_lat_levels.py [trials]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import REST


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(341)
    with L3Engine() as e:
        n = e.npages * 8
        for case in ("L1", "L2", "L2b", "L3?", "DRAM"):
            prog = []
            for _ in range(trials):
                s = int(rng.choice(REST)) & 0x3FF
                x = int(rng.integers(n))
                if case == "DRAM":
                    prog += [("f", s, x), ("a", s, x)]
                    continue
                prog += [("f", s, x), ("l", s, x)]
                if case in ("L2", "L2b"):
                    k = 32 if case == "L2" else 64
                    hi = rng.integers(1, 16, size=k)                      # bits 12-15 of the per-slice index (bits 6-9 of s)
                    prog += [("l", (s & 0x3F) | (int(h) << 6) | (s & 0xC00), int(i)) for h, i in zip(hi, rng.integers(n, size=k))
                             if ((s & 0x3F) | (int(h) << 6)) != (s & 0x3FF)]
                elif case == "L3?":
                    prog += [("l", s ^ int(rng.choice((0x400, 0xC00))), int(i)) for i in rng.integers(n, size=64)]
                prog += [("a", s, x)]
            v = e.ops(prog, npush=1).astype(int)
            q = np.percentile(v, [5, 25, 50, 75, 95]).astype(int)
            print(f"{case:5s}: p5/25/50/75/95 {' / '.join(map(str, q))}", flush=True)


if __name__ == "__main__":
    main()
