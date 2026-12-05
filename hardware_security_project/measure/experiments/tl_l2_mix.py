"""Tiger Lake: pushers of a single flip leave x in L2, mixed flips push it out?

Earlier runs: x stays an L2 hit ~70% after 40 pushers when all pushers use one flip (0x400, 0x800 or
0xC00), but only ~10% when the flips are mixed. Same run, blocks interleaved, P=40:
  f400, fC00, f800        : one flip
  mix2 / mix3             : random choice of {0x400,0xC00} / {0x400,0x800,0xC00}
  half                    : 20 at 0x400 then 20 at 0xC00
  f400_samepage_h         : one flip, pushers spread over h (PA bits 18-20) only within x's page?  (n/a)
Prints x still in L2 (<80).

    python tl_l2_mix.py [rounds]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import REST

CASES = {"f400": (0x400,), "fC00": (0xC00,), "f800": (0x800,), "mix2": (0x400, 0xC00),
         "mix3": (0x400, 0x800, 0xC00), "half": None}


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = np.random.default_rng(311)
    res = {k: [] for k in CASES}
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(rounds):
            for k in rng.permutation(list(CASES)):
                prog = []
                for _ in range(40):
                    s = int(rng.choice(REST)) & 0x3FF
                    x = int(rng.integers(n))
                    if k == "half":
                        fl = [0x400] * 20 + [0xC00] * 20
                    else:
                        fl = [int(rng.choice(CASES[k])) for _ in range(40)]
                    prog += [("f", s, x), ("l", s, x)] + [("l", s ^ f, int(rng.integers(n))) for f in fl] + [("a", s, x)]
                res[k].append((e.ops(prog, npush=1) < 80).mean())
        for k, v in res.items():
            print(f"{k:5s}: x still in L2 {np.mean(v):.2f}   per round {' '.join(f'{a:.2f}' for a in v)}")


if __name__ == "__main__":
    main()
