"""Tiger Lake L3 keep/drop: does drop mode arise in long continuous streams of trials?

The sweep (one program of 4096 trials) flips between keep and drop every few tens of trials; short
probes after other traffic stay in keep. Streams of 2048 timed trials in one program:
  rest  : random non-A sets only
  mixed : random sets over all 4096 (A sets at their natural 1/64 rate), as in the sweep
  fixed : 64 fixed non-A sets, cycled in order
Prints the drop rate per window of 64 trials, for followers only.

    python tl_duel_stream.py [kind ...]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
REST = S[~IS_A]


def main():
    kinds = sys.argv[1:] or ["rest", "mixed", "fixed", "rest", "mixed"]
    rng = np.random.default_rng(12)
    with L3Engine() as e:
        n = e.npages * 8
        fixed = rng.choice(REST, 64, replace=False)
        for kind in kinds:
            if kind == "rest":
                sets = rng.choice(REST, 2048)
            elif kind == "mixed":
                sets = rng.integers(4096, size=2048)
            else:
                sets = np.tile(fixed, 32)
            prog = []
            for s in sets:
                s, x = int(s), int(rng.integers(n))
                prog += [("f", s, x), ("l", s, x)]
                prog += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
                prog += [("a", s, x)]
            d = (e.ops(prog, npush=1) >= THR)[~IS_A[sets]]
            w = d[: len(d) // 64 * 64].reshape(-1, 64).mean(1)
            print(f"{kind:5s} overall {d.mean():.2f}  per 64: {' '.join(f'{v:.2f}'[1:] if v < 1 else '1.0' for v in w)}", flush=True)


if __name__ == "__main__":
    main()
