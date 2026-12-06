"""Tiger Lake: does the drop recipe (fresh leader lines between follower trials) need the engine's
helper loads? Follower trials (safe pushers, timed) with 4 groups of 29 fresh leader lines per 29
trials (drop drive) or none (control), run with npush 1 and npush 0, interleaved. Prints the
follower drop rate after the first 60 trials.

    python tl_drop_npush.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, REST
from tl_counter2 import P

SAFE = (0x400, 0xC00)


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rng = np.random.default_rng(411)
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            for npush in (1, 0):
                for drive in ("drop", "none"):
                    p = P(rng, n)
                    prog = []
                    for _ in range(12):
                        for _ in range(29):
                            s, x = int(rng.choice(REST)), int(rng.integers(n))
                            prog += [("f", s, x), ("l", s, x)]
                            prog += [("l", s ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]
                            prog += [("a", s, x)]
                        if drive == "drop":
                            prog += p.fresh(4 * 29)
                    t = e.ops(prog, npush=npush) >= THR
                    print(f"rep {r} npush {npush} drive {drive:4s}: follower dropped {t[60:].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
