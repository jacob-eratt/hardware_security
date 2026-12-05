"""Tiger Lake L3 keep/drop sampler: step the counter and find the flip points.

tl_epoch.py: a burst of fresh lines in leader sets flips followers to drop on the very next trial;
tl_counter.py: after 600 reuse hits in leader sets, even 1024 fresh lines do not flip. So: a saturating
counter that hits and fresh fills move in opposite directions. One engine call per run:
  warm W, 48 untimed follower trials (start-of-call transient)
  H reuse hits on W (push toward keep)
  ladder up  : 120 x [32 fresh loads in leader sets, 4 timed follower trials]
  ladder down: 120 x [32 reuse hits on W,             4 timed follower trials]
Flip point = first step whose 3-step rolling drop rate crosses 0.5.

    python tl_ladder.py [reps]
Writes tl_ladder.json.
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, Prog

STEPS, B = 120, 32


def flip(d, up):
    r = np.convolve(d, np.ones(3) / 3, "valid")
    idx = np.where(r >= 0.5)[0] if up else np.where(r < 0.5)[0]
    return int(idx[0]) * B if len(idx) else None


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(61)
    out = []
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            for H in rng.permutation([0, 300, 1000, 3000, 8000]):
                p = Prog(rng, n)
                prog = p.hits(2 * len(p.W)) + p.ftrials(48, timed=False) + p.hits(int(H))
                for _ in range(STEPS):
                    prog += p.fresh(B) + p.ftrials(4)
                for _ in range(STEPS):
                    prog += p.hits(B) + p.ftrials(4)
                t = e.ops(prog, npush=1)
                d = (t >= THR).reshape(2 * STEPS, 4).mean(1)
                up, dn = flip(d[:STEPS], True), flip(d[STEPS:], False)
                out.append({"H": int(H), "up": up, "down": dn, "d": d.tolist()})
                print(f"rep {r} H={int(H):5d}: fresh to flip to drop {up}, then hits to flip back {dn}   "
                      f"up {''.join('x' if v >= .5 else '.' for v in d[:STEPS])}  down {''.join('x' if v >= .5 else '.' for v in d[STEPS:])}",
                      flush=True)
    json.dump(out, open("tl_ladder.json", "w"))


if __name__ == "__main__":
    main()
