"""Tiger Lake L3 keep/drop counter: is drop evidence counted at insertion, or when an UNREUSED line is
evicted from a leader set?

After the warm-up (pool lines inserted and hit once: saturated keep; the pool sets are full of
reused lines), Z fresh lines go either into the POOL sets (each pushes out a reused line, if the
L3 evicts old pool lines) or into the FRESH sets (full of never-reused lines from earlier fills).
The FRESH sets are pre-filled with 1600 never-reused lines BEFORE the warm-up, so both start full.
Then the usual ladder [16 fresh lines into the FRESH sets + 4 timed follower trials]; the margin
left = fresh lines to flip. Insertion counting: same margin for both targets. Eviction-of-unreused
counting: the pool target eats much less margin.

    python tl_evict_vs_insert.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, FLIPS
from tl_counter2 import P


def fresh_in(p, sets, k):
    out = []
    while len(out) < k:
        s = int(p.rng.choice(sets))
        out += [("l", s, int(x)) for x in p.rng.integers(p.n, size=29)]
    return out[:k]


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    rng = np.random.default_rng(201)
    res = {}
    with L3Engine() as e:
        n = e.npages * 8
        jobs = [("none", 0)] + [(t, z) for t in ("pool", "fresh") for z in (150, 300)]
        for r in range(reps):
            for i in rng.permutation(len(jobs)):
                target, Z = jobs[i]
                p = P(rng, n)
                prog = fresh_in(p, p.fresh_sets, 1600) + p.warm() + p.ftrials(48, timed=False)
                if Z:
                    prog += fresh_in(p, p.pool_sets if target == "pool" else p.fresh_sets, Z)
                for _ in range(60):
                    prog += p.fresh(16) + p.ftrials(4)
                d = (e.ops(prog, npush=1) >= THR)[-240:].reshape(60, 4).mean(1)
                roll = np.convolve(d, np.ones(3) / 3, "valid")
                idx = np.where(roll >= 0.5)[0]
                f = int(idx[0]) * 16 if len(idx) else 1000
                res.setdefault(f"{target}-{Z}", []).append(f)
                print(f"rep {r} {target:5s} Z={Z:3d}: margin left {f if f < 1000 else '>960'} fresh lines   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    for k, v in sorted(res.items()):
        print(f"{k:10s}: median {int(np.median(v))}  all {v}")


if __name__ == "__main__":
    main()
