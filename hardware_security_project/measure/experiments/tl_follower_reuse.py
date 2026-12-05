"""Tiger Lake L3 keep/drop counter: does reuse in OTHER (follower) sets feed the counter?

tl_decay.py: 160 follower trials WITHOUT re-read wiped the keep margin; tl_weights.py: 400 follower
trials WITH re-read did not. The only difference is the re-read of x (an L3 hit on a kept follower
line). After the warm-up (saturated keep), N follower trials of one kind, then a ladder of
[16 fresh leader lines + 4 timed follower trials]; fresh lines to flip = remaining margin.
  noread : flush x, load x, 28 pushers
  reread : same + re-read x (untimed load)
  reread2: same + re-read x twice
  none   : no follower trials

    python tl_follower_reuse.py [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, FLIPS, REST
from tl_counter2 import P


def trials(p, k, rereads):
    out = []
    for s in p.rng.choice(REST, k):
        s, x = int(s), int(p.rng.integers(p.n))
        out += [("f", s, x), ("l", s, x)]
        out += [("l", s ^ int(p.rng.choice(FLIPS)), int(i)) for i in p.rng.integers(p.n, size=28)]
        out += [("l", s, x)] * rereads
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = np.random.default_rng(171)
    res = {}
    with L3Engine() as e:
        n = e.npages * 8
        jobs = [("none", 0, 0)] + [(k, N, rr) for N in (160, 640) for k, rr in (("noread", 0), ("reread", 1), ("reread2", 2))]
        for r in range(reps):
            for i in rng.permutation(len(jobs)):
                kind, N, rr = jobs[i]
                p = P(rng, n)
                prog = p.warm() + p.ftrials(48, timed=False) + (trials(p, N, rr) if N else [])
                for _ in range(60):
                    prog += p.fresh(16) + p.ftrials(4)
                d = (e.ops(prog, npush=1) >= THR)[-240:].reshape(60, 4).mean(1)
                roll = np.convolve(d, np.ones(3) / 3, "valid")
                idx = np.where(roll >= 0.5)[0]
                f = int(idx[0]) * 16 if len(idx) else 1000
                res.setdefault(f"{kind}-{N}", []).append(f)
                print(f"rep {r} {kind:7s} N={N:3d}: drop after {f if f < 1000 else '>960'} fresh lines   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    for k, v in sorted(res.items()):
        print(f"{k:12s}: median {int(np.median(v))}  all {v}")


if __name__ == "__main__":
    main()
