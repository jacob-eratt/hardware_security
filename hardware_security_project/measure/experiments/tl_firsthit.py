"""Tiger Lake L3 keep/drop sampler: does only the FIRST hit on a leader-set line count as keep evidence?

tl_counter3.py: after warming a pool (each line loaded twice), more 'spread' reuse of the same pool
made the later flip to drop easier, not harder. Hypothesis: a hit counts as keep evidence only the
first time a line is hit after entering the L3; later hits add nothing, and evidence decays.
After the warm-up, 120 steps of [item + 4 timed follower trials], item:
  none  : nothing in the leader sets
  repeat: 29 pool lines of one leader set (already hit before) -> repeat hits only
  chain : per leader L2 set a chain of fresh 29-line groups; item k loads new group G_k (which pushes
          G_{k-1} out of L2 into the L3), then reloads G_{k-1}: every line gets exactly one first hit
Prints the follower drop rate per 10 steps.
`margin` mode: S steps (S = 40, 160) of a condition, then a ladder of [16 fresh leader lines + 4 timed
follower trials]; the fresh lines needed to flip to drop measure how much keep evidence is left.

    python tl_firsthit.py [margin] [reps]
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, FLIPS
from tl_counter2 import P

STEPS = 120


class Chain:
    def __init__(self, p):
        self.p, self.prev = p, {}

    def item(self):
        p = p_ = self.p
        b = int(p.rng.choice(p.pool_l2))                      # a leader L2 set
        g = [(int(b ^ p.rng.choice((0,) + FLIPS)), int(x)) for x in p.rng.integers(p.n, size=29)]
        out = [("l", s, x) for s, x in g]
        if b in self.prev:
            out += [("l", s, x) for s, x in self.prev[b]]
        self.prev[b] = g
        return out


def margin(reps):
    rng = np.random.default_rng(141)
    res = {}
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            jobs = [(c, S) for c in ("none", "repeat", "chain") for S in (40, 160)]
            for i in rng.permutation(len(jobs)):
                cond, S = jobs[i]
                p = P(rng, n)
                ch = Chain(p)
                prog = p.warm() + p.ftrials(48, timed=False)
                for _ in range(S):
                    if cond == "repeat":
                        s = int(rng.choice(p.pool_sets)); prog += [("l", s, x) for x in p.pool[s]]
                    elif cond == "chain":
                        prog += ch.item()
                    prog += p.ftrials(4, timed=False)
                for _ in range(60):
                    prog += p.fresh(16) + p.ftrials(4)
                d = (e.ops(prog, npush=1) >= THR).reshape(60, 4).mean(1)
                roll = np.convolve(d, np.ones(3) / 3, "valid")
                idx = np.where(roll >= 0.5)[0]
                f = int(idx[0]) * 16 if len(idx) else 1000
                res.setdefault((cond, S), []).append(f)
                print(f"rep {r} {cond:6s} S={S:3d}: drop after {f if f < 1000 else '>960'} fresh lines   "
                      f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    for (c, S), v in sorted(res.items()):
        print(f"{c:6s} S={S:3d}: median {int(np.median(v))}  all {v}")


def main():
    reps = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 3
    rng = np.random.default_rng(131)
    with L3Engine() as e:
        n = e.npages * 8
        for r in range(reps):
            for cond in rng.permutation(["none", "repeat", "chain"]):
                p = P(rng, n)
                ch = Chain(p)
                prog = p.warm() + p.ftrials(48, timed=False)
                for _ in range(STEPS):
                    if cond == "repeat":
                        s = int(rng.choice(p.pool_sets)); prog += [("l", s, x) for x in p.pool[s]]
                    elif cond == "chain":
                        prog += ch.item()
                    prog += p.ftrials(4)
                d = (e.ops(prog, npush=1) >= THR).reshape(STEPS // 10, 40).mean(1)
                print(f"rep {r} {cond:6s}: drop per 10 steps {' '.join(f'{v:.2f}' for v in d)}", flush=True)


if __name__ == "__main__":
    if "margin" in sys.argv:
        margin(int(sys.argv[-1]) if sys.argv[-1].isdigit() else 4)
    else:
        main()
