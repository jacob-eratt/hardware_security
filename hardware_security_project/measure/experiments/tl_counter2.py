"""Tiger Lake L3 keep/drop sampler: timing-based counter measurements, one engine call per case.

Leader sets (64, see tl_set_sweep.py) always keep L2 victims; fresh lines in them flip all other sets
to drop; ordinary traffic drifts back to keep. The leader sets are split by L2 set: POOL half holds
fixed lines for reuse, FRESH half takes the never-reused lines, so they never evict each other.

  signal : warm pool, 8 fresh items (232 lines) -> drop, then 40 blocks of [16 timed follower trials +
           one condition item]: none | spread (29 pool lines of one random pool set, x4) |
           tight (116 loads cycling 58 pool lines in 2 L2 sets) | rest (116 fresh loads in ordinary sets)
  relax  : D fresh lines (D = 116, 464, 1856, 7424) -> drop, then 60 blocks of 16 follower trials
  thresh : K follower trials of keep (K = 64, 512, 2048), then a ladder of 16 fresh lines + 4 timed
           follower trials per step; flip = first step whose 3-step rolling drop rate >= 0.5

    python tl_counter2.py [signal|relax|thresh ...] [reps]
Writes tl_counter2_<exp>.json.
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine
from tl_counter import THR, FLIPS, REST, A_SETS

A_L2 = np.unique(A_SETS & 0x3FF)


class P:
    def __init__(self, rng, n):
        self.rng, self.n = rng, n
        l2 = rng.permutation(A_L2)
        self.pool_l2, fresh_l2 = l2[:8], l2[8:]
        self.pool_sets = A_SETS[np.isin(A_SETS & 0x3FF, self.pool_l2)]
        self.fresh_sets = A_SETS[np.isin(A_SETS & 0x3FF, fresh_l2)]
        self.pool = {int(s): [int(x) for x in rng.integers(n, size=29)] for s in self.pool_sets}
        w = self.pool_l2[:2]
        self.W = [(int(s), x) for s in self.pool_sets if (s & 0x3FF) in w for x in self.pool[int(s)][:15]][:58]

    def warm(self):
        return [("l", s, x) for _ in range(2) for s, xs in self.pool.items() for x in xs]

    def fresh(self, k):
        out = []
        while len(out) < k:
            s = int(self.rng.choice(self.fresh_sets))
            out += [("l", s, int(x)) for x in self.rng.integers(self.n, size=29)]
        return out[:k]

    def ftrials(self, k, timed=True):
        rng, n, out = self.rng, self.n, []
        for s in rng.choice(REST, k):
            s, x = int(s), int(rng.integers(n))
            out += [("f", s, x), ("l", s, x)]
            out += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
            if timed:
                out += [("a", s, x)]
        return out

    def item(self, cond):
        rng, n = self.rng, self.n
        if cond == "spread":
            out = []
            for _ in range(4):
                s = int(rng.choice(self.pool_sets))
                out += [("l", s, x) for x in self.pool[s]]
            return out
        if cond == "tight":
            return [("l",) + self.W[i % len(self.W)] for i in range(116)]
        if cond == "rest":
            out = []
            for _ in range(4):
                s = int(rng.choice(REST))
                out += [("l", s, int(x)) for x in rng.integers(n, size=29)]
            return out
        return []


def blocks_drop(t, nblk, per):
    return (t[-nblk * per:] >= THR).reshape(nblk, per).mean(1)


def exp_signal(e, rng, n, reps):
    res = {}
    for r in range(reps):
        for cond in rng.permutation(["none", "spread", "tight", "rest"]):
            p = P(rng, n)
            prog = p.warm() + p.ftrials(48, timed=False) + p.fresh(232)
            for _ in range(40):
                prog += p.ftrials(16) + p.item(cond)
            d = blocks_drop(e.ops(prog, npush=1), 40, 16)
            res.setdefault(str(cond), []).append(d.tolist())
            print(f"signal rep {r} {cond:6s}: {''.join(' .:-=+*#%@'[min(9, int(v * 10))] if v > .04 else ' ' for v in d)}  "
                  f"mean 2nd half {d[20:].mean():.2f}", flush=True)
    return res


def exp_relax(e, rng, n, reps):
    res = {}
    for r in range(reps):
        for D in rng.permutation([116, 464, 1856, 7424]):
            p = P(rng, n)
            prog = p.ftrials(48, timed=False) + p.ftrials(256, timed=False) + p.fresh(int(D)) + p.ftrials(60 * 16)
            d = blocks_drop(e.ops(prog, npush=1), 60, 16)
            back = next((i for i in range(len(d) - 2) if d[i:i + 3].mean() < 0.3), None)
            res.setdefault(str(int(D)), []).append(d.tolist())
            print(f"relax  rep {r} D={int(D):5d}: {''.join(' .:-=+*#%@'[min(9, int(v * 10))] if v > .04 else ' ' for v in d)}  "
                  f"back to keep after {back * 16 if back is not None else '>960'} trials", flush=True)
    return res


def exp_thresh(e, rng, n, reps):
    res = {}
    for r in range(reps):
        for K in rng.permutation([64, 512, 2048]):
            p = P(rng, n)
            prog = p.ftrials(48, timed=False) + p.ftrials(int(K), timed=False)
            for _ in range(60):
                prog += p.fresh(16) + p.ftrials(4)
            d = (e.ops(prog, npush=1) >= THR).reshape(60, 4).mean(1)
            roll = np.convolve(d, np.ones(3) / 3, "valid")
            idx = np.where(roll >= 0.5)[0]
            flip = int(idx[0]) * 16 if len(idx) else None
            res.setdefault(str(int(K)), []).append(flip)
            print(f"thresh rep {r} K={int(K):5d}: flip after {flip} fresh lines   "
                  f"{''.join('x' if v >= .5 else '.' for v in d)}", flush=True)
    return res


def main():
    args = sys.argv[1:]
    reps = int(args[-1]) if args and args[-1].isdigit() else 3
    exps = [a for a in args if not a.isdigit()] or ["signal", "relax", "thresh"]
    rng = np.random.default_rng(111)
    with L3Engine() as e:
        n = e.npages * 8
        for x in exps:
            res = {"signal": exp_signal, "relax": exp_relax, "thresh": exp_thresh}[x](e, rng, n, reps)
            json.dump(res, open(f"tl_counter2_{x}.json", "w"))


if __name__ == "__main__":
    main()
