"""Tiger Lake L3 keep/drop sampler: measure the counter behind the global mode.

Leader ('A') sets always keep L2 victims; fresh never-reused lines in them push all other sets to
drop, reused lines (L3 hits) push them to keep (tl_duel_events.py). Each case is ONE engine call
(the first ~32 trials of a call read keep regardless, so everything that matters sits later):

  up   : [keep-saturate: H0 reuse hits] [N fresh loads in A sets]          [probe]
  down : [warm W] [drop-saturate: F0 fresh loads in A sets] [M reuse hits] [probe]
  relax: [warm W] [drop-saturate: F0 fresh loads]           [K follower trials, no re-read] [probe]

W: 29 fixed lines in each of 2 A-set L2 sets (29 > 20 L2 ways, so cycling W misses L2 and hits L3).
Fresh loads go to the other 14 A L2 sets, so they never evict W. 'scat' spreads them over random A
sets; 'conc' puts 29 in one set before moving on.
Probe: 8 follower trials (flush, load, 28 fresh pushers, timed re-read); mode = fraction dropped.

    python tl_counter.py [reps]
Writes tl_counter.json.
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

FLIPS = (0x400, 0x800, 0xC00)
THR = 160
S = np.arange(4096)
IS_A = (((S >> 5) & 31) == (S & 31)) & ((S & 2) == 0)
A_SETS, REST = S[IS_A], S[~IS_A]
A_L2 = np.unique(A_SETS & 0x3FF)                    # 16 L2 sets


class Prog:
    def __init__(self, rng, n):
        self.rng, self.n = rng, n
        w_l2 = rng.choice(A_L2, 2, replace=False)
        self.W = [(int(b ^ rng.choice((0, 0x400, 0x800, 0xC00))), int(rng.integers(n)))
                  for b in w_l2 for _ in range(29)]
        self.fresh_sets = A_SETS[~np.isin(A_SETS & 0x3FF, w_l2)]

    def hits(self, k):
        out, i = [], 0
        while len(out) < k:
            out.append(("l",) + self.W[i % len(self.W)]); i += 1
        return out

    def fresh(self, k, mode="scat"):
        rng, n = self.rng, self.n
        if mode == "scat":
            return [("l", int(s), int(x)) for s, x in zip(rng.choice(self.fresh_sets, k), rng.integers(n, size=k))]
        out = []
        while len(out) < k:
            s = int(rng.choice(self.fresh_sets))
            out += [("l", s, int(x)) for x in rng.integers(n, size=29)]
        return out[:k]

    def ftrials(self, k, timed=True):
        rng, n = self.rng, self.n
        out = []
        for s in rng.choice(REST, k):
            s, x = int(s), int(rng.integers(n))
            out += [("f", s, x), ("l", s, x)]
            out += [("l", s ^ int(rng.choice(FLIPS)), int(i)) for i in rng.integers(n, size=28)]
            if timed:
                out += [("a", s, x)]
        return out


def probe(e, p, prefix):
    t = e.ops(prefix + p.ftrials(8), npush=1)
    return float((t[-8:] >= THR).mean())


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = np.random.default_rng(51)
    Ns = [0, 16, 32, 64, 96, 128, 192, 256, 384, 512, 1024]
    Ks = [0, 32, 64, 128, 256, 512]
    res = {"up_scat": {}, "up_conc": {}, "down_3k": {}, "down_12k": {}, "relax": {}}
    with L3Engine() as e:
        n = e.npages * 8
        jobs = []
        for r in range(reps):
            jobs += [("up_scat", v) for v in Ns] + [("up_conc", v) for v in Ns]
            jobs += [("down_3k", v) for v in Ns] + [("down_12k", v) for v in Ns] + [("relax", v) for v in Ks]
        for i in rng.permutation(len(jobs)):
            kind, v = jobs[i]
            p = Prog(rng, n)
            warm = p.hits(2 * len(p.W))
            if kind.startswith("up"):
                pre = warm + p.ftrials(48, timed=False) + p.hits(600) + p.fresh(v, kind[3:])
            elif kind.startswith("down"):
                f0 = 3000 if kind == "down_3k" else 12000
                pre = warm + p.ftrials(48, timed=False) + p.fresh(f0) + p.hits(v)
            else:
                pre = warm + p.ftrials(48, timed=False) + p.fresh(3000) + p.ftrials(v, timed=False)
            res[kind].setdefault(str(v), []).append(probe(e, p, pre))
        for kind, d in res.items():
            print(kind, "  ".join(f"{k}:{np.mean(v):.2f}" for k, v in sorted(d.items(), key=lambda kv: int(kv[0]))), flush=True)
    json.dump(res, open("tl_counter.json", "w"))


if __name__ == "__main__":
    main()
