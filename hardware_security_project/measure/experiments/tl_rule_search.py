"""Tiger Lake L3: search variants of the in-set rule against the long programs (tl_long_follower.py,
quiet machine) and all eviction traces the current rule fits.

Variant knobs (current rule = M 3, victim left, hit tl, ins tl):
  M      : top age (3 = 2-bit ages, 7 = 3-bit)
  victim : left   = leftmost line at age M
           lru    = least recently touched line at age M
           ins    = earliest inserted line at age M
           clock  = first line at age M from a pointer that moves past each victim
           clock0 = as clock, but the pointer stays at the victim's way
  hit    : tl  = 0, but 1 if the line was at M; 1 while the set has empty ways
           zero = always 0
  ins    : tl  = M-1, but M-2 if the miss needed aging or no line at M is left after it
           fixed = M-1

    python tl_rule_search.py <long npz> [...]  --traces <json> [...]
"""
import itertools
import json
import sys

import numpy as np

from tl_trace_eval import cases

THR = 160
W = 12


class Rule:
    def __init__(self, M=3, victim="left", hit="tl", ins="tl"):
        self.M, self.victim, self.hit, self.ins = M, victim, hit, ins
        self.tag = [None] * W
        self.age = [0] * W
        self.last = [0] * W
        self.tin = [0] * W
        self.ptr = 0
        self.t = 0

    def __contains__(self, x):
        return x in self.tag

    def _noM(self):
        return not any(self.tag[i] is not None and self.age[i] == self.M for i in range(W))

    def lookup(self, x):
        self.t += 1
        if x not in self.tag:
            return False
        i = self.tag.index(x)
        if self.hit == "zero":
            self.age[i] = 0
        elif None in self.tag:
            self.age[i] = 1
        else:
            self.age[i] = 1 if self.age[i] == self.M else 0
        self.last[i] = self.t
        return True

    def access(self, x):
        self.t += 1
        if x in self.tag:
            return
        aged = False
        if None in self.tag:
            i = self.tag.index(None)
        else:
            while self._noM():
                self.age = [min(self.M, a + 1) for a in self.age]
                aged = True
            cand = [j for j in range(W) if self.age[j] == self.M]
            if self.victim == "left":
                i = cand[0]
            elif self.victim == "lru":
                i = min(cand, key=lambda j: self.last[j])
            elif self.victim == "ins":
                i = min(cand, key=lambda j: self.tin[j])
            else:
                i = next(j % W for j in range(self.ptr, self.ptr + W) if self.age[j % W] == self.M)
                self.ptr = (i + 1) % W if self.victim == "clock" else i
        self.tag[i] = x
        self.last[i] = self.tin[i] = self.t
        self.age[i] = self.M - 1
        if self.ins == "tl" and (aged or (None not in self.tag and self._noM())):
            self.age[i] = self.M - 2


def score_long(files, kw):
    ok = n = 0
    okp = {}
    for f in files:
        d = np.load(f)
        for s, lat, fol in zip(d["seq"], d["lat"], d["follower"]):
            S = Rule(**kw)
            pred = []
            for x in s:
                p = S.lookup(int(x))
                if not p:
                    S.access(int(x))
                pred.append(p)
            h = lat < THR
            c = (np.array(pred)[None, :] == h).sum()
            ok += c; n += h.size
    return ok / n


def score_traces(files, kw):
    wrong = tot = 0
    for path in files:
        for name, seq, pres in cases(path):
            S = Rule(**kw)
            for a in seq:
                if not S.lookup(a):
                    S.access(a)
            for nm, p in pres.items():
                if 0.2 < p < 0.8:
                    continue
                wrong += (nm in S) != (p >= 0.5); tot += 1
    return wrong, tot


def main():
    i = sys.argv.index("--traces")
    longf, traces = sys.argv[1:i], sys.argv[i + 1:]
    res = []
    for M, victim, hit, ins in itertools.product((3, 7), ("left", "lru", "ins", "clock", "clock0"), ("tl", "zero"), ("tl", "fixed")):
        kw = dict(M=M, victim=victim, hit=hit, ins=ins)
        a = score_long(longf, kw)
        w, t = score_traces(traces, kw)
        res.append((a, w, kw))
        print(f"M {M} victim {victim:6s} hit {hit:4s} ins {ins:5s}: long programs {a:.4f}   traces wrong {w}/{t}", flush=True)
    res.sort(key=lambda r: -r[0])
    print("best on long programs:")
    for a, w, kw in res[:8]:
        print(f"  {a:.4f}  traces wrong {w}  {kw}")


if __name__ == "__main__":
    main()
