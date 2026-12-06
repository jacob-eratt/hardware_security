"""Tiger Lake L3: search the QLRU family (2-bit ages, notation after Abel & Reineke) on the long programs
(tl_long_follower.py) and the eviction traces.

Knobs:
  hit   : (h0, h1, h2, h3) new age after a hit on a line of age 0..3 (current rule: 0, 0, 0, 1)
  fillh : age after a hit while the set has empty ways ("1" = always 1, as now; "map" = as hit)
  ins   : insertion age: 1, 2, or "tl" (2, but 1 if the miss needed aging or no age-3 line is left)
  U     : when lines age (all +1, saturating, until some line is 3):
          pre       before choosing a victim (current)
          post      after an insertion, all lines but the new one, until one of them is 3
          postall   after an insertion, all lines, until one is 3
          pre+post  both
          pre+hitage / pre+hitageall   current miss handling; after a HIT, age the other lines (or all)
                    until one is 3 (needs posthit)
  victim: leftmost age-3 line

    python tl_qlru_search.py <long npz> [...] --traces <json> [...] [--post | --hitage] [--l2aware]
    --l2aware: accesses answered at L2 speed (< 88 cycles) are taken as never reaching the L3
"""
import itertools
import sys

import numpy as np

from tl_trace_eval import cases

THR = 160
W = 12


class Q:
    def __init__(self, hit=(0, 0, 0, 1), fillh="1", ins="tl", U="pre", postfill=False, posthit=False):
        self.hit, self.fillh, self.ins, self.U = hit, fillh, ins, U
        self.postfill, self.posthit = postfill, posthit
        self.tag = [None] * W
        self.age = [0] * W

    def __contains__(self, x):
        return x in self.tag

    def _has3(self, excl=None):
        return any(self.tag[i] is not None and self.age[i] == 3 and i != excl for i in range(W))

    def lookup(self, x):
        if x not in self.tag:
            return False
        i = self.tag.index(x)
        if None in self.tag and self.fillh == "1":
            self.age[i] = 1
        else:
            self.age[i] = self.hit[self.age[i]]
        if self.posthit and ("post" in self.U or "hitage" in self.U):
            self._post(i)
        return True

    def _post(self, i):
        if None in self.tag and not self.postfill:
            return
        excl = None if ("postall" in self.U or self.U.endswith("hitageall")) else i
        for _ in range(4):
            if self._has3(excl):
                break
            self.age = [min(3, a + 1) if (j != excl and self.tag[j] is not None) else a for j, a in enumerate(self.age)]

    def access(self, x):
        if x in self.tag:
            return
        aged = False
        if None in self.tag:
            i = self.tag.index(None)
        else:
            if "pre" in self.U:
                while not self._has3():
                    self.age = [min(3, a + 1) for a in self.age]
                    aged = True
            c = [j for j in range(W) if self.age[j] == 3]
            i = c[0] if c else min(range(W), key=lambda j: -self.age[j])
        self.tag[i] = x
        self.age[i] = 2                                    # the victim's old age must not count below
        if self.ins == "tl":
            self.age[i] = 1 if (aged or (None not in self.tag and not self._has3())) else 2
        else:
            self.age[i] = self.ins
        if "post" in self.U:
            self._post(i)


def preds(seq, kw):
    S = Q(**kw)
    out = []
    for x in seq:
        p = S.lookup(x)
        if not p:
            S.access(x)
        out.append(p)
    return np.array(out)


def score_long(data, kw):
    ok = n = 0
    if L2AWARE:
        return score_long_l2(data, kw)
    for s, h, _ in data:
        ok += (preds(s, kw)[None, :] == h).sum(); n += h.size
    return ok / n


L2LAT = 88


def score_long_l2(data, kw):
    """Per run: an access answered at L2 speed never reached the L3 (no lookup, no state change) and
    is not scored; the rest are scored against the model run on what the L3 saw."""
    ok = n = 0
    for s, h, lat in data:
        for r in range(lat.shape[0]):
            S = Q(**kw)
            for t, x in enumerate(s):
                if lat[r, t] < L2LAT:
                    continue
                p = S.lookup(x)
                if not p:
                    S.access(x)
                ok += p == h[r, t]; n += 1
    return ok / n


def score_traces(tc, kw):
    wrong = tot = 0
    for name, seq, pres in tc:
        S = Q(**kw)
        for a in seq:
            if not S.lookup(a):
                S.access(a)
        for nm, p in pres.items():
            if 0.2 < p < 0.8:
                continue
            wrong += (nm in S) != (p >= 0.5); tot += 1
    return wrong, tot


L2AWARE = "--l2aware" in sys.argv


def main():
    i = sys.argv.index("--traces")
    data = []
    for f in sys.argv[1:i]:
        d = np.load(f)
        data += [([int(x) for x in s], lat < THR, lat) for s, lat in zip(d["seq"], d["lat"])]
    tc = [c for p in sys.argv[i + 1:] if not p.startswith("--") for c in cases(p)]
    res = []
    hits = [(0, h1, h2, h3) for h1 in (0, 1) for h2 in (0, 1, 2) for h3 in (0, 1, 2) if h1 <= 1]
    grid = [dict(hit=hit, fillh=fillh, ins=ins, U=U) for hit, fillh, ins, U in
            itertools.product(hits, ("1", "map"), ("tl", 1, 2), ("pre", "post", "postall", "pre+post", "pre+postall"))]
    if "--hitage" in sys.argv:                     # round 3: current miss handling + aging after hits only
        grid = [dict(hit=hit, fillh=fillh, ins=ins, U=U, postfill=pf, posthit=True) for hit, fillh, ins, U, pf in
                itertools.product(hits, ("1", "map"), ("tl", 1, 2), ("pre+hitage", "pre+hitageall"), (False, True))]
    elif "--post" in sys.argv:                       # round 2: around the post-aging family
        grid = [dict(hit=hit, fillh=fillh, ins=ins, U=U, postfill=pf, posthit=ph) for hit, fillh, ins, U, pf, ph in
                itertools.product(hits, ("1", "map"), (1, 2, "tl"), ("post", "postall", "pre+post", "pre+postall"), (False, True), (False, True))]
    for kw in grid:
        a = score_long(data, kw)
        w, t = score_traces(tc, kw)
        res.append((a, w, kw))
    res.sort(key=lambda r: -r[0])
    print(f"current rule: long {score_long(data, {}):.4f}, traces wrong {score_traces(tc, {})[0]}/{t}")
    print("best on long programs:")
    for a, w, kw in res[:15]:
        print(f"  {a:.4f}  traces wrong {w:4d}  {kw}")
    print("best on traces:")
    for a, w, kw in sorted(res, key=lambda r: (r[1], -r[0]))[:10]:
        print(f"  {a:.4f}  traces wrong {w:4d}  {kw}")


if __name__ == "__main__":
    main()


class Q2:
    """Generalised family: umiss pre/post aging around a miss; uhit post aging after hits (or none);
    ins_norm = insertion age, ins_trig = insertion age when this miss causes an aging step (before or
    after the insertion); aging steps exclude the accessed line when excl; hit map; fill handling."""

    def __init__(self, hit=(0, 0, 0, 1), fillh="1", umiss="pre", uhit="none", ins_norm=2, ins_trig=1,
                 postfill=False, excl=True):
        self.hit, self.fillh, self.umiss, self.uhit = hit, fillh, umiss, uhit
        self.ins_norm, self.ins_trig, self.postfill, self.excl = ins_norm, ins_trig, postfill, excl
        self.tag = [None] * W
        self.age = [0] * W

    def __contains__(self, x):
        return x in self.tag

    def _has3(self, ex=None):
        return any(self.tag[j] is not None and self.age[j] == 3 and j != ex for j in range(W))

    def _age_until3(self, ex):
        n = 0
        while not self._has3(ex) and n < 4:
            self.age = [min(3, a + 1) if (j != ex and self.tag[j] is not None) else a for j, a in enumerate(self.age)]
            n += 1
        return n > 0

    def lookup(self, x):
        if x not in self.tag:
            return False
        i = self.tag.index(x)
        full = None not in self.tag
        self.age[i] = 1 if (not full and self.fillh == "1") else self.hit[self.age[i]]
        if self.uhit == "post" and (full or self.postfill):
            self._age_until3(i if self.excl else None)
        return True

    def access(self, x):
        if x in self.tag:
            return
        trig = False
        if None in self.tag:
            i = self.tag.index(None)
        else:
            if self.umiss == "pre":
                trig = self._age_until3(None)
            i = next(j for j in range(W) if self.age[j] == 3) if self._has3() else max(range(W), key=lambda j: (self.age[j], -j))
        self.tag[i] = x
        self.age[i] = self.ins_norm
        full = None not in self.tag
        if full or self.postfill:
            if not self._has3(i):                       # this miss causes an aging step after it
                trig = True
                if self.umiss == "post":
                    self._age_until3(i if self.excl else None)
                elif full:
                    pass                                # 'pre' world: the current rule's "no age-3 left" case
        if trig and (full or self.postfill):
            self.age[i] = self.ins_trig


def search_q2(data, tc):
    hits = [(0, h1, h2, h3) for h1 in (0, 1) for h2 in (0, 1, 2) for h3 in (0, 1, 2)]
    res = []
    global Q
    Q1 = Q
    for hit, fillh, um, uh, inn, itr, pf, ex in itertools.product(hits, ("1", "map"), ("pre", "post"), ("none", "post"),
                                                               (1, 2), (1, 2), (False, True), (True, False)):
        kw = dict(hit=hit, fillh=fillh, umiss=um, uhit=uh, ins_norm=inn, ins_trig=itr, postfill=pf, excl=ex)
        Q = Q2
        a = score_long(data, kw)
        w, t = score_traces(tc, kw)
        Q = Q1
        res.append((a, w, kw))
    return res


if __name__ == "__main__" and "--q2" in sys.argv:
    pass
