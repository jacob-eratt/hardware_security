"""Search bit-PLRU reset rules against the crafted traces AND the real random streams.

bit-PLRU (MRU): one bit per way; an access clears the way's bit; victim = a way whose bit
is set; when bits run out they are set again (the "reset"). Textbook bit-PLRU is perfect
on the Celeron's L2 until the first reset and wrong only after it, so only the reset is
varied here:
  trigger  'zero' = when the last set bit is cleared; 'one' = when only one set bit is left
  scope    which bits the reset sets: 'others' (all but the way just accessed), 'all',
           'others2' (all but the way just accessed and the one accessed before it),
           'keepleft' (all but the way just accessed; the bit that was still set stays set)
  search   victim = 'left' (leftmost set bit) or 'rot' (first set bit after the last victim)
  when     'eager' = check after every access; 'lazy' = only on a miss, before choosing
Fills of empty ways: leftmost first (measured). Scored on the consistent trace probes and
on the validation split of the real L2 sub-streams (val only).

    python scripts/fit_bitplru_reset.py --traces runs/traces/traces_32.json runs/traces/traces_517.json \
        --data-dir <..._l2>
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd


class Rule:
    def __init__(self, W, trigger, scope, search, when):
        self.W, self.trigger, self.scope, self.search, self.when = W, trigger, scope, search, when
        self.line = [None] * W
        self.bit = [1] * W
        self.last_victim = -1
        self.prev_acc = -1

    def _need_reset(self):
        n = sum(self.bit)
        return n == 0 if self.trigger == "zero" else n <= 1

    def _reset(self, i):
        keep = [k for k in range(self.W) if self.bit[k] == 1]
        self.bit = [1] * self.W
        if self.scope != "all":
            self.bit[i] = 0
        if self.scope == "others2" and self.prev_acc >= 0:
            self.bit[self.prev_acc] = 0
        if self.scope == "keepleft":
            for k in keep:
                self.bit[k] = 1

    def access(self, b):
        if b in self.line:
            i = self.line.index(b)
            hit = True
        else:
            hit = False
            empty = [k for k in range(self.W) if self.line[k] is None]
            if empty:
                i = empty[0]
            else:
                if self.when == "lazy" and self._need_reset():
                    self._reset(self.prev_acc if self.prev_acc >= 0 else 0)
                cand = [k for k in range(self.W) if self.bit[k] == 1] or list(range(self.W))
                if self.search == "rot":
                    after = [k for k in cand if k > self.last_victim]
                    i = after[0] if after else cand[0]
                else:
                    i = cand[0]
                self.last_victim = i
            self.line[i] = b
        self.bit[i] = 0
        if self.when == "eager" and None not in self.line and self._need_reset():
            self._reset(i)
        self.prev_acc = i
        return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", nargs="+", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ways", type=int, default=16)
    a = ap.parse_args()
    W = a.ways
    probes = []
    for p in a.traces:
        d = json.load(open(p)); R = d["R"]
        for q in d["probes"]:
            tot = q["l2"] + q["dram"]
            if q["l1"] > R / 2 or tot == 0:
                continue
            f = q["l2"] / tot
            if f >= 0.75 or f <= 0.25:
                probes.append((tuple(x for x in q["seq"] if x >= 0), q["probe"], f >= 0.75))
    df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
    df = df[df.split == "val"].reset_index(drop=True)
    S = [list(map(int, x)) for x in df.accesses]
    T = [np.asarray(p) > 0.5 for p in df.p_hit]
    rows = []
    for trigger, scope, search, when in itertools.product(("zero", "one"), ("others", "all", "others2", "keepleft"),
                                                          ("left", "rot"), ("eager", "lazy")):
        wrong = 0
        for seq, k, want in probes:
            r = Rule(W, trigger, scope, search, when)
            for b in seq:
                r.access(b)
            wrong += (k in r.line) != want
        ok = tot = exact = 0
        for s, t in zip(S, T):
            r = Rule(W, trigger, scope, search, when)
            p = np.array([r.access(b) for b in s])
            ok += int((p == t).sum()); tot += len(t); exact += bool((p == t).all())
        rows.append((ok / tot, wrong, exact / len(S), (trigger, scope, search, when)))
    rows.sort(key=lambda z: -z[0])
    print(f"consistent trace probes: {len(probes)}; val streams: {len(S)}")
    print(" val L2 acc | trace probes wrong | val streams fully right | rule (trigger, scope, search, when)")
    for accv, wrong, ex, p in rows[:12]:
        print(f"   {accv:.4f}   {wrong:5d}   {ex:.4f}   {p}")
    base = next(r for r in rows if r[3] == ("zero", "others", "left", "eager"))
    print(f"textbook bit-PLRU: {base[0]:.4f}, {base[1]} wrong probes")


if __name__ == "__main__":
    main()
