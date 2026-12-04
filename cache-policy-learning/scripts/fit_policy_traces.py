"""Fit replacement rules to measured L2 eviction traces (measure/experiments/eviction_traces.py).

Candidates: the QLRU family exactly as defined by Abel & Reineke (nanoBench, ISPASS'20,
s. V-B2): ages 0..3 per block;
  H_xy  on a hit: age 3 -> x, age 2 -> y, age 1/0 -> 0          (x in 0,1,2; y in 0,1)
  M_m   insertion age m on a miss                              (m in 0..3)
  R0    replace the leftmost block with age 3 (empty locations first, leftmost)
  R1    like R0, but if no block has age 3, replace the leftmost block
  R2    like R0, but fill the RIGHTMOST empty location while the set is not full
  U0    if no block has age 3: every age += 3 - max
  U1    the same, except the block just accessed
  U2    every age += 1;   U3  every age += 1 except the block just accessed
  UMO   the U check only on a miss, before choosing the victim (default: after every access)
plus LRU, FIFO, tree-PLRU, bit-PLRU (MRU) for reference. Each runs from an empty set on
the exact access sequence of every probe (D markers dropped: they do not touch the L2
set) and predicts whether the probed line is resident. Scored on the probes the hardware
answered consistently (>= 75 % of repeats agree); probes that flip are reported apart.

    python scripts/fit_policy_traces.py runs/traces/traces_32.json [runs/traces/traces_517.json]
"""
import itertools
import json
import sys


class QLRU:
    def __init__(self, W, x, y, m, r, u, umo):
        self.W, self.x, self.y, self.m, self.r, self.u, self.umo = W, x, y, m, r, u, umo
        self.line = [None] * W
        self.age = [3] * W
        self.undefined = False

    def _update(self, i):
        valid = [k for k in range(self.W) if self.line[k] is not None]
        if not valid or any(self.age[k] == 3 for k in valid):
            return
        mx = max(self.age[k] for k in valid)
        for k in valid:
            if self.u in ("U1", "U3") and k == i:
                continue
            self.age[k] = min(3, self.age[k] + ((3 - mx) if self.u in ("U0", "U1") else 1))

    def access(self, b):
        if b in self.line:
            i = self.line.index(b)
            a = self.age[i]
            self.age[i] = self.x if a == 3 else (self.y if a == 2 else 0)
        else:
            if self.umo:
                self._update(None)
            empty = [k for k in range(self.W) if self.line[k] is None]
            if empty:
                i = empty[-1] if self.r == "R2" else empty[0]
            else:
                c = [k for k in range(self.W) if self.age[k] == 3]
                if c:
                    i = c[0]
                else:
                    i = 0
                    if self.r != "R1":
                        self.undefined = True
            self.line[i] = b
            self.age[i] = self.m
        if not self.umo:
            self._update(i)

    def resident(self, b):
        return b in self.line


class Simple:
    def __init__(self, W, kind):
        self.W, self.kind = W, kind
        self.line = [None] * W
        self.t = 0
        self.last = [0] * W; self.ins = [0] * W
        self.bits = [0] * (W - 1)            # tree-PLRU
        self.mru = [1] * W                   # bit-PLRU: 1 = candidate
        self.undefined = False

    def _touch(self, i):
        self.last[i] = self.t
        if self.kind == "tree_plru":
            node, lo, hi = 0, 0, self.W
            while hi - lo > 1:
                mid = (lo + hi) // 2
                right = i >= mid
                self.bits[node] = 0 if right else 1          # point away from the accessed half
                node = 2 * node + (2 if right else 1)
                lo, hi = (mid, hi) if right else (lo, mid)
        if self.kind == "bit_plru":
            self.mru[i] = 0
            if all(v == 0 for v in self.mru):
                self.mru = [1] * self.W
                self.mru[i] = 0

    def access(self, b):
        self.t += 1
        if b in self.line:
            self._touch(self.line.index(b))
            return
        empty = [k for k in range(self.W) if self.line[k] is None]
        if empty:
            i = empty[0]
        elif self.kind == "lru":
            i = min(range(self.W), key=lambda k: self.last[k])
        elif self.kind == "fifo":
            i = min(range(self.W), key=lambda k: self.ins[k])
        elif self.kind == "tree_plru":
            node, lo, hi = 0, 0, self.W
            while hi - lo > 1:
                mid = (lo + hi) // 2
                right = self.bits[node] == 1
                node = 2 * node + (2 if right else 1)
                lo, hi = (mid, hi) if right else (lo, mid)
            i = lo
        else:                                                # bit_plru
            i = self.mru.index(1)
        self.line[i] = b
        self.ins[i] = self.t
        self._touch(i)

    def resident(self, b):
        return b in self.line


def candidates(W):
    for x, y, m, r, u, umo in itertools.product((0, 1, 2), (0, 1), (0, 1, 2, 3), ("R0", "R1", "R2"),
                                                ("U0", "U1", "U2", "U3"), (False, True)):
        yield f"QLRU_H{x}{y}_M{m}_{r}_{u}{'_UMO' if umo else ''}", (lambda x=x, y=y, m=m, r=r, u=u, umo=umo:
                                                                    QLRU(W, x, y, m, r, u, umo))
    for k in ("lru", "fifo", "tree_plru", "bit_plru"):
        yield k.upper(), (lambda k=k: Simple(W, k))


def main():
    data = [json.load(open(p)) for p in sys.argv[1:]]
    W = data[0]["W"]
    probes = []
    for d in data:
        R = d["R"]
        for p in d["probes"]:
            tot = p["l2"] + p["dram"]
            if p["l1"] > R / 2 or tot == 0:
                continue
            frac = p["l2"] / tot
            probes.append((tuple(a for a in p["seq"] if a >= 0), p["probe"],
                           True if frac >= 0.75 else False if frac <= 0.25 else None, p["fam"], d["set"]))
    decided = [q for q in probes if q[2] is not None]
    flipping = [q for q in probes if q[2] is None]
    print(f"probes: {len(probes)} ({len(decided)} consistent, {len(flipping)} flipping)")
    results = []
    for name, make in candidates(W):
        wrong = 0; wrong_fam = {}; undefined = False
        cache = {}
        for seq, k, want, fam, s in decided:
            key = (seq, k)
            if key not in cache:
                c = make()
                for b in seq:
                    c.access(b)
                cache[key] = c.resident(k); undefined |= c.undefined
            if cache[key] != want:
                wrong += 1; wrong_fam[fam] = wrong_fam.get(fam, 0) + 1
        results.append((wrong, name, wrong_fam, undefined))
    results.sort(key=lambda z: z[0])
    print("best rules (wrong probes out of the consistent ones):")
    for wrong, name, wf, und in results[:15]:
        print(f"   {wrong:4d} wrong  {name:28s} by family {dict(sorted(wf.items()))}{'  (used an undefined case)' if und else ''}")
    for ref in ("LRU", "FIFO", "TREE_PLRU", "BIT_PLRU"):
        r = next(z for z in results if z[1] == ref)
        print(f"   reference {ref:10s}: {r[0]} wrong {dict(sorted(r[2].items()))}")


if __name__ == "__main__":
    main()
