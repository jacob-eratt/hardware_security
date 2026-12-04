"""Fit replacement rules to EXACT eviction sequences (streams touching exactly W+1 lines; see
scripts/exact_victims.py). Train/val splits only.

Each candidate runs along the true history: at every replacement decision its own pick is
recorded, then the TRUE victim's way is applied, so every decision is judged from the true
state (the candidate's bookkeeping rebuilt from the true history). Way names follow fill
order (empty ways filled leftmost); "mirror" candidates read the ways right to left, which
covers hardware that fills (and tie-breaks) from the other end.

Candidates: the QLRU family of Abel & Reineke (nanoBench, ISPASS'20, s. V-B2; definitions as
in scripts/fit_policy_traces.py: H_xy, M_m, R0/R1, U0..U3, UMO), bit-PLRU (textbook and
reset-all), LRU. Score = share of decisions where the pick equals the true victim, also by
decision depth. Search on --search streams, then the best 12 on all of them.

    PYTHONPATH=src python scripts/fit_exact_victims.py --data-dir D [--search 120] [--jobs 8]
"""
import argparse
import itertools
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

BK = (0, 10, 30, 100, 300, 10 ** 9)


def exact_history(a, hit, W):
    """[(line, true way, is_decision)] for a W+1-line stream, cut at the last known victim; None if not exact."""
    a = a.tolist(); hit = hit.tolist(); T = len(a)
    nxt = [None] * T; nm = None
    for t in range(T - 1, -1, -1):
        nxt[t] = nm
        if not hit[t]:
            nm = t
    way = [None] * W; pos = {}; out = []
    for t, b in enumerate(a):
        if hit[t]:
            if b not in pos:
                return None
            out.append((b, pos[b], False)); continue
        if b in pos:
            return None
        if None in way:
            w = way.index(None); dec = False
        else:
            if nxt[t] is None:
                break
            v = a[nxt[t]]
            if v not in pos:
                return None
            w = pos[v]; del pos[v]; dec = True
        way[w] = b; pos[b] = w
        out.append((b, w, dec))
    return out


class QLRU:
    def __init__(self, W, x, y, m, r, u, umo):
        self.W, self.x, self.y, self.m, self.r, self.u, self.umo = W, x, y, m, r, u, umo
        self.line = [None] * W; self.age = [3] * W

    def _update(self, i):
        valid = [k for k in range(self.W) if self.line[k] is not None]
        if not valid or any(self.age[k] == 3 for k in valid):
            return
        mx = max(self.age[k] for k in valid)
        for k in valid:
            if self.u in ("U1", "U3") and k == i:
                continue
            self.age[k] = min(3, self.age[k] + ((3 - mx) if self.u in ("U0", "U1") else 1))

    def pick(self, order):
        if self.umo:
            self._update(None)
        for k in order:
            if self.age[k] == 3:
                return k
        return order[0]                       # R1 (and the undefined R0 case): R0 and R1 pick alike
                                              # here, so a fitted "R0" is nanoBench's R1

    def apply(self, b, w, miss):
        if not miss:
            a = self.age[w]
            self.age[w] = self.x if a == 3 else (self.y if a == 2 else 0)
        else:
            self.line[w] = b; self.age[w] = self.m
        if not self.umo:
            self._update(w)


class BitPLRU:
    def __init__(self, W, reset_all):
        self.W, self.reset_all = W, reset_all
        self.c = [True] * W

    def pick(self, order):
        for k in order:
            if self.c[k]:
                return k
        return order[0]

    def apply(self, b, w, miss):
        self.c[w] = False
        if not any(self.c):
            self.c = [True] * self.W
            if not self.reset_all:
                self.c[w] = False


class LRU:
    def __init__(self, W):
        self.last = [-1] * W; self.t = 0

    def pick(self, order):
        return min(order, key=lambda k: self.last[k])

    def apply(self, b, w, miss):
        self.t += 1; self.last[w] = self.t


def candidates(W):
    for x, y, m, r, u, umo, mir in itertools.product((0, 1, 2), (0, 1), (0, 1, 2, 3), ("R0", "R1"),
                                                     ("U0", "U1", "U2", "U3"), (False, True), (False, True)):
        yield (f"QLRU_H{x}{y}_M{m}_{r}_{u}{'_UMO' if umo else ''}{'_mirror' if mir else ''}",
               ("q", (x, y, m, r, u, umo), mir))
    for ra, mir in itertools.product((False, True), (False, True)):
        yield f"BITPLRU_{'resetall' if ra else 'textbook'}{'_mirror' if mir else ''}", ("b", ra, mir)
    yield "LRU", ("l", None, False)


def make(spec, W):
    k, p, _ = spec
    return QLRU(W, *p) if k == "q" else BitPLRU(W, p) if k == "b" else LRU(W)


def score(args):
    name, spec, hists, W = args
    order = list(range(W - 1, -1, -1)) if spec[2] else list(range(W))
    ok = np.zeros(len(BK) - 1); n = np.zeros(len(BK) - 1); first = []
    for h in hists:
        c = make(spec, W); k = 0; ff = None
        for b, w, dec in h:
            if dec:
                p = c.pick(order)
                j = next(i for i in range(len(BK) - 1) if BK[i] <= k < BK[i + 1])
                n[j] += 1; ok[j] += p == w
                if p != w and ff is None:
                    ff = k
                k += 1
                c.apply(b, w, True)
            else:                                      # a hit, or a fill into an empty way
                c.apply(b, w, isinstance(c, QLRU) and c.line[w] != b)
        first.append(ff)
    return name, ok, n, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--ways", type=int, default=16)
    ap.add_argument("--search", type=int, default=120)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if "test" in a.splits:
        raise SystemExit("no test split here")
    W = a.ways
    df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
    df = df[df.split.isin(a.splits)].reset_index(drop=True)
    hists = []
    for acc, ph in zip(df.accesses, df.p_hit):
        acc = np.asarray(acc); ph = np.asarray(ph)
        if len(set(acc.tolist())) != W + 1 or (np.abs(2 * ph - 1) < 0.5).any():
            continue
        h = exact_history(acc, ph > 0.5, W)
        if h is not None:
            hists.append(h)
    print(f"exact W+1-line streams: {len(hists)}, decisions {sum(d for h in hists for _, _, d in h)}")
    cands = list(candidates(W))
    sub = hists[:a.search]
    with Pool(a.jobs) as pool:
        res = pool.map(score, [(nm, sp, sub, W) for nm, sp in cands], chunksize=8)
    res.sort(key=lambda r: -r[1].sum() / r[2].sum())
    print(f"search on {len(sub)} streams; best rules (share of decisions where the pick is the true victim):")
    for nm, ok, n, _ in res[:12]:
        print(f"   {ok.sum() / n.sum():.4f}  {nm}")
    keep = [c for c in cands if c[0] in {r[0] for r in res[:12]} or not c[0].startswith("QLRU")]
    with Pool(a.jobs) as pool:
        full = pool.map(score, [(nm, sp, hists, W) for nm, sp in keep], chunksize=1)
    full.sort(key=lambda r: -r[1].sum() / r[2].sum())
    labels = [f"{lo}-{hi if hi < 10 ** 9 else 'end'}" for lo, hi in zip(BK[:-1], BK[1:])]
    print(f"\nall {len(hists)} streams, by decision depth:   all     " + "  ".join(f"{s:>8}" for s in labels)
          + "   streams with no wrong pick")
    out = {}
    for nm, ok, n, first in full:
        clean = sum(f is None for f in first)
        print(f"   {nm:34s} {ok.sum() / n.sum():.4f}  " + "  ".join(
            f"{(o / m if m else float('nan')):8.4f}" for o, m in zip(ok, n)) + f"   {clean}/{len(first)}")
        out[nm] = {"acc": float(ok.sum() / n.sum()), "by_depth": dict(zip(labels, (ok / np.maximum(n, 1)).tolist())),
                   "n_by_depth": dict(zip(labels, n.tolist())), "streams_clean": clean}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
