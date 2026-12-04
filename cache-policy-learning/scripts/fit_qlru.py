"""Search the QLRU / RRIP-style family of replacement rules for the one that matches the
real L2 labels. VALIDATION split only (search on a subset, confirm the best on all of val).

Every line holds a 2-bit age (0..3). Parameters:
  h3, hl  age after a HIT: h3 if the line's age was 3, hl otherwise ("dec" = age-1, floor 0)
  m       age of a newly inserted line
  r       victim among age-3 lines: "lo" = lowest way index, "hi" = highest
  f       which EMPTY way a fill uses first: "lo" / "hi"
  n       when lines age: "miss" = only when a victim is needed and no line has age 3
          (add 3-max to every line); "acc" = after every access, if no line has age 3,
          age all OTHER lines until one does; "accall" = the same including the accessed line
Each variant runs as a free-running predictor on the L2 sub-stream (accesses that missed
L1) of every stream, from an empty set, and is scored on hit/miss accuracy and the share
of streams predicted right at every access. LRU is shown for reference.

    python scripts/fit_qlru.py --data-dir <..._l2> [--search-streams 2000]
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd


def run(stream, W, h3, hl, m, r, f, n):
    line = [-1] * W
    age = [3] * W
    preds = []
    for x in stream:
        if x in line:
            w = line.index(x)
            preds.append(True)
            a = age[w]
            age[w] = (h3 if a == 3 else (max(a - 1, 0) if hl == "dec" else hl))
        else:
            preds.append(False)
            if -1 in line:
                w = line.index(-1) if f == "lo" else W - 1 - line[::-1].index(-1)
            else:
                mx = max(age)
                if mx < 3:
                    age = [a + (3 - mx) for a in age]
                cand = [i for i in range(W) if age[i] == 3]
                w = cand[0] if r == "lo" else cand[-1]
            line[w] = x
            age[w] = m
        if n != "miss":
            valid = [i for i in range(W) if line[i] != -1]
            if valid and max(age[i] for i in valid) < 3:
                others = [i for i in valid if (n == "accall" or i != w)]
                if others:
                    d = 3 - max(age[i] for i in others)
                    for i in others:
                        age[i] += d
    return preds


def lru(stream, W):
    line, last, preds = [], {}, []
    for t, x in enumerate(stream):
        if x in line:
            preds.append(True)
        else:
            preds.append(False)
            if len(line) == W:
                line.remove(min(line, key=lambda y: last[y]))
            line.append(x)
        last[x] = t
    return preds


def score(fn, S, T):
    ok = tot = exact = 0
    for s, t in zip(S, T):
        p = np.array(fn(s))
        ok += int((p == t).sum()); tot += len(t); exact += bool((p == t).all())
    return ok / tot, exact / len(S)


ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--ways", type=int, default=16)
ap.add_argument("--search-streams", type=int, default=2000)
a = ap.parse_args()
df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
val = df[df.split == "val"].reset_index(drop=True)
# streams whose L2 sub-stream ever needs an eviction carry all the information; keep all for honesty
S_all = [list(map(int, x)) for x in val.accesses]
T_all = [np.asarray(p) > 0.5 for p in val.p_hit]
k = a.search_streams
S, T = S_all[:k], T_all[:k]
W = a.ways
print(f"search on {len(S)} val streams; LRU: acc {score(lambda s: lru(s, W), S, T)[0]:.4f}")

grid = list(itertools.product([0, 1, 2], [0, 1, "dec"], [0, 1, 2, 3], ["lo", "hi"], ["lo", "hi"], ["miss", "acc", "accall"]))
t0 = time.time()
res = []
for (h3, hl, m, r, f, n) in grid:
    accv, ex = score(lambda s: run(s, W, h3, hl, m, r, f, n), S, T)
    res.append((accv, ex, dict(h3=h3, hl=hl, m=m, r=r, f=f, n=n)))
res.sort(key=lambda z: -z[0])
print(f"{len(grid)} variants in {time.time() - t0:.0f}s; top 15 on the search subset:")
for accv, ex, p in res[:15]:
    print(f"   acc {accv:.4f}  exact-stream {ex:.3f}  {p}")
print("\nconfirm the top 5 on ALL val streams:")
for accv, ex, p in res[:5]:
    full = score(lambda s: run(s, W, **p), S_all, T_all)
    print(f"   acc {full[0]:.4f}  exact-stream {full[1]:.3f}  {p}")
print(f"   LRU on all val: {score(lambda s: lru(s, W), S_all, T_all)}")
