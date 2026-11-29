"""Score bit-PLRU (MRU) variants as L2 predictors on the real random-stream data.
VALIDATION split only. Each runs free-running on every stream's L2 sub-stream (the
accesses that missed L1), from an empty set, and is compared with the measured labels.

  MRU  (bit-PLRU, Abel & Reineke):  access clears the line's bit; if it was the last set
       bit, all OTHER bits are set; victim = leftmost way with its bit set
  NRU: the same bits, but the reset is done only on a miss, when no bit is set
  fill: which empty way a miss uses while the set is not full (leftmost / rightmost)

    python scripts/eval_bitplru_l2.py --data-dir <..._l2>
"""
import argparse

import numpy as np
import pandas as pd


def run(stream, W, variant, fill):
    line = [None] * W
    bit = [1] * W
    preds = []
    for b in stream:
        if b in line:
            preds.append(True)
            i = line.index(b)
        else:
            preds.append(False)
            empty = [k for k in range(W) if line[k] is None]
            if empty:
                i = empty[0] if fill == "left" else empty[-1]
            else:
                if variant == "NRU" and 1 not in bit:
                    bit = [1] * W
                i = bit.index(1)
            line[i] = b
        bit[i] = 0
        if variant == "MRU" and 1 not in [bit[k] for k in range(W)]:
            bit = [1] * W
            bit[i] = 0
    return preds


def lru(stream, W):
    line, last, preds = [], {}, []
    for t, x in enumerate(stream):
        preds.append(x in line)
        if x not in line:
            if len(line) == W:
                line.remove(min(line, key=lambda y: last[y]))
            line.append(x)
        last[x] = t
    return preds


ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--ways", type=int, default=16)
ap.add_argument("--split", default="val")
a = ap.parse_args()
if a.split == "test":
    raise SystemExit("val only here; the test set is graded once, by cpl.eval_hierarchy")
df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
df = df[df.split == a.split].reset_index(drop=True)
S = [list(map(int, x)) for x in df.accesses]
P = [np.asarray(p) for p in df.p_hit]
T = [p > 0.5 for p in P]
C = [np.abs(2 * p - 1) >= 0.5 for p in P]                   # hardware consistent at this access


def score(fn):
    ok = tot = okc = totc = exact = 0
    for s, t, c in zip(S, T, C):
        p = np.array(fn(s))
        ok += int((p == t).sum()); tot += len(t)
        okc += int(((p == t) & c).sum()); totc += int(c.sum())
        exact += bool((p == t).all())
    return ok / tot, okc / totc, exact / len(S)


print(f"{a.split} streams {len(S)}, L2 accesses {sum(map(len, S))}")
print(f"{'predictor':26s} {'acc':>7s} {'acc on consistent labels':>25s} {'streams fully right':>20s}")
print(f"{'LRU':26s} " + "  ".join(f"{v:.4f}" for v in score(lambda s: lru(s, a.ways))))
for variant in ("MRU", "NRU"):
    for fill in ("left", "right"):
        r = score(lambda s: run(s, a.ways, variant, fill))
        print(f"{variant + ' (bit-PLRU), fill ' + fill:26s} {r[0]:.4f}  {r[1]:>24.4f}  {r[2]:>19.4f}")
