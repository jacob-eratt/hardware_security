"""Where does bit-PLRU go wrong on real L2 streams, relative to its bit resets? VALIDATION only.
Runs textbook bit-PLRU (MRU, leftmost fill) free-running on each L2 sub-stream; for every
wrong prediction records how many L2 accesses ago the last reset (all bits set again)
happened, and whether that stream ever reset before the error."""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--ways", type=int, default=16)
a = ap.parse_args()
df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
df = df[df.split == "val"].reset_index(drop=True)
W = a.ways
err_since, all_since, first_err_after_reset, streams_err = Counter(), Counter(), 0, 0
n_err = n_err_noreset = 0
for s, p in zip(df.accesses, df.p_hit):
    s = list(map(int, s)); truth = np.asarray(p) > 0.5
    line, bit, last_reset, had_err = [None] * W, [1] * W, None, False
    for t, b in enumerate(s):
        hit = b in line
        since = (t - last_reset) if last_reset is not None else -1
        bucket = since if 0 <= since < 16 else (16 if since >= 16 else -1)
        all_since[bucket] += 1
        if hit != truth[t]:
            n_err += 1; err_since[bucket] += 1
            if last_reset is None:
                n_err_noreset += 1
            had_err = True
        if hit:
            i = line.index(b)
        else:
            empty = [k for k in range(W) if line[k] is None]
            i = empty[0] if empty else bit.index(1)
            line[i] = b
        bit[i] = 0
        if 1 not in bit:
            full = None not in line
            bit = [1] * W; bit[i] = 0
            if full:
                last_reset = t
    streams_err += had_err
print(f"bit-PLRU errors on val: {n_err}; in streams before any reset with a full set: {n_err_noreset}")
print("accesses since the last reset  ->  share of all accesses | share of errors | error rate there")
for k in sorted(all_since):
    lab = "no reset yet" if k == -1 else ("16+" if k == 16 else f"{k:2d}")
    print(f"   {lab:>12s}: {all_since[k] / sum(all_since.values()):.3f} | {err_since[k] / max(n_err, 1):.3f} | "
          f"{err_since[k] / max(all_since[k], 1):.4f}")
