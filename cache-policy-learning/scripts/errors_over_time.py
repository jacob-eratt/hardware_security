"""Are a model's errors bunched in measurement time? VALIDATION split only.

Streams were measured in the order of their stream_id, so a stream's id is a clock. We
run the model free-running, count errors per stream, and compare how they spread over
time windows with what independent errors (same overall rate) would give.

    python scripts/errors_over_time.py --data-dir <..._l2> --ckpt runs/x/best.pt
"""
import argparse

import numpy as np
import pandas as pd
import torch

from cpl.eval_hierarchy import run_slot
from cpl.model.slot_cache import slot_from_ckpt

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--window", type=int, default=2000, help="window size in MEASURED streams (all splits)")
a = ap.parse_args()

df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
df["t"] = df["stream_id"].str.rsplit("_", n=1).str[-1].astype(int)      # measurement order
val = df[df.split == "val"].sort_values("t").reset_index(drop=True)
acc = [np.asarray(x, np.int64) for x in val.accesses]
truth = [np.asarray(p) > 0.5 for p in val.p_hit]
model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False))
pred = run_slot(model, acc)
err = np.array([int((p != t).sum()) for p, t in zip(pred, truth)])
n = np.array([len(x) for x in acc])
val["err"], val["n"] = err, n
w = val.t // a.window
g = val.groupby(w).agg(err=("err", "sum"), n=("n", "sum"), streams=("err", "size"), bad=("err", lambda e: int((e > 0).sum())))
rate = err.sum() / n.sum()
g["rate"] = g.err / g.n
# independent errors: each window's error count ~ Binomial(n, rate); compare spread
exp_sd = np.sqrt(g.n * rate * (1 - rate)) / g.n
z = (g.rate - rate) / exp_sd
print(f"val streams {len(val)}, accesses {n.sum()}, overall error rate {rate:.4f}")
print(f"windows of {a.window} measured streams: {len(g)}; error-rate spread across windows: "
      f"observed sd {g.rate.std():.4f} vs {exp_sd.mean():.4f} expected if errors were independent "
      f"(ratio {g.rate.std() / exp_sd.mean():.2f})")
print(f"windows with error rate > 3 expected-sd above average: {int((z > 3).sum())} of {len(g)} "
      f"(about {0.0013 * len(g):.1f} expected by chance)")
top = g.sort_values("rate", ascending=False).head(8)
print("worst windows (window index = measurement time):")
print(top[["streams", "bad", "err", "n", "rate"]].round(4).to_string())
lo = g.sort_values("rate").head(5)
print("best windows:")
print(lo[["streams", "bad", "err", "n", "rate"]].round(4).to_string())
# share of all errors that fall in the worst 10% of windows
k = max(1, len(g) // 10)
share = g.sort_values("rate", ascending=False).head(k).err.sum() / g.err.sum()
print(f"share of all errors in the worst 10% of time windows: {share:.2f} (about 0.10-0.15 if spread evenly)")

# Fair null model: keep every stream's errors (so a bad stream stays one block of errors)
# but shuffle WHEN the streams were measured; recompute the same statistic.
rng = np.random.default_rng(0)
win = w.to_numpy()
null = []
for _ in range(200):
    perm = rng.permutation(len(val))
    gg = pd.DataFrame({"w": win, "err": err[perm], "n": n[perm]}).groupby("w").agg(err=("err", "sum"), n=("n", "sum"))
    gg["rate"] = gg.err / gg.n
    null.append(gg.sort_values("rate", ascending=False).head(k).err.sum() / gg.err.sum())
null = np.array(null)
print(f"shuffle test (200 random time orders): worst-10% share {null.mean():.3f} +- {null.std():.3f}, "
      f"max {null.max():.3f}; real order {share:.3f}  ->  {'CLUSTERED in time' if share > null.max() else 'not clearly clustered'}")
