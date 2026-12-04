"""L2 model accuracy by position, free-running vs observed-outcome (cpl.observed), on the TRUE
L1-miss sub-stream of a three-tier test set. Free-running errors compound (one wrong victim
keeps the predicted contents wrong); observed mode predicts each access from residency built
from the true outcomes of the earlier accesses, so it measures the per-step error rate at
every position. Optionally grouped by the 'pattern' column.

    PYTHONPATH=src python scripts/eval_observed_position.py --l2 runs/x/best.pt --test-dir D [--out f.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cpl.eval_hierarchy import load_tiers, run_slot, run_slot_observed
from cpl.model.slot_cache import slot_from_ckpt

EDGES = (0, 50, 200, 500, 1000, 10 ** 9)


def by_position(pred, true):
    out = {}
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        ok = n = 0
        for p, t in zip(pred, true):
            e = min(hi, len(t))
            if e > lo:
                ok += int((p[lo:e] == t[lo:e]).sum()); n += e - lo
        if n:
            out[f"{lo}-{hi if hi < 10 ** 9 else 'end'}"] = {"acc": round(ok / n, 6), "n": n}
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m2 = slot_from_ckpt(torch.load(a.l2, map_location="cpu", weights_only=False)).eval()
    acc, tier, _, _ = load_tiers(a.test_dir)
    cols = pd.read_parquet(Path(a.test_dir) / "samples.parquet").columns
    pat = pd.read_parquet(Path(a.test_dir) / "samples.parquet", columns=["pattern"])["pattern"].to_numpy() \
        if "pattern" in cols else np.array(["all"] * len(acc))
    sub = [x[t != 0] for x, t in zip(acc, tier)]
    tru = [t[t != 0] == 1 for t in tier]
    free = run_slot(m2, sub)
    obs = run_slot_observed(m2, sub, tru)
    res = {}
    for k in sorted(set(pat)) + (["all"] if len(set(pat)) > 1 else []):
        idx = [i for i in range(len(sub)) if k == "all" or pat[i] == k]
        f = [free[i] for i in idx]; o = [obs[i] for i in idx]; t = [tru[i] for i in idx]
        cat = np.concatenate
        res[k] = {"free_running": round(float((cat(f) == cat(t)).mean()), 6),
                  "observed": round(float((cat(o) == cat(t)).mean()), 6),
                  "observed_exact_stream": round(float(np.mean([(x == y).all() for x, y in zip(o, t)])), 4),
                  "free_by_position": by_position(f, t), "observed_by_position": by_position(o, t)}
        print(k, {x: res[k][x] for x in ("free_running", "observed", "observed_exact_stream")})
        print("   observed by position:", {p: v["acc"] for p, v in res[k]["observed_by_position"].items()})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
