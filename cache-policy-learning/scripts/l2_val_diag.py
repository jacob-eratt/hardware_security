"""Where does a trained single-level model go wrong? VALIDATION split only.

For one per-level dataset (e.g. cpl.data.tier_split's *_l2), runs the model
free-running and breaks its errors down by:
  label confidence  -- did the hardware itself agree across repeats (|2p-1| >= 0.5)?
  evictions so far  -- how many replacement decisions the set had made before this
                       access (0 = the set was never full: no policy decision yet)
  reuse distance    -- distinct other lines since this line's last access
  pool size, position in the stream, first error per stream
next to LRU run as a predictor on the same accesses (empty ways filled first).

    PYTHONPATH=src python scripts/l2_val_diag.py --data-dir <..._l2> --ckpt runs/x/best.pt --ways 16
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cpl.eval_hierarchy import run_slot
from cpl.eval_sim import lru
from cpl.model.slot_cache import slot_from_ckpt


def bucket(x, edges):
    for lo, hi, name in edges:
        if lo <= x <= hi:
            return name
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ways", type=int, default=16)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.split == "test":
        raise SystemExit("diagnostics run on val only")

    df = pd.read_parquet(Path(a.data_dir) / "samples.parquet")
    df = df[df["split"] == a.split].reset_index(drop=True)
    acc = [np.asarray(x, np.int64) for x in df["accesses"]]
    P = [np.asarray(p, np.float32) for p in df["p_hit"]]
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False))
    pred = run_slot(model, acc)
    base = [lru(s, a.ways)[0] for s in acc]

    W = a.ways
    rows = []
    for i, (s, p, h, b) in enumerate(zip(acc, P, pred, base)):
        truth = p > 0.5
        last, misses, first_err = {}, 0, None
        for t, x in enumerate(s.tolist()):
            rd = len(set(s[last[x] + 1:t].tolist())) if x in last else -1
            ev = max(0, misses - W)                    # replacement decisions made before t (true misses)
            ok = bool(h[t] == truth[t])
            if not ok and first_err is None:
                first_err = t
            rows.append({"stream": i, "t": t, "pool": int(df["pool"][i]), "rd": rd, "evictions_before": ev,
                         "consistent": abs(2 * float(p[t]) - 1) >= 0.5, "ok": ok, "lru_ok": bool(b[t] == truth[t]),
                         "first_err_here": False})
            if not truth[t]:
                misses += 1
            last[x] = t
        if first_err is not None:
            rows[len(rows) - len(s) + first_err]["first_err_here"] = True
    r = pd.DataFrame(rows)

    out = {"split": a.split, "streams": len(acc), "accesses": len(r),
           "model_acc": float(r.ok.mean()), "lru_acc": float(r.lru_ok.mean()),
           "exact_stream": float(r.groupby("stream").ok.all().mean()),
           "share_labels_inconsistent": float((~r.consistent).mean()),
           "model_acc_on_consistent_labels": float(r[r.consistent].ok.mean()),
           "share_of_errors_on_inconsistent_labels": float((~r[~r.ok].consistent).mean())}

    def table(col, edges=None):
        g = defaultdict(lambda: [0, 0, 0, 0])   # n, model errors, lru errors, first-errors
        for _, x in r.iterrows() if len(r) < 0 else []:
            pass
        keys = r[col].map(lambda v: bucket(v, edges)) if edges else r[col]
        t = r.assign(k=keys).groupby("k").agg(n=("ok", "size"), model_err=("ok", lambda s: int((~s).sum())),
                                              lru_err=("lru_ok", lambda s: int((~s).sum())),
                                              first_errors=("first_err_here", "sum"))
        t["model_acc"] = 1 - t.model_err / t.n
        t["lru_acc"] = 1 - t.lru_err / t.n
        t["share_of_model_errors"] = t.model_err / max(int((~r.ok).sum()), 1)
        return t

    ev_edges = [(0, 0, "a: 0 (set never full)"), (1, 1, "b: 1"), (2, 3, "c: 2-3"), (4, 7, "d: 4-7"),
                (8, 15, "e: 8-15"), (16, 10**6, "f: 16+")]
    rd_edges = [(-1, -1, "a: first touch"), (0, 7, "b: 0-7"), (8, 11, "c: 8-11"), (12, 15, "d: 12-15"),
                (16, 19, "e: 16-19"), (20, 10**6, "f: 20+")]
    pool_edges = [(1, 12, "a: 8-12"), (13, 16, "b: 13-16"), (17, 20, "c: 17-20"), (21, 99, "d: 21-24")]
    tabs = {"evictions_before": table("evictions_before", ev_edges), "reuse_distance": table("rd", rd_edges),
            "pool": table("pool", pool_edges)}
    pd.set_option("display.width", 160)
    print(json.dumps(out, indent=1))
    for k, t in tabs.items():
        print(f"\n--- by {k} ---")
        print(t[["n", "model_acc", "lru_acc", "model_err", "share_of_model_errors", "first_errors"]].round(4).to_string())
    if a.out:
        Path(a.out).write_text(json.dumps({**out, **{k: t.reset_index().to_dict("records") for k, t in tabs.items()}},
                                          indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
