"""Generalization of the trained L1 + L2 models to data unlike the training streams.

Each --test-dir is a three-tier dataset measured with the same engine and reset (built
with hw_stream_dataset --all-test, fresh seeds): other L2 sets, long streams, structured
patterns (column 'pattern'). No model is retrained or tuned on them. Reports, per dataset
and per pattern:
  composed   L1 model on every access, L2 model on the PREDICTED L1 misses -> L1/L2/DRAM
  l1         L1 model vs LRU, on every access
  l2         L2 model vs LRU / FIFO / tree-PLRU / bit-PLRU (two reset variants), on the TRUE
             L1-miss sub-stream, all free-running from an empty set
and, for long streams, the L2 model's accuracy by position in the L2 sub-stream (does it
drift over long histories?).

    PYTHONPATH=src python scripts/eval_generalization.py --l1 runs/hw_celeron_v2_l1/best.pt \
        --l2 runs/hw_celeron_v4_l2/best.pt --test-dirs D1 D2 ... --out runs/x.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cpl.eval_hierarchy import chain, load_tiers, run_slot
from cpl.eval_sim import fifo, lru, tree_plru
from cpl.model.slot_cache import slot_from_ckpt
from qlru_reference import qlru            # the fitted L2 rule (scripts/qlru_reference.py), reference only


def bit_plru(a, W, reset_all):
    """bit-PLRU (MRU): an access clears its way's bit; when no bit is left set, all bits are
    set again (reset_all) or all but the way just accessed (textbook). Victim = leftmost set
    bit; empty ways are filled leftmost first."""
    line, bit, out = [None] * W, [1] * W, np.zeros(len(a), bool)
    for t, b in enumerate(a.tolist()):
        if b in line:
            out[t] = True; i = line.index(b)
        else:
            i = line.index(None) if None in line else bit.index(1)
            line[i] = b
        bit[i] = 0
        if 1 not in bit:
            bit = [1] * W
            if not reset_all:
                bit[i] = 0
    return out


def acc_exact(pred, true):
    p, t = np.concatenate(pred), np.concatenate(true)
    return {"acc": round(float((p == t).mean()), 6),
            "exact_stream": round(float(np.mean([(x == y).all() for x, y in zip(pred, true)])), 4)}


def evaluate(m1, m2, acc, tier, W2, long_buckets):
    l1f = lambda seqs: run_slot(m1, seqs)
    l2f = lambda seqs: run_slot(m2, seqs)
    pt, _ = chain(l1f, l2f, acc)
    r = {"streams": len(acc), "accesses": int(sum(map(len, acc))), "composed_3way": acc_exact(pt, tier)}
    t1 = [x == 0 for x in tier]
    r["l1"] = {"model": acc_exact(l1f(acc), t1), "lru": acc_exact([lru(a, 6)[0] for a in acc], t1)}
    sub = [a[x != 0] for a, x in zip(acc, tier)]
    t2 = [x[x != 0] == 1 for x in tier]
    h2 = l2f(sub)
    r["l2"] = {"model": acc_exact(h2, t2),
               "bit_plru_reset_all": acc_exact([bit_plru(a, W2, True) for a in sub], t2),
               "bit_plru_textbook": acc_exact([bit_plru(a, W2, False) for a in sub], t2),
               "lru": acc_exact([lru(a, W2)[0] for a in sub], t2),
               "fifo": acc_exact([fifo(a, W2)[0] for a in sub], t2),
               "tree_plru": acc_exact([tree_plru(a, W2)[0] for a in sub], t2),
               "qlru_fitted": acc_exact([qlru(a, W2) for a in sub], t2)}
    if long_buckets:
        edges = (0, 50, 200, 500, 1000, 10 ** 9)
        pos = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            ok = n = 0
            for h, t in zip(h2, t2):
                seg = slice(lo, min(hi, len(t)))
                ok += int((h[seg] == t[seg]).sum()); n += max(0, min(hi, len(t)) - lo)
            if n:
                pos[f"{lo}-{hi if hi < 10 ** 9 else 'end'}"] = {"acc": round(ok / n, 6), "n": n}
        r["l2_model_by_position"] = pos
    return r


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l1", required=True)
    ap.add_argument("--l2", required=True)
    ap.add_argument("--test-dirs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m1 = slot_from_ckpt(torch.load(a.l1, map_location="cpu", weights_only=False)).eval()
    m2 = slot_from_ckpt(torch.load(a.l2, map_location="cpu", weights_only=False)).eval()
    res = {}
    for d in a.test_dirs:
        acc, tier, pools, meta = load_tiers(d)
        W2 = int(meta["W"])
        df = pd.read_parquet(Path(d) / "samples.parquet", columns=["pattern"]) \
            if "pattern" in pd.read_parquet(Path(d) / "samples.parquet").columns else None
        long_b = max(map(len, acc)) > 500
        entry = {"meta": {k: meta.get(k) for k in ("set", "pattern", "len_range", "pool", "pool_min", "seed", "n")},
                 "consistency": meta.get("tier_stats", {}), "all": evaluate(m1, m2, acc, tier, W2, long_b)}
        if df is not None and df["pattern"].nunique() > 1:
            entry["by_pattern"] = {}
            for k in sorted(df["pattern"].unique()):
                sel = np.nonzero(df["pattern"].to_numpy() == k)[0]
                entry["by_pattern"][k] = evaluate(m1, m2, [acc[i] for i in sel], [tier[i] for i in sel], W2, False)
        res[Path(d).name] = entry
        s = entry["all"]
        print(f"{Path(d).name}: composed {s['composed_3way']}  L1 {s['l1']['model']}  L2 model {s['l2']['model']}  "
              f"bit-PLRU(all) {s['l2']['bit_plru_reset_all']}  LRU {s['l2']['lru']}  "
              f"fitted QLRU {s['l2']['qlru_fitted']}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
