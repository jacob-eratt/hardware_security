"""Grade the two-level (L1 -> L2) cache model on a three-tier hardware test set.

The test set comes from ``cpl.data.hw_stream_dataset --tiers``: every access is
labelled by the level that served it (L1 / L2 / DRAM, majority of R repeats).
The two models are ordinary ``cpl.train_hindsight`` checkpoints, trained on the
per-level datasets of ``cpl.data.tier_split``. Here they run together, free-running,
the way the hardware works (crafted tests on the Celeron, 2026-11-27):

  every access -> L1 model: hit?  yes -> served by L1 (L2 never sees it)
                                  no  -> L2 model: hit -> L2, miss -> DRAM
  L2 evictions do not touch L1 (non-inclusive); L1 evictions are not written to L2.

Reported (all on the given test set, used once):
  l1                  L1 model alone, every access: hit/miss accuracy, exact-stream
  l2_on_true_misses   L2 model alone on the TRUE L1-miss sub-stream (what it was
                      trained on): its own accuracy, free of L1 mistakes
  composed            both models chained (L2 sees the PREDICTED L1 misses):
                      3-way accuracy, fast/slow accuracy (L1 or L2 vs DRAM, the old
                      single-threshold label), exact-stream (every access right),
                      and the same split by stream pool size
Baselines: the same chain with textbook policies at each level (LRU, FIFO,
tree-PLRU, random), each level's best one also chained.

    python -m cpl.eval_hierarchy --test-dir <three-tier test set> \
        --l1 runs/hw_celeron_l1/best.pt --l2 runs/hw_celeron_l2/best.pt --out runs/hier_eval.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cpl.eval_sim import fifo, lru, random_repl, tree_plru
from cpl.model.slot_cache import slot_from_ckpt
from cpl.observed import ObservedChooser


def load_tiers(test_dir, split=None):
    df = pd.read_parquet(Path(test_dir) / "samples.parquet")
    meta = json.loads((Path(test_dir) / "meta.json").read_text())
    if not meta.get("tiers"):
        raise ValueError(f"{test_dir} is not a three-tier dataset")
    if split is not None:
        df = df[df["split"] == split].reset_index(drop=True)
    acc = [np.asarray(a, np.int64) for a in df["accesses"]]
    tier = []
    for p1, p2, p3 in zip(df["p_l1"], df["p_l2"], df["p_dram"]):
        p1, p2, p3 = map(np.asarray, (p1, p2, p3))
        # same rule as cpl.data.tier_split: L1 if most repeats were L1, else L2 if L2 beat DRAM
        tier.append(np.where(p1 > 0.5, 0, np.where(p2 > p3, 1, 2)))
    return acc, tier, df["pool"].to_numpy(), meta


@torch.no_grad()
def run_slot(model, seqs, bs=512):
    """Free-running hit predictions of a slot model for each sequence (list of bool arrays)."""
    model.eval()
    out = [np.zeros(0, bool)] * len(seqs)
    idx = [i for i, s in enumerate(seqs) if len(s)]
    for k in range(0, len(idx), bs):
        chunk = idx[k:k + bs]
        T = max(len(seqs[i]) for i in chunk)
        A = torch.full((len(chunk), T), model.N, dtype=torch.long)       # pad id = N
        for r, i in enumerate(chunk):
            A[r, :len(seqs[i])] = torch.from_numpy(seqs[i])
        hit = (torch.sigmoid(model(A)) > 0.5).numpy()
        for r, i in enumerate(chunk):
            out[i] = hit[r, :len(seqs[i])]
    return out


@torch.no_grad()
def run_slot_observed(model, seqs, truths, bs=512):
    """Observed-outcome predictions (cpl.observed): access t is predicted from residency
    built from the TRUE outcomes of accesses < t, then corrected with the outcome of t."""
    model.eval()
    out = [np.zeros(0, bool)] * len(seqs)
    idx = [i for i, s in enumerate(seqs) if len(s)]
    for k in range(0, len(idx), bs):
        chunk = idx[k:k + bs]
        T = max(len(seqs[i]) for i in chunk)
        A = np.full((len(chunk), T), model.N, np.int64)
        H = np.zeros((len(chunk), T), bool)
        M = np.zeros((len(chunk), T), bool)
        for r, i in enumerate(chunk):
            n = len(seqs[i]); A[r, :n] = seqs[i]; H[r, :n] = truths[i]; M[r, :n] = True
        ch = ObservedChooser(A, H, M, model.N)
        hit = (model(torch.from_numpy(A), chooser=ch) > 0).numpy()
        for r, i in enumerate(chunk):
            out[i] = hit[r, :len(seqs[i])]
    return out


def observed_scores(m1, m2, acc, tier, pools):
    """Both levels under the observed-outcome protocol. L1 sees every access with its true
    L1 outcome; L2 sees the TRUE L1-miss sub-stream (once outcomes are observed, which
    accesses reached L2 is known). Composed tier at t: L1 if the L1 model says hit; else
    L2/DRAM from the L2 model. An access the L1 model wrongly calls a miss is wrong in the
    3-way score whatever L2 says, and is counted wrong in fast/slow too (conservative)."""
    t1 = [x == 0 for x in tier]
    h1 = run_slot_observed(m1, acc, t1)
    sub = [a[x != 0] for a, x in zip(acc, tier)]
    t2 = [x[x != 0] == 1 for x in tier]
    h2 = run_slot_observed(m2, sub, t2)
    pred = []
    for p1, x, q2 in zip(h1, tier, h2):
        t = np.where(p1, 0, -1)                              # -1: L1 said miss, decide below
        miss_pos = np.flatnonzero(x != 0)
        l2_pred = np.where(q2, 1, 2)
        for j, pos in enumerate(miss_pos):
            if t[pos] == -1:
                t[pos] = l2_pred[j]
        t[t == -1] = 3                                       # true L1 hit called a miss: wrong
        pred.append(t)
    cat = np.concatenate
    lv = {"l1": {"acc": float((cat(h1) == cat(t1)).mean()),
                 "exact_stream": float(np.mean([(a == b).all() for a, b in zip(h1, t1)]))},
          "l2_on_true_misses": {"acc": float((cat(h2) == cat(t2)).mean()),
                                "exact_stream": float(np.mean([(a == b).all() for a, b in zip(h2, t2)]))}}
    comp = score([np.where(p == 3, 9, p) for p in pred], tier, pools)   # 9: wrong tier, counted "slow"
    comp["n_l1_hits_called_miss"] = int(sum((p == 3).sum() for p in pred))
    return {**lv, "composed": comp}


def chain(l1_fn, l2_fn, acc):
    """Run L1 on every access, L2 on the predicted L1 misses; returns predicted tiers."""
    l1_hit = l1_fn(acc)
    sub = [a[~h] for a, h in zip(acc, l1_hit)]
    l2_hit = l2_fn(sub)
    tiers = []
    for h1, h2 in zip(l1_hit, l2_hit):
        t = np.zeros(len(h1), np.int64)
        t[~h1] = np.where(h2, 1, 2)
        tiers.append(t)
    return tiers, l1_hit


def score(pred_tiers, true_tiers, pools):
    p, t = np.concatenate(pred_tiers), np.concatenate(true_tiers)
    r = {"acc_3way": float((p == t).mean()),
         "acc_fast_slow": float(((p < 2) == (t < 2)).mean()),
         "exact_stream_3way": float(np.mean([(a == b).all() for a, b in zip(pred_tiers, true_tiers)])),
         "n_access": int(t.size)}
    by_pool = {}
    for lo, hi in ((1, 12), (13, 16), (17, 20), (21, 32)):
        sel = [i for i, q in enumerate(pools) if lo <= q <= hi]
        if sel:
            pp = np.concatenate([pred_tiers[i] for i in sel]); tt = np.concatenate([true_tiers[i] for i in sel])
            by_pool[f"pool_{lo}_{hi}"] = {"acc_3way": float((pp == tt).mean()),
                                          "acc_fast_slow": float(((pp < 2) == (tt < 2)).mean()),
                                          "exact_stream_3way": float(np.mean(
                                              [(pred_tiers[i] == true_tiers[i]).all() for i in sel])),
                                          "streams": len(sel)}
    r["by_pool"] = by_pool
    return r


def level_scores(l1_fn, l2_fn, acc, tier):
    """Each level on its own: L1 on every access; L2 on the TRUE L1-miss sub-stream."""
    h1 = l1_fn(acc)
    t1 = [x == 0 for x in tier]
    sub = [a[x != 0] for a, x in zip(acc, tier)]
    t2 = [x[x != 0] == 1 for x in tier]
    h2 = l2_fn(sub)
    cat = np.concatenate
    return {"l1": {"acc": float((cat(h1) == cat(t1)).mean()),
                   "exact_stream": float(np.mean([(a == b).all() for a, b in zip(h1, t1)])),
                   "hit_rate_true": float(cat(t1).mean())},
            "l2_on_true_misses": {"acc": float((cat(h2) == cat(t2)).mean()),
                                  "exact_stream": float(np.mean([(a == b).all() for a, b in zip(h2, t2)])),
                                  "hit_rate_true": float(cat(t2).mean())}}


def policy_fn(name, W, seed=0):
    rng = np.random.default_rng(seed)
    f = {"lru": lru, "fifo": fifo, "tree_plru": tree_plru,
         "random": lambda a, W: random_repl(a, W, rng)}[name]
    return lambda seqs: [f(a, W)[0] if len(a) else np.zeros(0, bool) for a in seqs]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--l1", default=None, help="L1 model checkpoint (train_hindsight best.pt)")
    ap.add_argument("--l2", default=None, help="L2 model checkpoint")
    ap.add_argument("--l1-ways", type=int, default=6)
    ap.add_argument("--l2-ways", type=int, default=None, help="default: meta.json W")
    ap.add_argument("--split", default=None, help="grade one split only (e.g. val for diagnostics)")
    ap.add_argument("--observed", action="store_true",
                    help="also grade the models under the observed-outcome protocol (cpl.observed)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    acc, tier, pools, meta = load_tiers(a.test_dir, a.split)
    W2 = a.l2_ways or int(meta["W"])
    res = {"test_dir": a.test_dir, "split": a.split, "streams": len(acc),
           "true_tier_rates": {k: float(np.mean(np.concatenate(tier) == i)) for i, k in enumerate(("l1", "l2", "dram"))},
           "baselines": {}}

    names = ("lru", "fifo", "tree_plru", "random")
    for nm in names:                       # the policy at both levels, each level scored on its own
        res["baselines"][nm] = level_scores(policy_fn(nm, a.l1_ways), policy_fn(nm, W2), acc, tier)
    best = {lvl: max(names, key=lambda nm: res["baselines"][nm][key]["acc"])
            for lvl, key in (("l1", "l1"), ("l2", "l2_on_true_misses"))}
    bt, _ = chain(policy_fn(best["l1"], a.l1_ways), policy_fn(best["l2"], W2), acc)
    res["baselines"]["best_chain"] = {"l1_policy": best["l1"], "l2_policy": best["l2"], **score(bt, tier, pools)}

    if a.l1 and a.l2:
        m1 = slot_from_ckpt(torch.load(a.l1, map_location="cpu", weights_only=False))
        m2 = slot_from_ckpt(torch.load(a.l2, map_location="cpu", weights_only=False))
        f1, f2 = (lambda s: run_slot(m1, s)), (lambda s: run_slot(m2, s))
        res["model"] = level_scores(f1, f2, acc, tier)
        mt, _ = chain(f1, f2, acc)
        res["model"]["composed"] = score(mt, tier, pools)
        if a.observed:
            res["model_observed"] = observed_scores(m1, m2, acc, tier, pools)

    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
