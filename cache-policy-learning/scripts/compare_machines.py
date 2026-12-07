"""Celeron N3450 L2 vs Tiger Lake L3 (leader sets): the same metrics, computed the same way.

Both machines: one cache set, a stream of line accesses that reach that level (Celeron: the L2
sub-stream after L1 filtering; Tiger Lake: every access pushed out of L1/L2 by 28 pushers), the
slot model running free from an empty set, scored per access against the hardware.

Matched so the numbers mean the same thing:
  * labels: majority of repeated runs. A label is REPEATABLE if at least 75% of runs agree (the
    Celeron recorder's own rule: 16 repeats; Tiger Lake: 5 runs, so at least 4 of 5). A stream is
    CERTIFIED if every label in it is repeatable (the Celeron test sets keep only such streams).
  * length: the first 240 accesses (the Tiger Lake programs' length).
  * pool size / ways: 1.06-2.0 (Celeron pools 17-32 of 16 ways; Tiger Lake pools 13-24 of 12 ways).
  * metrics: all accesses; re-accesses only; by stack distance (distinct other lines since the
    line's last access) as a share of the ways; real non-first misses predicted as misses; LRU and
    LRU as the baseline on each machine (LRU = hit exactly when the stack distance is below the ways,
    so it is also the best predictor that only looks at stack distance).

    python scripts/compare_machines.py   (from cache-policy-learning, PYTHONPATH=src)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from cpl.model.slot_cache import slot_from_ckpt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HP = os.path.join(ROOT, "..", "hardware_security_project")
T = 240
CEL_SETS = ["probe_test_s32_v2", "probe_test_s517_v2"]
CEL_MODELS = {"Celeron, hit/miss-trained (hw_celeron_mix_l2_c2)": "runs/hw_celeron_mix_l2_c2",
              "Celeron, victim-trained (hw_probe_H3_victims)": "runs/hw_probe_H3_victims"}
TL_FILE = os.path.join(HP, "data/raw_tl/tigerlake_snapshot_2026-12-05/l3_checks/long_test.npz")
TL_MODELS = {"Tiger Lake, hit/miss-trained (tl_l3_long_slot_big_cont)": "runs/tl_l3_long_slot_big_cont"}
SD_BINS = [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 99)]


def load(run):
    best = torch.load(os.path.join(ROOT, run, "best.pt"), map_location="cpu", weights_only=False)
    last = os.path.join(ROOT, run, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=False) if os.path.exists(last) else best
    ck["model"] = best["model"]
    return slot_from_ckpt(ck).eval()


def run_free(model, seqs):
    """seqs: list of int arrays (any lengths). Returns list of bool hit predictions."""
    out = []
    L = max(len(s) for s in seqs); N = model.N
    for i in range(0, len(seqs), 64):
        b = seqs[i:i + 64]
        x = np.full((len(b), L), N, np.int64)
        for j, s in enumerate(b):
            x[j, :len(s)] = s
        with torch.no_grad():
            p = (model(torch.from_numpy(x)) > 0).numpy()
        out += [p[j, :len(s)] for j, s in enumerate(b)]
    return out


def lru(seq, W):
    st, out = [], []
    for x in seq:
        h = x in st
        out.append(h)
        if h:
            st.remove(x)
        elif len(st) == W:
            st.pop(0)
        st.append(x)
    return np.array(out)


def stack_dist(seq):
    last, out = {}, []
    for t, x in enumerate(seq):
        out.append(len(set(seq[last[x] + 1:t])) if x in last else -1)
        last[x] = t
    return np.array(out)


def celeron():
    progs = []
    for f in CEL_SETS:
        d = pd.read_parquet(os.path.join(HP, "data/processed", f, "samples.parquet"),
                            columns=["accesses", "p_hit", "pool", "family"])
        meta = json.load(open(os.path.join(HP, "data/processed", f, "meta.json")))
        for a, p, k, fam in zip(d.accesses, d.p_hit, d.pool, d.family):
            progs.append({"seq": np.asarray(a[:T], np.int64), "maj": np.asarray(p[:T]) > 0.5,
                          "rep": np.ones(min(T, len(a)), bool), "pool": int(k), "fam": str(fam)})
        n_meas = meta.get("base_measurements", 2); n_drop = meta.get("dropped_base", 0)
    n_in = sum(json.load(open(os.path.join(HP, "data/processed", f, "meta.json")))["n_streams"] for f in CEL_SETS)
    return progs, 16, n_in


def tigerlake():
    d = np.load(TL_FILE)
    m = ~d["follower"].astype(bool) & (d["pool"] <= 24)
    H = d["lat"][m] < 160                                  # [P, 5, T]
    share = H.mean(1)
    progs = []
    for s, sh, k, pat in zip(d["seq"][m], share, d["pool"][m], d["pattern"][m]):
        progs.append({"seq": s.astype(np.int64), "maj": sh > 0.5, "rep": (sh >= 0.75) | (sh <= 0.25),
                      "pool": int(k), "fam": str(pat)})
    return progs, 12


def report(name, progs, W, preds):
    print(f"\n=== {name}: {len(progs)} streams x <= {T} accesses, {W} ways")
    seq = np.concatenate([p["seq"] for p in progs]); maj = np.concatenate([p["maj"] for p in progs])
    rep = np.concatenate([p["rep"] for p in progs])
    cert = np.concatenate([np.full(len(p["seq"]), p["rep"].all()) for p in progs])
    sd = np.concatenate([stack_dist(list(p["seq"])) for p in progs]); first = sd < 0
    n_cert = sum(p["rep"].all() for p in progs)
    print(f"  certified streams (every label repeatable): {n_cert}/{len(progs)}; repeatable labels {rep.mean():.4f}")
    print(f"  hit rate {maj.mean():.3f}; first accesses {first.mean():.3f}; re-accesses by stack distance / ways: "
          + ", ".join(f"[{a},{b}) {((sd >= a * W) & (sd < b * W)).mean():.3f}" for a, b in SD_BINS))
    hdr = (f"  {'predictor':58s} {'all':>7s} {'repeat.':>7s} {'certif.':>7s} {'re-acc':>7s} "
           + " ".join(f"{f'sd{a}-{b}' if b < 99 else f'sd>={a}':>8s}" for a, b in SD_BINS) + f" {'miss caught':>11s}")
    print(hdr)
    allp = dict(preds)
    allp["LRU (hit iff fewer than W other lines since last access)"] = [lru(list(p["seq"]), W) for p in progs]
    for k, P in allp.items():
        P = np.concatenate(P)
        ok = P == maj
        cells = [ok.mean(), ok[rep].mean(), ok[cert].mean() if cert.any() else np.nan, ok[~first].mean()]
        cells += [ok[(sd >= a * W) & (sd < b * W)].mean() for a, b in SD_BINS]
        mc = (~P)[~maj & ~first].mean()
        print(f"  {k:58s} " + " ".join(f"{c:7.4f}" if j < 4 else f"{c:8.4f}" for j, c in enumerate(cells)) + f" {mc:11.4f}")
    fams = sorted(set(p["fam"] for p in progs))
    print("  by access pattern (all accesses): " + "; ".join(
        f"{fam} ({sum(p['fam'] == fam for p in progs)}): " + ", ".join(
            f"{k.split('(')[0].split(',')[-1].strip() or k}"
            f" {np.mean(np.concatenate([(np.asarray(P_[i]) == p['maj']) for i, p in enumerate(progs) if p['fam'] == fam])):.4f}"
            for k, P_ in preds.items()) for fam in fams))


def main():
    cp, cW, n_in = celeron()
    cel = {k: run_free(load(r), [p["seq"] for p in cp]) for k, r in CEL_MODELS.items()}
    report(f"Celeron N3450 L2 (probe test sets s32 + s517; {len(cp)} of {n_in} recorded streams passed the "
           f"recorder's repeatability filter)", cp, cW, cel)
    tp, tW = tigerlake()
    tl = {k: run_free(load(r), [p["seq"] for p in tp]) for k, r in TL_MODELS.items()}
    report("Tiger Lake L3 leader sets (hard long test, pools 13-24)", tp, tW, tl)


if __name__ == "__main__":
    main()
