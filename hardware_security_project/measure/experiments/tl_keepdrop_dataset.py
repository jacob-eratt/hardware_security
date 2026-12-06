"""Tiger Lake L3: keep/drop recordings (tl_keepdrop_program.py) -> dataset for a learned keep/drop
model (cpl.train_keepdrop), plus baselines and the run-to-run ceiling.

One sequence per program, one row per step. Inputs (what a cache model could know; no labels, no
experiment parameters):
  0 leader step   1 probe step   2 filler step
  3 leader target access measured as an L3 hit (leader steps only; 0 otherwise)
  4 leader target line is new in this program
  5 leader pushers new in this program      6 leader pushers seen before in this program
  7 sim: leader lines loaded from DRAM      8 sim: leader lines hit for the first time since loaded
    (7-8: the leader sets replayed with rule "tl2" over target accesses and pushers; leader sets
     always keep, so this replay does not depend on the mode. The hand counter's events.)
Counts (5-8) enter the model as log1p(v) / 4.
Labels, at the step whose pushers cast the probe line out of the L2 (the castout):
  y      1 kept / 0 dropped / -1 no label
  ytype  line before the castout: 0 new fetch (L3 miss), 1 L3 hit, 2 accessed twice (L2 reuse)
  y_rep  the label in the repeated run (test recordings with REPEAT=1), else -1
Metadata: pf (pfresh in force), varying, gap (castout -> probe), prelude.

    python tl_keepdrop_dataset.py build <out dir> <recording dir> [--test] [--ms]   (train: 5% of programs -> val)
      --ms: mine labels from many-set recordings (tl_multiset_program.py): a follower line accessed
            again with no miss of another line in its set in between cannot have been evicted by
            replacement, so its hit / miss is the keep / drop of the castout after its previous access
    python tl_keepdrop_dataset.py baselines <dataset dir> [<fit dataset dir>]
"""
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from tl_keepdrop_program import KIND_FILLER, KIND_LEADER, KIND_PROBE, L2BAND, THR, labels_of
from tl_policy_model import L3Set

FEATS = ["leader_step", "probe_step", "filler_step", "leader_hit", "leader_new_line",
         "push_new", "push_seen", "sim_dram", "sim_first_hit"]
COUNT_COLS = [5, 6, 7, 8]


def ms_labels(d):
    """labels_of for many-set recordings (see --ms)."""
    tg, ln, ld, lat = d["target"], d["line"], d["leader"].astype(bool), d["lat"]
    out = {k: [] for k in ("step", "cast", "prev", "kept", "gap")}
    last, miss_count = {}, {}
    for s in range(len(tg)):
        t, x = int(tg[s]), int(ln[s])
        if not ld[s]:
            if (t, x) in last:
                p, mc = last[(t, x)]
                if miss_count.get(t, 0) == mc and lat[p] >= L2BAND and lat[s] >= L2BAND:
                    out["step"].append(s); out["cast"].append(p); out["prev"].append(0 if lat[p] >= THR else 1)
                    out["kept"].append(lat[s] < THR); out["gap"].append(s - p)
            if lat[s] >= THR:
                miss_count[t] = miss_count.get(t, 0) + 1
            last[(t, x)] = (s, miss_count.get(t, 0))
    return {k: np.array(v) for k, v in out.items()}


def from_ms(d):
    """Many-set recording -> the fields program_rows needs (follower steps count as probe steps)."""
    d = dict(d)
    d["kind"] = np.where(d["leader"] == 1, KIND_LEADER, KIND_PROBE)
    d["pf_step"] = np.full(len(d["kind"]), float(d["pfresh"]) if "pfresh" in d else 0.0, np.float32)
    d["varying"], d["prelude"] = False, 0
    return d


def program_rows(d, ms=False):
    kind, lat, T = d["kind"], d["lat"], len(d["kind"])
    X = np.zeros((T, len(FEATS)), np.float32)
    X[:, 0] = kind == KIND_LEADER; X[:, 1] = kind == KIND_PROBE; X[:, 2] = kind == KIND_FILLER
    lead = kind == KIND_LEADER
    X[:, 3] = lead & (lat < THR)
    seen_t, seen_p = set(), set()
    pushers = {}
    for s, k, x in zip(d["push_step"], d["push_set"], d["push_line"]):
        pushers.setdefault(int(s), []).append((int(k), int(x)))
    sims, hit_since = {}, {}
    for s in range(T):
        if not lead[s]:
            continue
        evs = [(int(d["gset"][s]), ("T", int(d["target"][s]), int(d["line"][s])))]
        key = (int(d["target"][s]), int(d["line"][s]))
        X[s, 4] = key not in seen_t; seen_t.add(key)
        for k, x in pushers.get(s, []):
            X[s, 5 + (x in seen_p)] += 1; seen_p.add(x)
            evs.append((k, ("P", x)))
        for k, line in evs:                                   # replay the leader sets (tl2)
            S = sims.setdefault(k, L3Set("tl2"))
            if S.lookup(line):
                if not hit_since.get(line, False):
                    X[s, 8] += 1; hit_since[line] = True
            else:
                S.access(line); X[s, 7] += 1; hit_since[line] = False
    y = np.full(T, -1, np.int8); yt = np.full(T, -1, np.int8); yr = np.full(T, -1, np.int8)
    gap = np.zeros(T, np.int16)
    lab = ms_labels(d) if ms else labels_of(d)
    y[lab["cast"]] = lab["kept"]; yt[lab["cast"]] = lab["prev"]; gap[lab["cast"]] = lab["gap"]
    if "lat_rep" in d:
        d2 = dict(d); d2["lat"], d2["lat2"] = d["lat_rep"], d["lat2_rep"]
        l2 = labels_of(d2)
        rep = dict(zip(l2["cast"], l2["kept"])); rprev = dict(zip(l2["cast"], l2["prev"]))
        for c, p in zip(lab["cast"], lab["prev"]):            # same castout and the same line type
            if c in rep and rprev[c] == p:
                yr[c] = rep[c]
    return X, y, yt, yr, gap


def build(out, recs, test, ms=False):
    files = [f for r in recs for f in sorted(glob.glob(f"{r}/prog_*.npz"))]
    T = max(len(np.load(f)["target"]) for f in files)
    N, F = len(files), len(FEATS)
    X = np.zeros((N, T, F), np.float32); M = np.zeros((N, T), bool)
    Y = np.full((N, T), -1, np.int8); YT = Y.copy(); YR = Y.copy(); PF = np.zeros((N, T), np.float32)
    GAP = np.zeros((N, T), np.int16); VAR = np.zeros(N, bool); PRE = np.zeros(N, np.int16)
    split = np.array(["test" if test else ("val" if (k * 2654435761) % 100 < 5 else "train") for k in range(N)])
    for k, f in enumerate(files):
        d = from_ms(np.load(f)) if ms else dict(np.load(f))
        x, y, yt, yr, gap = program_rows(d, ms)
        L = len(y)
        X[k, :L], M[k, :L], Y[k, :L], YT[k, :L], YR[k, :L], GAP[k, :L] = x, True, y, yt, yr, gap
        PF[k, :L] = d["pf_step"]; VAR[k] = bool(d["varying"]); PRE[k] = int(d["prelude"])
        if k % 500 == 0:
            print(f"  {k}/{N}", flush=True)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "data.npz", X=X, M=M, y=Y, ytype=YT, y_rep=YR, pf=PF, gap=GAP, varying=VAR,
                        prelude=PRE, split=split, source=np.array([f"{Path(f).parent.name}/{Path(f).name}" for f in files]))
    lab = Y >= 0
    meta = {"generator": "measure/experiments/tl_keepdrop_dataset.py", "created_utc": datetime.now(timezone.utc).isoformat(),
            "machine": "Tiger Lake i7-1185G7 (core clock pinned 1.8 GHz, uncore 2.4 GHz, prefetchers off, quiet)",
            "recordings": [str(r) for r in recs], "labels_from": "many-set mining (--ms)" if ms else "probe chains", "programs": N, "steps": T, "feats": FEATS, "count_cols": COUNT_COLS,
            "splits": {s: int((split == s).sum()) for s in np.unique(split)},
            "labels": int(lab.sum()), "kept_rate": round(float(Y[lab].mean()), 4),
            "labels_by_type": {str(t): int((YT == t).sum()) for t in range(3)},
            "kept_by_type": {str(t): round(float(Y[YT == t].mean()), 4) for t in range(3) if (YT == t).any()},
            "repeat_labels": int((YR >= 0).sum())}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def load(ddir):
    return dict(np.load(Path(ddir) / "data.npz"))


def counter_preds(D, up, down, thr=0.5, c0=1.0):
    """Hand counter (tl_counter_fit): c += up * first_hits - down * dram_loads, clamped to [0, 1],
    keep while c >= thr; an L3-hit line is always kept. Prediction at each step after its events."""
    N, T = D["M"].shape
    P = np.zeros((N, T), bool)
    for i in range(N):
        c = c0
        fh, dr = D["X"][i, :, 8], D["X"][i, :, 7]
        for t in range(T):
            c = min(1.0, max(0.0, c + up * fh[t] - down * dr[t]))
            P[i, t] = c >= thr
    return P | (D["ytype"] == 1)


def acc_report(name, D, P, sel):
    lab = (D["y"] >= 0) & sel
    ok = (P == (D["y"] == 1)) & lab
    parts = [f"all {ok.sum() / max(lab.sum(), 1):.4f}"]
    for t, nm in enumerate(("new", "L3hit", "L2reuse")):
        m = lab & (D["ytype"] == t)
        parts.append(f"{nm} {ok[m].sum() / m.sum():.4f}" if m.sum() else f"{nm} -")
    print(f"{name:42s} " + "  ".join(parts) + f"   (n {lab.sum()})")


def baselines(ddir, fit_dir=None):
    D = load(ddir)
    sel = np.broadcast_to((D["split"] != "train")[:, None], D["M"].shape)
    print(f"{ddir}: scored split(s) {sorted(set(D['split'][D['split'] != 'train']))}")
    acc_report("always keep", D, np.ones_like(D["M"]), sel)
    acc_report("keep iff L3-hit line", D, D["ytype"] == 1, sel)
    acc_report("hand counter (12-05 fit, sim events)", D, counter_preds(D, 0.012, 0.012 / 16), sel)
    if fit_dir:                                                 # refit up/down on the training split
        F = load(fit_dir); fsel = np.broadcast_to((F["split"] == "train")[:, None], F["M"].shape)
        sub = {k: (v[:400] if hasattr(v, "shape") and v.shape[:1] == F["M"].shape[:1] else v) for k, v in F.items()}
        fsub = fsel[:400]
        best = None
        for up in (0.003, 0.006, 0.012, 0.025, 0.05, 0.1):
            for r in (4, 8, 16, 32, 64, 128):
                P = counter_preds(sub, up, up / r)
                labm = (sub["y"] >= 0) & fsub
                a = ((P == (sub["y"] == 1)) & labm).sum() / labm.sum()
                if best is None or a > best[0]:
                    best = (a, up, up / r)
        print(f"  refit on 400 training programs: up {best[1]}, down {best[2]:.5f} (fit acc {best[0]:.4f})")
        acc_report("hand counter (refit)", D, counter_preds(D, best[1], best[2]), sel)
    if (D["y_rep"] >= 0).any():
        m = (D["y_rep"] >= 0) & (D["y"] >= 0)
        print(f"{'ceiling: run 1 vs run 2 (same programs)':42s} all {(D['y'][m] == D['y_rep'][m]).mean():.4f}  "
              + "  ".join(f"{nm} {(D['y'][m & (D['ytype'] == t)] == D['y_rep'][m & (D['ytype'] == t)]).mean():.4f}"
                          for t, nm in enumerate(("new", "L3hit", "L2reuse"))) + f"   (n {m.sum()})")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        args = [a for a in sys.argv[3:] if a not in ("--test", "--ms")]
        build(sys.argv[2], args, "--test" in sys.argv, "--ms" in sys.argv)
    else:
        baselines(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
