"""Tiger Lake L3: does a learned keep/drop model (cpl.train_keepdrop) fix the follower-set errors?
(RESULTS 12-05 section 19)

Replays many-set recordings (tl_multiset_program.py) per target set with rule "tl2", from an empty
set (as tl_multiset_slot_eval.py). Follower sets: on a miss the line is stored only if the keep/drop
model says keep (P(keep) > 0.5 for a new fetch at that step); an L3 hit keeps the line (99.98% in
section 18). Leader sets always keep. Compared with tl2 alone (always keep).

    python tl_keepdrop_l3_check.py <recording dir> <keep/drop run dir | "counter"> [...]
      "counter": the hand counter refitted in section 18 (up 0.05, down 0.00625, threshold 0.5)
(needs cache-policy-learning/src on PYTHONPATH)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tl_keepdrop_dataset import COUNT_COLS, from_ms, program_rows
from tl_policy_model import L3Set

THR = 160


_MODELS = {}


def keep_probs(run, X):
    from cpl.train_keepdrop import KeepDropGRU
    if run not in _MODELS:
        ck = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=False)
        feats = [int(v) for v in ck["args"]["feats"].split(",")] if ck["args"].get("feats") else None
        model = KeepDropGRU(ck["n_in"], ck["args"]["hidden"], ck["args"]["layers"])
        model.load_state_dict(ck["model"]); model.eval()
        _MODELS[run] = (model, feats)
    model, feats = _MODELS[run]
    Xn = X.copy()
    for c in COUNT_COLS:
        Xn[..., c] = np.log1p(Xn[..., c]) / 4
    if feats is not None:
        Xn = Xn[..., feats]
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(Xn)[None]))[0].numpy()     # [T, 3]


def counter_keep(X, up=0.05, down=0.00625, thr=0.5):
    c, out = 1.0, np.zeros(len(X), bool)
    for t in range(len(X)):
        c = min(1.0, max(0.0, c + up * X[t, 8] - down * X[t, 7]))
        out[t] = c >= thr
    return out


def replay(d, keep_new=None):
    """Per-set tl2 replay; keep_new[t] = store a missed follower line at step t. Returns (ok, leader)."""
    tg, ln, ld, hit = d["target"], d["line"], d["leader"].astype(bool), d["lat"] < THR
    sets = {}
    ok = np.zeros(len(tg), bool)
    for s in range(len(tg)):
        S = sets.setdefault(int(tg[s]), L3Set("tl2"))
        x = int(ln[s])
        p = S.lookup(x)
        if not p and (ld[s] or keep_new is None or keep_new[s]):
            S.access(x)
        ok[s] = p == hit[s]
    return ok, ld


def main():
    rec, runs = sys.argv[1], sys.argv[2:]
    files = sorted(glob.glob(f"{rec}/prog_*.npz"))
    res = {"tl2 (always keep)": [[], []]}
    for r in runs:
        res[f"tl2 + keep/drop {Path(r).name}"] = [[], []]
    for f in files:
        d = from_ms(np.load(f))
        X = program_rows(d, ms=True)[0]
        ok, ld = replay(d)
        res["tl2 (always keep)"][0].append(ok); res["tl2 (always keep)"][1].append(ld)
        for r in runs:
            if r == "counter":
                kn = counter_keep(X)
            else:
                kn = keep_probs(r, X)[:, 0] > 0.5
            ok, ld = replay(d, kn)
            res[f"tl2 + keep/drop {Path(r).name}"][0].append(ok); res[f"tl2 + keep/drop {Path(r).name}"][1].append(ld)
    print(f"{rec}: {len(files)} programs")
    print(f"{'':44s} {'all':>8s} {'leader':>8s} {'follower':>9s}")
    out = {}
    for nm, (oks, lds) in res.items():
        ok, ld = np.concatenate(oks), np.concatenate(lds)
        out[nm] = {"all": float(ok.mean()), "leader": float(ok[ld].mean()), "follower": float(ok[~ld].mean())}
        print(f"{nm:44s} {ok.mean():8.4f} {ok[ld].mean():8.4f} {ok[~ld].mean():9.4f}")
    return out


if __name__ == "__main__":
    main()
