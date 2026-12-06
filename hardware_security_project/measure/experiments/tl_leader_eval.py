"""Tiger Lake L3 leader sets: how close is each predictor to 99%? (RESULTS 12-06)

Leader sets always keep, so their hit / miss depends only on the in-set replacement rule. Scores
the hand rules ("tl", "tl2") and trained models (cpl.train_hindsight slot models, cpl.train_hits GRUs
running free) on the LEADER streams
of long-program recordings (tl_long_follower.py npz: seq [P, T], lat [P, R, T], follower [P]),
against the majority of the R runs, plus the noise ceiling (single runs vs the majority), and
breaks tl2's errors down by the line's gap (accesses since its last access) and direction.

    python tl_leader_eval.py <npz> [<run dir> ...]
(run dirs need cache-policy-learning/src on PYTHONPATH)
"""
import sys

import numpy as np

from tl_policy_model import L3Set

THR = 160
GAPS = [0, 4, 8, 12, 16, 24, 32, 48, 64, 10 ** 9]


def rule_preds(seqs, kind):
    out = []
    for s in seqs:
        S = L3Set(kind); p = []
        for x in s:
            h = S.lookup(int(x))
            if not h:
                S.access(int(x))
            p.append(h)
        out.append(p)
    return np.array(out, bool)


def model_preds(seqs, run):
    """A cpl.train_hindsight slot model or a cpl.train_hits GRU (sequence only), running free."""
    import os
    import torch
    best = torch.load(f"{run}/best.pt", map_location="cpu", weights_only=False)
    if "d_way" in best["args"]:
        from cpl.model.slot_cache import slot_from_ckpt
        ck = torch.load(f"{run}/last.pt", map_location="cpu", weights_only=False) if os.path.exists(f"{run}/last.pt") else best
        ck["model"] = best["model"]
        model = slot_from_ckpt(ck).eval()
    else:
        from cpl.model.hit_gru import gru_from_ckpt
        if best["args"].get("feed_outcomes") or best["args"].get("hint"):
            raise ValueError(f"{run}: needs past outcomes / hints, not a free-running model")
        model = gru_from_ckpt(best).eval()
    with torch.no_grad():
        return (model(torch.from_numpy(np.asarray(seqs, np.int64))) > 0).numpy()


def gaps_of(seqs):
    G = np.zeros(seqs.shape, np.int64)
    for i, s in enumerate(seqs):
        last = {}
        for t, x in enumerate(s):
            G[i, t] = t - last[x] if x in last else -1
            last[x] = t
    return G


def main():
    d = np.load(sys.argv[1]); runs = sys.argv[2:]
    m = ~d["follower"].astype(bool)
    seqs, lat, pool = d["seq"][m], d["lat"][m], d["pool"][m]
    pat = d["pattern"][m] if "pattern" in d.files else np.array(["local"] * len(seqs))
    H = lat < THR                                              # [P, R, T]
    maj = H.mean(1) > 0.5
    R = H.shape[1]
    print(f"{sys.argv[1]}: {len(seqs)} leader programs x {seqs.shape[1]} accesses, {R} runs each")
    print(f"  noise: a single run agrees with the majority {(H == maj[:, None]).mean():.4f}; "
          f"two runs agree {np.mean([(H[:, a] == H[:, b]).mean() for a in range(R) for b in range(a + 1, R)]):.4f}")
    preds = {"rule tl": rule_preds(seqs, "tl"), "rule tl2": rule_preds(seqs, "tl2")}
    for r in runs:
        preds[f"model {r.rstrip('/').split('/')[-1]}"] = model_preds(seqs, r)
    pats = sorted(set(pat))
    pools = [(12, 16), (17, 20), (21, 24), (25, 32)]
    print(f"  {'predictor':30s} {'all':>7s} " + " ".join(f"{p:>8s}" for p in pats)
          + " " + " ".join(f"pool{a}-{b:<3d}" for a, b in pools))
    for nm, P in preds.items():
        ok = P == maj
        cells = [f"{ok[pat == p].mean():8.4f}" for p in pats]
        cells += [f"{ok[(pool >= a) & (pool <= b)].mean():10.4f}" if ((pool >= a) & (pool <= b)).any() else f"{'-':>10s}"
                  for a, b in pools]
        print(f"  {nm:30s} {ok.mean():7.4f} " + " ".join(cells))
    G = gaps_of(seqs)
    P = preds["rule tl2"]
    print("  rule tl2 errors by gap (accesses since the line's last access; first accesses excluded):")
    print(f"    {'gap':>9s} {'share':>6s} {'acc':>7s} {'pred hit, miss':>15s} {'pred miss, hit':>15s} {'share of errors':>15s}")
    err = (P != maj) & (G >= 0)
    for a, b in zip(GAPS[:-1], GAPS[1:]):
        g = (G >= a) & (G < b)
        if g.sum() == 0:
            continue
        print(f"    {a:>3d}-{min(b - 1, 999):<5d} {g.mean():6.3f} {(P == maj)[g].mean():7.4f} "
              f"{(P & ~maj)[g].mean():15.4f} {(~P & maj)[g].mean():15.4f} {err[g].sum() / max(err.sum(), 1):15.3f}")
    print(f"    first accesses: {(G < 0).mean():.3f} of accesses, acc {(P == maj)[G < 0].mean():.4f}")


if __name__ == "__main__":
    main()
