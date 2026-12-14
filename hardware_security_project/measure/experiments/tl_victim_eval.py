"""Tiger Lake L3: given the TRUE set contents, how often does a predictor pick the right victim?

Data: tl_hit_trace.py outputs (*_out.json): random programs in one exact set, the whole set probed
after every step (5 trials each), so the contents after each step and the line evicted by each miss
in a full set are measured. Every predictor is kept on the measured contents (teacher forcing): at
each eviction it names a victim from its own state, is scored, and then the TRUE victim is applied.

Predictors: slot models (cpl.train_hindsight runs, through the model's `chooser` hook), the hand
rules tl / tl2 (tl_policy_model.py; forced insertion into the true victim's way), LRU, FIFO, random.
A program stops being scored at the first step the measurement does not explain (a hit that loses a
line, a miss that evicts 0 or 2+ lines, a miss into a non-full set that evicts something).

    python tl_victim_eval.py <out.json> [...] --runs <run dir> [...]
(run dirs need cache-policy-learning/src on PYTHONPATH)
"""
import argparse
import copy
import json

import numpy as np

from tl_policy_model import L3Set

W = 12


def events_of(prog):
    """Per scored step t (load seq[t]): (contents before as set, victim or None, unsure flag).
    Returns (seq ids, steps dict t -> victim id or None for hit/fill, first t, last t + 1, why stopped)."""
    seq = prog["seq"]
    names = list(dict.fromkeys(seq)); ix = {n: i for i, n in enumerate(names)}
    cuts = sorted(prog["cuts"], key=lambda c: c["cut"])
    c0 = cuts[0]["cut"]
    cont = []
    for n in seq[:c0 - 1]:                     # before the first probe: assume plain fills / hits
        if n not in cont:
            cont.append(n)
    if len(cont) > W:
        return None
    cont = set(cont)
    steps, unsure, stop = {}, {}, "end"
    for c in cuts:
        t = c["cut"] - 1; x = seq[t]
        new = {n for n, p in c["present"].items() if p > 0.5}
        uns = any(0 < p < 1 for p in c["present"].values())
        if x in cont:
            ok, v = new == cont, None
        elif len(cont) < W:
            ok, v = new == cont | {x}, None
        else:
            gone = cont - new
            ok = len(gone) == 1 and new == (cont - gone) | {x}
            v = next(iter(gone)) if ok else None
        if not ok:
            stop = f"unexplained at step {t}"
            break
        steps[t] = None if v is None else ix[v]; unsure[t] = uns
        cont = new
    last = max(steps) + 1 if steps else c0 - 1
    return [ix[n] for n in seq], steps, unsure, c0 - 1, last, stop


def rule_eval(seq, steps, last, kind):
    S = L3Set(kind); res = {}
    for t in range(last):
        x = seq[t]
        if S.lookup(x):
            S.access(x); continue
        v_true = steps.get(t)
        if v_true is None or None in S.tag:      # fill (or before the probes start)
            S.access(x); continue
        T = copy.deepcopy(S); v_pred = T.access(x)
        res[t] = v_pred == v_true
        if res[t]:
            S = T; continue
        i = S.tag.index(v_true)                  # force the true victim's way
        if kind == "tl2":
            S.clock += 1; S.tag[i], S.t[i], S.age[i] = x, S.clock, 1; S._age_others(i)
        else:
            S.clock += 1; aged = False
            while S._no3():
                S.age = [min(3, a + 1) for a in S.age]; aged = True
            S.tag[i], S.t[i], S.age[i] = x, S.clock, 2
            if kind == "tl" and (aged or S._no3()):
                S.age[i] = 1
    return res


def simple_eval(seq, steps, last, kind, rng):
    cont, lu, ins, res = [], {}, {}, {}
    for t in range(last):
        x = seq[t]
        if x in cont:
            lu[x] = t; continue
        v_true = steps.get(t)
        if v_true is not None and len(cont) == W:
            if kind == "lru":
                p = min(cont, key=lambda y: lu[y])
            elif kind == "fifo":
                p = min(cont, key=lambda y: ins[y])
            else:
                p = cont[int(rng.integers(W))]
            res[t] = p == v_true
            cont.remove(v_true)
        cont.append(x); lu[x] = ins[x] = t
    return res


def model_eval(model, seq, steps, last):
    import torch
    res = {}
    acc = torch.tensor([seq[:last]], dtype=torch.long)

    def chooser(t, ls, score):
        l = ls[0].tolist(); x = seq[t]
        z = torch.zeros(1, W)
        if x in l:
            return z, torch.ones(1)
        if model.N in l:                         # fill: lowest empty way
            z[0, l.index(model.N)] = 1; return z, torch.zeros(1)
        v_true = steps[t]
        pick = int(score[0, :W].argmax())
        res[t] = l[pick] == v_true
        z[0, l.index(v_true)] = 1
        return z, torch.zeros(1)

    with torch.no_grad():
        model(acc, chooser=chooser)
    return res


def load_model(run):
    import os
    import torch
    from cpl.model.slot_cache import slot_from_ckpt
    best = torch.load(f"{run}/best.pt", map_location="cpu", weights_only=False)
    ck = torch.load(f"{run}/last.pt", map_location="cpu", weights_only=False) if os.path.exists(f"{run}/last.pt") else best
    ck["model"] = best["model"]
    m = slot_from_ckpt(ck).eval()
    if m.side_dim or m.counter_input or m.psel_mid:
        raise ValueError(f"{run}: needs side inputs; not supported here")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    models = {r.rstrip("/").split("/")[-1]: load_model(r) for r in a.runs}
    rng = np.random.default_rng(0)
    for f in a.files:
        progs = json.load(open(f))
        R = {}; uns_all = []; nprog = nstop = 0
        for name, p in progs.items():
            ev = events_of(p)
            if ev is None:
                continue
            seq, steps, unsure, first, last, stop = ev
            nprog += 1; nstop += stop != "end"
            preds = {"random": simple_eval(seq, steps, last, "random", rng),
                     "fifo": simple_eval(seq, steps, last, "fifo", rng),
                     "lru": simple_eval(seq, steps, last, "lru", rng),
                     "rule tl": rule_eval(seq, steps, last, "tl"),
                     "rule tl2": rule_eval(seq, steps, last, "tl2")}
            for mn, m in models.items():
                preds[f"slot {mn}"] = model_eval(m, seq, steps, last)
            ts = sorted(preds["lru"])
            uns_all += [unsure[t] for t in ts]
            for k, v in preds.items():
                assert sorted(v) == ts, (k, name)
                R.setdefault(k, []).extend(v[t] for t in ts)
        U = np.array(uns_all, bool)
        print(f"{f}: {nprog} programs ({nstop} stopped early at a step the measurement does not explain), "
              f"{len(U)} evictions from a full set ({U.sum()} with a not-unanimous probe)")
        print(f"  {'predictor':36s} {'right victim':>12s} {'unanimous only':>15s}")
        for k, v in R.items():
            v = np.array(v)
            print(f"  {k:36s} {v.mean():12.3f} {v[~U].mean():15.3f}")


if __name__ == "__main__":
    main()
