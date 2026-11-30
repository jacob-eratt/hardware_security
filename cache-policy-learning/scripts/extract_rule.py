"""Read the replacement rule out of a trained DISCRETE model (cpl.model.discrete_slot), then
check the extracted rule as a standalone simulator. Nothing here assumes a policy family.

1. Run the model along the TRUE history (true victims applied, as in eviction_accuracy.py) and
   record per access and way: state before, role (used by a hit / used by a fill / not used),
   empty flag, the used way's state, the other ways' states, and the state after. At every
   eviction record the MODEL's pick (its argmax score) with the states before.
2. Transitions: for growing sets of context features, how much of the next state does the
   (majority) table explain? The smallest set reaching 100% is the extracted transition rule.
3. Victims: is the model's pick "the highest-priority state present, tie-break by position"?
   A priority order over states is fitted from the picks; coverage is reported. If it is not
   100%, the description is too simple, and the report says so.
4. Simulate the extracted tables + victim rule from the start state on held-out streams and
   compare per access with the model and the labels (the verify step).
5. Optional --rule-ages (DIAGNOSIS ONLY, needs the answer key): co-occurrence of model states
   with the fitted rule's ages.

    PYTHONPATH=src python scripts/extract_rule.py --ckpt runs/x/best.pt --data-dir D [--split val]
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import torch

from cpl.model.slot_cache import slot_from_ckpt
from cpl.train_hindsight import load_filled_way
from cpl.train_hits import iterate, load_streams

ROLE = {0: "not used", 1: "hit", 2: "filled"}


class Recorder:
    """Applies the true way at every access; records the model's pick at evictions."""

    def __init__(self, A, M, F, N):
        self.A, self.M, self.F, self.N = A, M, F, N
        self.picks = {}                                    # (row, t) -> model pick

    def __call__(self, t, way_lines, score):
        lines = way_lines.cpu().numpy(); sc = score.detach().cpu().numpy()
        B, W = sc.shape
        v = np.zeros((B, W), np.float32); ph = np.zeros(B, np.float32)
        for i in range(B):
            if not self.M[i, t]:
                continue
            b = int(self.A[i, t]); w = int(self.F[i, t])
            if (lines[i] == b).any():
                ph[i] = 1.0
            else:
                if not (lines[i] == self.N).any():
                    self.picks[(i, t)] = int(np.argmax(sc[i]))
                v[i, w] = 1.0
        return torch.from_numpy(v), torch.from_numpy(ph)


def collect(model, data, F, bs):
    """Rows of per-way transitions and eviction records along the true history."""
    trans, evs = [], []
    row0 = 0
    for A, P, M, kw in iterate(data, bs, False, None):
        An, Mn = A.numpy(), M.numpy() > 0
        B, T = An.shape
        Fb = F[row0: row0 + B, :T].astype(np.int64)
        rec = Recorder(An, Mn, Fb, model.N)
        with torch.no_grad():
            _, st = model(A, chooser=rec, return_states=True, **kw)
        st = st.numpy()                                              # [B,T,W] states before
        W = st.shape[-1]
        for i in range(B):
            L = int(Mn[i].sum()); line = [None] * W
            for t in range(L - 1):
                b = int(An[i, t]); w = int(Fb[i, t]); z = st[i, t]; zn = st[i, t + 1]
                hit = b in line
                empty = np.array([x is None for x in line])
                if (i, t) in rec.picks:
                    evs.append((tuple(z.tolist()), rec.picks[(i, t)], w, tuple(empty.tolist())))
                for j in range(W):
                    role = 0 if j != w else (1 if hit else 2)
                    others = tuple(sorted(Counter(np.delete(z, j).tolist()).items()))
                    anyk = tuple(sorted(set(np.delete(z, j).tolist())))
                    trans.append((int(z[j]), role, int(z[w]), anyk, others, j, bool(empty[j]), int(zn[j])))
                if not hit:
                    line[w] = b
        row0 += B
    return trans, evs


FEATURES = [  # (name, key function over a transition row)
    ("own state + role", lambda r: (r[0], r[1])),
    ("+ used way's state", lambda r: (r[0], r[1], r[2])),
    ("+ which states the other ways hold", lambda r: (r[0], r[1], r[2], r[3])),
    ("+ how many ways hold each state", lambda r: (r[0], r[1], r[2], r[4])),
    ("+ own position + empty", lambda r: (r[0], r[1], r[2], r[4], r[5], r[6])),
]


def fit_table(rows, key):
    tab = defaultdict(Counter)
    for r in rows:
        tab[key(r)][r[-1]] += 1
    explained = sum(c.most_common(1)[0][1] for c in tab.values())
    return {k: c.most_common(1)[0][0] for k, c in tab.items()}, explained / max(len(rows), 1), len(tab)


def fit_victim(evs, K):
    """Priority over states (higher = evicted first) from pairwise preferences, then tie-break."""
    beats = np.zeros((K, K))
    for z, pick, _, empty in evs:
        for k in set(z):
            if k != z[pick]:
                beats[z[pick], k] += 1
    score = beats.sum(1) - beats.sum(0)
    order = [int(k) for k in np.argsort(-score)]                    # most preferred victim state first
    rank = {k: r for r, k in enumerate(order)}
    tie = Counter(); ok = 0
    for z, pick, _, _ in evs:
        best = min(rank[k] for k in z)
        cand = [j for j, k in enumerate(z) if rank[k] == best]
        if z[pick] == order[best]:
            tie["leftmost" if pick == cand[0] else "rightmost" if pick == cand[-1] else "other"] += 1
            ok += 1
    return order, ok / max(len(evs), 1), dict(tie)


def simulate(a, W, K, z0, table, key_name, order, tie):
    """The extracted machine on one stream: per access hit (bool) and way used."""
    key = dict(FEATURES)[key_name]
    rank = {k: r for r, k in enumerate(order)}
    z = list(z0); line = [None] * W; pos = {}; hits = []
    for b in a:
        hit = b in pos
        if hit:
            w = pos[b]
        elif None in line:
            w = line.index(None)
        else:
            best = min(rank.get(k, K) for k in z)
            cand = [j for j, k in enumerate(z) if rank.get(k, K) == best]
            w = cand[0] if tie == "leftmost" else cand[-1]
            del pos[line[w]]
        empty = [x is None for x in line]
        if not hit:
            line[w] = b; pos[b] = w
        new = []
        for j in range(W):
            role = 0 if j != w else (1 if hit else 2)
            others = tuple(sorted(Counter(z[:j] + z[j + 1:]).items()))
            anyk = tuple(sorted(set(z[:j] + z[j + 1:])))
            r = (z[j], role, z[w], anyk, others, j, empty[j], None)
            new.append(table.get(key(r), z[j]))                        # unseen context: keep
        z = new; hits.append(hit)
    return np.array(hits)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--fit-split", default="train", help="split the tables are read from")
    ap.add_argument("--max-streams", type=int, default=400)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--rule-ages", action="store_true", help="DIAGNOSIS: compare states with the rule's ages")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if "test" in (a.split, a.fit_split):
        raise SystemExit("extraction runs on train/val only")
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False)).eval()
    W, K, N = model.W, model.K, model.N
    z0 = model._hard(model.z0).argmax(-1).tolist()
    res = {"ckpt": a.ckpt, "K": K, "start_state": z0}

    fit = load_streams(a.data_dir, a.fit_split, N)
    Ff = load_filled_way(a.data_dir, a.fit_split)
    n = min(a.max_streams, len(fit["lens"]))
    fit = {k: v[:n] for k, v in fit.items()}
    trans, evs = collect(model, fit, Ff[:n], a.bs)
    used = Counter(r[0] for r in trans)
    print(f"{n} {a.fit_split} streams: {len(trans):,} way-steps, {len(evs):,} evictions; "
          f"start state {z0}; states used {dict(sorted(used.items()))} of K={K}")
    res["states_used"] = {str(k): v for k, v in sorted(used.items())}

    best = None
    res["transition_fits"] = {}
    for name, key in FEATURES:
        table, share, n_keys = fit_table(trans, key)
        res["transition_fits"][name] = {"explained": share, "contexts": n_keys}
        print(f"  transition from [{name}]: explains {share:.4%} of next states ({n_keys} contexts)")
        if best is None and share >= 0.9999:
            best = (name, table)
    if best is None:
        name, key = FEATURES[-1]; best = (name, fit_table(trans, key)[0])
        print("  no feature set explains the transitions fully; using the richest")
    name, table = best
    res["chosen_transition"] = name
    if name == FEATURES[0][0] or name == FEATURES[1][0]:
        print(f"  transition table [{name}]:")
        for k in sorted(table):
            print(f"    {k} -> {table[k]}")

    order, vshare, tie = fit_victim(evs, K)
    tie_rule = max(tie, key=tie.get) if tie else "leftmost"
    res["victim"] = {"priority_order": order, "explained": vshare, "tie_break": tie}
    print(f"  victim: highest-priority state present, order {order}: explains {vshare:.4%}; "
          f"tie-break {tie}")

    val = load_streams(a.data_dir, a.split, N)
    m = min(a.max_streams, len(val["lens"]))
    agree_m = agree_l = tot = 0
    for A, P, M, kw in iterate({k: v[:m] for k, v in val.items()}, a.bs, False, None):
        pm = (model(A, **kw) > 0).numpy(); Mn = M.numpy() > 0; Pn = P.numpy() > 0.5
        for i in range(A.shape[0]):
            L = int(Mn[i].sum())
            h = simulate(A[i, :L].tolist(), W, K, z0, table, name, order, tie_rule)
            agree_m += int((h == pm[i, :L]).sum()); agree_l += int((h == Pn[i, :L]).sum()); tot += L
    res["verify"] = {"split": a.split, "streams": m, "accesses": tot,
                     "extracted_vs_model": agree_m / tot, "extracted_vs_labels": agree_l / tot}
    print(f"  VERIFY on {m} {a.split} streams ({tot:,} accesses): extracted rule agrees with the model "
          f"{agree_m / tot:.4%}, with the labels {agree_l / tot:.4%}")

    if a.rule_ages:                                                    # answer key, diagnosis only
        import sys
        sys.path.insert(0, "scripts")
        from eviction_accuracy import rule_history
        co = Counter()
        rows = 0
        for A, P, M, kw in iterate({k: v[:n] for k, v in fit.items()}, a.bs, False, None):
            Mn = M.numpy() > 0; Fb = Ff[rows: rows + A.shape[0], :A.shape[1]].astype(np.int64)
            _, st = model(A, chooser=Recorder(A.numpy(), Mn, Fb, N), return_states=True, **kw)
            for i in range(A.shape[0]):
                L = int(Mn[i].sum())
                _, _, _, ages = rule_history(A[i, :L].tolist(), W)
                for t in range(L):
                    for j in range(W):
                        co[(int(st[i, t, j]), int(ages[t, j]))] += 1
            rows += A.shape[0]
        print("  DIAGNOSIS (answer key): model state vs rule age (counts)")
        for k in sorted({s for s, _ in co}):
            print(f"    state {k}: " + ", ".join(f"age {g}: {co[(k, g)]}" for g in range(4)))
        res["state_vs_rule_age"] = {f"{s},{g}": c for (s, g), c in co.items()}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
