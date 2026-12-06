"""Tiger Lake L3: score trained single-set models (cpl.train_hindsight slot models) on the realistic
many-set programs (tl_multiset_program.py recordings), next to the hand-written rules.

Each program is cut into one stream per target set (its accesses in program order). Line ids: the
set's reused lines get 0..15; every one-off line (leader streaming phases) its own id from 100 up. The
slot model only compares ids for equality (32 = empty marker), so ids above 31 are safe here, and no
id is ever shared by two lines (recycling ids biased the comparison toward the rule used to check it).
Streams start from an empty set (the recorder flushes the pools first). Follower sets stay in keep
mode in these recordings, so a single-set model applies to every set.

    python tl_multiset_slot_eval.py <recording dir> <run dir> [<run dir> ...]
(run dir: a train_hindsight run with best.pt and last.pt; needs cache-policy-learning on PYTHONPATH)
"""
import glob
import sys

import numpy as np

from tl_policy_model import L3Set

THR = 160
N = 32


def streams(rec):
    out = []                                        # (ids, hits, leader)
    reused_live = 0
    for f in sorted(glob.glob(f"{rec}/prog_*.npz")):
        d = np.load(f)
        tg, ln, ld, hit = d["target"], d["line"], d["leader"], d["lat"] < THR
        for t in np.unique(tg):
            m = tg == t
            lines, h, lead = ln[m], hit[m], bool(ld[m][0])
            cnt = {}
            for x in lines:
                cnt[int(x)] = cnt.get(int(x), 0) + 1
            ids, idmap, nxt, pool_next = [], {}, 100, 0
            for x in lines:
                x = int(x)
                if x not in idmap:
                    if cnt[x] > 1:
                        idmap[x] = pool_next; pool_next += 1
                    else:
                        idmap[x] = nxt; nxt += 1
                ids.append(idmap[x])
            assert pool_next <= 16, pool_next
            out.append((np.array(ids), h, lead))
            reused_live += nxt - 100
    return out, reused_live


def rule_acc(ss, kind):
    ok = n = 0
    for ids, h, _ in ss:
        S = L3Set(kind)
        for i, hx in zip(ids, h):
            p = S.lookup(int(i))
            if not p:
                S.access(int(i))
            ok += p == hx; n += 1
    return ok / n


def model_acc(ss, run):
    import torch
    from cpl.model.slot_cache import slot_from_ckpt
    from cpl.train_hits import evaluate
    ck = torch.load(f"{run}/last.pt", map_location="cpu", weights_only=False)
    ck["model"] = torch.load(f"{run}/best.pt", map_location="cpu", weights_only=False)["model"]
    model = slot_from_ckpt(ck).eval()
    T = max(len(s[0]) for s in ss)
    A = np.full((len(ss), T), N, np.int64); P = np.zeros((len(ss), T), np.float32); M = np.zeros((len(ss), T), bool)
    for k, (ids, h, _) in enumerate(ss):
        A[k, :len(ids)] = ids; P[k, :len(h)] = h; M[k, :len(ids)] = True
    data = {"A": A, "P": P, "M": M, "lens": M.sum(1)}
    with torch.no_grad():
        return evaluate(model, data, "cpu")["acc"]


def main():
    rec, runs = sys.argv[1], sys.argv[2:]
    ss, reused = streams(rec)
    groups = {"all": ss, "leader sets": [s for s in ss if s[2]], "follower sets": [s for s in ss if not s[2]]}
    n_acc = {k: sum(len(s[0]) for s in v) for k, v in groups.items()}
    print(f"{len(ss)} per-set streams, {n_acc['all']} accesses (leader {n_acc['leader sets']}, follower "
          f"{n_acc['follower sets']}); one-off lines: {reused}")
    rows = [("rule tl", lambda g: rule_acc(g, "tl")), ("rule tl2", lambda g: rule_acc(g, "tl2"))]
    rows += [(f"model {r.rstrip('/').split('/')[-1]}", lambda g, r=r: model_acc(g, r)) for r in runs]
    print(f"{'':34s}" + "".join(f"{k:>16s}" for k in groups))
    for nm, fn in rows:
        print(f"{nm:34s}" + "".join(f"{fn(g):16.4f}" for g in groups.values()), flush=True)


if __name__ == "__main__":
    main()
