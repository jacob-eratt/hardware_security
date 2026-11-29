"""Does an L1 EVICTION update the line's replacement state in L2? VALIDATION split only.

The L2 model only sees accesses that missed L1. If, in this non-inclusive hierarchy,
L2 also updates a line's age when L1 evicts it, that information is invisible to the L2
model. Test with simple predictors on the real labels:
  (a) LRU on L2 accesses only                       (what the L2 model's inputs allow)
  (b) LRU where an L1 eviction ALSO refreshes the line in L2
  (c) LRU where EVERY access (L1 hits too) refreshes  (expected wrong: L2 does not see L1 hits)
L1 evictions are reconstructed with the trained L1 model (exact on this data); the event
order per access t is: L2 lookup of the missing line, then L1 fill, which evicts a line.

    PYTHONPATH=src python scripts/l1_eviction_hint.py --data-dir <three-tier dataset> --l1 runs/x/best.pt
"""
import argparse

import numpy as np
import pandas as pd
import torch

from cpl.model.slot_cache import slot_from_ckpt

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
ap.add_argument("--l1", required=True)
ap.add_argument("--l2-ways", type=int, default=16)
ap.add_argument("--max-streams", type=int, default=4000)
a = ap.parse_args()

df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
df = df[df.split == "val"].reset_index(drop=True).head(a.max_streams)
acc = [np.asarray(x, np.int64) for x in df.accesses]
tier = [np.where(np.asarray(p1) > 0.5, 0, np.where(np.asarray(p2) > np.asarray(p3), 1, 2))
        for p1, p2, p3 in zip(df.p_l1, df.p_l2, df.p_dram)]

m1 = slot_from_ckpt(torch.load(a.l1, map_location="cpu", weights_only=False)).eval()
evict = []                                   # per stream: evicted L1 line at each t (-1 = none)
l1_ok = 0; l1_n = 0
with torch.no_grad():
    for k in range(0, len(acc), 512):
        chunk = acc[k:k + 512]
        T = max(len(s) for s in chunk)
        A = torch.full((len(chunk), T), m1.N, dtype=torch.long)
        for r, s in enumerate(chunk):
            A[r, :len(s)] = torch.from_numpy(s)
        logits, cont = m1(A, return_contents=True)            # cont [B, T, W1], -1 = empty
        cont = cont.numpy(); hit = (logits > 0).numpy()
        for r, s in enumerate(chunk):
            L = len(s); ev = np.full(L, -1)
            prev = set()
            for t in range(L):
                cur = set(int(x) for x in cont[r, t] if x >= 0)
                gone = prev - cur
                if gone:
                    ev[t] = gone.pop()
                prev = cur
            evict.append(ev)
            l1_ok += int((hit[r, :L] == (tier[k + r] == 0)).sum()); l1_n += L
print(f"val streams {len(acc)}; L1 model accuracy on them {l1_ok / l1_n:.5f} (needed exact for this test)")


def lru_l2(s, tr, ev, mode, W):
    """Returns L2 hit predictions for the accesses that truly missed L1."""
    ways, last, preds, truths = [], {}, [], []
    for t, x in enumerate(s.tolist()):
        if tr[t] != 0:                                       # reaches L2
            if x in ways:
                preds.append(True)
            else:
                preds.append(False)
                if len(ways) == W:
                    ways.remove(min(ways, key=lambda y: last[y]))
                ways.append(x)
            last[x] = t
            truths.append(tr[t] == 1)
        elif mode == "every":                                # L1 hit also refreshes (if resident)
            if x in ways:
                last[x] = t
        if mode == "l1evict" and ev[t] >= 0 and ev[t] in ways:
            last[int(ev[t])] = t + 0.5                       # after the L2 lookup at t
    return np.array(preds), np.array(truths)


for mode, name in (("l2only", "(a) LRU, L2 accesses only"), ("l1evict", "(b) LRU + L1 eviction refreshes L2"),
                   ("every", "(c) LRU, every access refreshes")):
    P, Tr, ex = [], [], []
    for s, tr, ev in zip(acc, tier, evict):
        p, t_ = lru_l2(s, tr, ev, mode, a.l2_ways)
        P.append(p); Tr.append(t_); ex.append(bool((p == t_).all()))
    P, Tr = np.concatenate(P), np.concatenate(Tr)
    print(f"{name:40s} L2 accuracy {float((P == Tr).mean()):.4f}   streams fully right {np.mean(ex):.4f}")
