"""What do the lines L2 actually evicts have in common? VALIDATION split only.

Residency is kept consistent with the hardware labels (cpl.train_hindsight's hindsight
rules, no exploration), as during training. At every replacement decision where the
labels leave exactly ONE possible victim, that victim is certain. For it we record:
  recency rank   0 = most recently used ... W-1 = least recently used (LRU)
  insertion rank 0 = newest arrival     ... W-1 = oldest arrival   (FIFO)
  hits since it arrived (L2 hits), and the way it was filled into (fill order)
and compare with what LRU / FIFO / "fewest hits first" would have picked.

    PYTHONPATH=src python scripts/victim_features.py --data-dir <..._l2> --ckpt runs/x/best.pt
"""
import argparse
from collections import Counter

import numpy as np
import torch

from cpl.model.slot_cache import slot_from_ckpt
from cpl.train_hindsight import HindsightChooser
from cpl.train_hits import iterate, load_streams


class FeatureChooser(HindsightChooser):
    def __init__(self, A, P, M, n_blocks, rec):
        super().__init__(A, P, M, explore=0.0, conf_weight=False, n_blocks=n_blocks)
        B = self.A.shape[0]
        self.ins = np.full((B, n_blocks + 1), -1, np.int64)      # arrival time of the line now held
        self.hits = np.zeros((B, n_blocks + 1), np.int64)        # L2 hits since arrival
        self.rec = rec

    def __call__(self, t, way_lines, score):
        lines = way_lines.cpu().numpy(); B, W = lines.shape
        forced = {}
        for i in range(B):
            if not self.M[i, t]:
                continue
            b = int(self.A[i, t])
            if self.lab[i, t] or (lines[i] == b).any() or (lines[i] == self.N).any():
                continue
            al = self._allowed(i, t, lines[i])
            if len(al) == 1:
                forced[i] = al[0]
        v, ph = super().__call__(t, way_lines, score)            # applies the (allowed) victim, updates last
        vv = v.cpu().numpy()
        for i in range(B):
            if not self.M[i, t]:
                continue
            b = int(self.A[i, t])
            if i in forced:
                w = forced[i]
                ls = [int(x) for x in lines[i]]
                last = np.array([self.last[i, x] if x != b else -1 for x in ls], float)   # before this access
                last[w] = self.last[i, ls[w]]
                ins = np.array([self.ins[i, x] for x in ls], float)
                hits = np.array([self.hits[i, x] for x in ls])
                rec_rank = int((last > last[w]).sum())           # how many lines used more recently
                ins_rank = int((ins > ins[w]).sum())
                self.rec["rec"].append(rec_rank); self.rec["ins"].append(ins_rank)
                self.rec["hits"].append(int(min(hits[w], 3)))
                self.rec["way"].append(w)
                self.rec["lru_pick_ok"].append(int(np.argmin(last)) == w)
                self.rec["fifo_pick_ok"].append(int(np.argmin(ins)) == w)
                self.rec["min_hits"].append(int(hits[w] == hits.min()))
                self.rec["hits_set"].append(tuple(sorted(Counter(np.minimum(hits, 3)).items())))
            # bookkeeping for the line accessed at t
            if self.lab[i, t]:
                self.hits[i, b] += 1
            elif vv[i].any():
                self.ins[i, b] = t; self.hits[i, b] = 0
        return v, ph


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False)).eval()
    data = load_streams(a.data_dir, "val", model.N)
    rec = {k: [] for k in ("rec", "ins", "hits", "way", "lru_pick_ok", "fifo_pick_ok", "min_hits", "hits_set")}
    for A, P, M, kw in iterate(data, 512, False, None):
        model(A, chooser=FeatureChooser(A, P, M, model.N, rec), **kw)
    n = len(rec["rec"])
    W = model.W
    print(f"decisions with exactly one possible victim: {n}")
    print(f"LRU would have picked it: {np.mean(rec['lru_pick_ok']):.3f}   FIFO: {np.mean(rec['fifo_pick_ok']):.3f}   "
          f"a line with the fewest hits: {np.mean(rec['min_hits']):.3f}")
    for k, label in (("rec", "victim's recency rank (W-1 = least recently used)"),
                     ("ins", "victim's insertion rank (W-1 = oldest arrival)"),
                     ("hits", "victim's L2 hits since arrival (3 = 3+)"),
                     ("way", "victim's way (fill order)")):
        c = Counter(rec[k])
        print(f"\n{label}:")
        print("   " + "  ".join(f"{x}:{c.get(x, 0)}" for x in range(W if k in ("rec", "ins", "way") else 4)))


if __name__ == "__main__":
    main()
