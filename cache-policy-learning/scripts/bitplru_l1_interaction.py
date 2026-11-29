"""bit-PLRU (MRU) L2 plus possible L1 -> L2 interactions, on real streams. VALIDATION only.

L1 evictions are reconstructed with the trained (exact) L1 model. Per access t the order
is: L1 lookup; on an L1 miss the L2 lookup (and DRAM fill into L2 on an L2 miss); then
the L1 fill, which evicts line y from L1. Variants of how L2 reacts:
  base       bit cleared on every L2 access (lookup hit or fill), L1 events invisible
  evict_clr  an L1 eviction of y also clears y's L2 bit (as if y were accessed)
  evict_set  an L1 eviction of y SETS y's L2 bit (y becomes a candidate)
  l1hit_clr  an L1 hit also clears the line's L2 bit
  no_hit_clr an L2 hit does NOT clear the bit (only fills do)
Bit rule (Abel & Reineke MRU): clearing the last set bit sets all other bits.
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
a = ap.parse_args()
df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
df = df[df.split == "val"].reset_index(drop=True)
acc = [np.asarray(x, np.int64) for x in df.accesses]
p1s = [np.asarray(p) for p in df.p_l1]; p2s = [np.asarray(p) for p in df.p_l2]; p3s = [np.asarray(p) for p in df.p_dram]
tier = [np.where(p1 > 0.5, 0, np.where(p2 > p3, 1, 2)) for p1, p2, p3 in zip(p1s, p2s, p3s)]
cons = [np.abs(2 * (p2 / np.maximum(p2 + p3, 1e-9)) - 1) >= 0.5 for p2, p3 in zip(p2s, p3s)]

m1 = slot_from_ckpt(torch.load(a.l1, map_location="cpu", weights_only=False)).eval()
evict = []
with torch.no_grad():
    for k in range(0, len(acc), 512):
        chunk = acc[k:k + 512]
        T = max(len(s) for s in chunk)
        A = torch.full((len(chunk), T), m1.N, dtype=torch.long)
        for r, s in enumerate(chunk):
            A[r, :len(s)] = torch.from_numpy(s)
        _, cont = m1(A, return_contents=True)
        cont = cont.numpy()
        for r, s in enumerate(chunk):
            ev, prev = np.full(len(s), -1), set()
            for t in range(len(s)):
                cur = set(int(x) for x in cont[r, t] if x >= 0)
                g = prev - cur
                if g:
                    ev[t] = g.pop()
                prev = cur
            evict.append(ev)


class BitPLRU:
    def __init__(self, W):
        self.W, self.line, self.bit = W, [None] * W, [1] * W

    def clear(self, i):
        self.bit[i] = 0
        if 1 not in self.bit:
            self.bit = [1] * self.W
            self.bit[i] = 0

    def lookup_fill(self, b, clear_on_hit=True):
        if b in self.line:
            if clear_on_hit:
                self.clear(self.line.index(b))
            return True
        empty = [k for k in range(self.W) if self.line[k] is None]
        i = empty[0] if empty else self.bit.index(1)
        self.line[i] = b
        self.clear(i)
        return False


def run(s, tr, ev, mode, W):
    c = BitPLRU(W)
    preds = []
    for t, b in enumerate(s.tolist()):
        if tr[t] != 0:                                           # L1 miss -> L2
            preds.append(c.lookup_fill(b, clear_on_hit=(mode != "no_hit_clr")))
        elif mode == "l1hit_clr" and b in c.line:
            c.clear(c.line.index(b))
        y = int(ev[t])
        if y >= 0 and y in c.line:
            if mode == "evict_clr":
                c.clear(c.line.index(y))
            elif mode == "evict_set":
                c.bit[c.line.index(y)] = 1
    return np.array(preds)


for mode in ("base", "evict_clr", "evict_set", "l1hit_clr", "no_hit_clr"):
    ok = tot = okc = totc = exact = 0
    for s, tr, ev, cs in zip(acc, tier, evict, cons):
        p = run(s, tr, ev, mode, a.l2_ways)
        m = tr != 0
        truth = tr[m] == 1; cc = cs[m]
        ok += int((p == truth).sum()); tot += len(truth)
        okc += int(((p == truth) & cc).sum()); totc += int(cc.sum())
        exact += bool((p == truth).all())
    print(f"{mode:11s} L2 acc {ok / tot:.4f}   on consistent labels {okc / totc:.4f}   streams fully right {exact / len(acc):.4f}")
