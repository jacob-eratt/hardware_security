"""What does the L2 evict late in long streams, where the model and bit-PLRU both go wrong?
VALIDATION split only.

Residency follows the hardware labels exactly as during training (cpl.train_hindsight's
HindsightChooser, no exploration; where the labels allow several victims, the model's
pick among them is applied). Alongside, bit-PLRU's bits are tracked on that same
residency (the reset-all variant of scripts/first_error_hazard.py: an access clears the
way's "candidate" bit; when no candidate is left every bit is set again; the victim is
the leftmost candidate, empty ways first). So bit-PLRU is judged from the hardware's
contents at every decision, not free-running.

At every replacement decision where the labels leave exactly ONE possible victim (the
victim is certain), it records the decision's index in its stream and whether the
model's first choice and bit-PLRU's pick were that victim. For decisions bit-PLRU gets
wrong it also records whether the true victim was a bit-PLRU candidate (then only the
order among candidates differs) or a line bit-PLRU protects, plus the victim's recency
rank. Note: the bit-PLRU bits are exact only while the applied victims were the
hardware's; an ambiguous decision resolved differently can shift them.

    PYTHONPATH=src python scripts/late_victims.py --ckpt runs/x/best.pt --data-dir D1 [D2 ...]
"""
import argparse
import json
from collections import Counter

import numpy as np
import torch

from cpl.model.slot_cache import slot_from_ckpt
from cpl.train_hindsight import HindsightChooser
from cpl.train_hits import iterate, load_streams

BK = (0, 10, 30, 100, 300, 10 ** 9)


class LateChooser(HindsightChooser):
    def __init__(self, A, P, M, n_blocks, W, rec):
        super().__init__(A, P, M, explore=0.0, conf_weight=False, n_blocks=n_blocks)
        B = self.A.shape[0]
        self.cand = np.ones((B, W), bool)                         # bit-PLRU: True = may be evicted
        self.k = np.zeros(B, np.int64)                            # replacement decisions so far
        self.rec = rec

    def __call__(self, t, way_lines, score):
        lines = way_lines.cpu().numpy(); sc = score.detach().cpu().numpy()
        B, W = sc.shape
        pending = {}
        for i in range(B):
            if not self.M[i, t] or self.lab[i, t]:
                continue
            b = int(self.A[i, t])
            if (lines[i] == b).any() or (lines[i] == self.N).any():
                continue                                          # not a replacement decision
            al = self._allowed(i, t, lines[i])
            if len(al) == 1:
                w = al[0]
                c = self.cand[i]
                pick = int(np.argmax(c)) if c.any() else 0
                last = np.array([self.last[i, int(x)] for x in lines[i]], float)
                pending[i] = dict(k=int(self.k[i]), t=int(t), model_ok=int(np.argmax(sc[i])) == w,
                                  plru_ok=pick == w, victim_cand=bool(c[w]), n_cand=int(c.sum()),
                                  cand_rank=int(c[:w].sum()) if c[w] else -1,
                                  rec_rank=int((last > last[w]).sum()))
            self.k[i] += 1
        v, ph = super().__call__(t, way_lines, score)
        vv = v.cpu().numpy()
        for i in range(B):
            if not self.M[i, t]:
                continue
            b = int(self.A[i, t])
            hit = np.nonzero(lines[i] == b)[0]
            w = int(hit[0]) if self.lab[i, t] and len(hit) else int(np.argmax(vv[i])) if vv[i].any() else -1
            if w < 0:
                continue
            self.cand[i, w] = False
            if not self.cand[i].any():
                self.cand[i] = True
        for i, r in pending.items():
            self.rec.append(r)
        return v, ph


def bucket(k):
    for lo, hi in zip(BK[:-1], BK[1:]):
        if lo <= k < hi:
            return f"{lo}-{hi if hi < 10 ** 9 else 'end'}"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.split == "test":
        raise SystemExit("diagnostics run on val only")
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False)).eval()
    W = model.W
    res = {}
    for d in a.data_dir:
        data = load_streams(d, a.split, model.N)
        rec = []
        for A, P, M, kw in iterate(data, a.bs, False, None):
            model(A, chooser=LateChooser(A, P, M, model.N, W, rec), **kw)
        by = {}
        for r in rec:
            by.setdefault(bucket(r["k"]), []).append(r)
        out = {}
        print(f"\n{d} ({a.split}): certain-victim decisions {len(rec)}")
        print("  decisions    n      GRU ok   bit-PLRU ok   LRU ok | bit-PLRU wrong: victim was a candidate "
              "(order only) / protected; candidates when protected")
        for key in sorted(by, key=lambda s: int(s.split("-")[0])):
            rs = by[key]; n = len(rs)
            wrong = [r for r in rs if not r["plru_ok"]]
            prot = [r for r in wrong if not r["victim_cand"]]
            row = {"n": n, "gru_ok": np.mean([r["model_ok"] for r in rs]),
                   "plru_ok": np.mean([r["plru_ok"] for r in rs]),
                   "lru_ok": np.mean([r["rec_rank"] == W - 1 for r in rs]),
                   "plru_wrong": len(wrong),
                   "plru_wrong_victim_was_candidate": len(wrong) - len(prot),
                   "plru_wrong_victim_protected": len(prot),
                   "n_cand_when_protected": dict(sorted(Counter(r["n_cand"] for r in prot).items())),
                   "cand_rank_when_candidate": dict(sorted(Counter(r["cand_rank"] for r in wrong
                                                                   if r["victim_cand"]).items())),
                   "victim_recency_rank_when_plru_wrong": dict(sorted(Counter(r["rec_rank"] for r in wrong).items())),
                   "gru_ok_when_plru_wrong": float(np.mean([r["model_ok"] for r in wrong])) if wrong else None}
            out[key] = row
            print(f"  {key:>8} {n:6d}   {row['gru_ok']:.3f}     {row['plru_ok']:.3f}      {row['lru_ok']:.3f}  | "
                  f"{row['plru_wrong_victim_was_candidate']:5d} / {row['plru_wrong_victim_protected']:5d}; "
                  f"{row['n_cand_when_protected']}")
        for key, row in out.items():
            print(f"  {key}: when bit-PLRU wrong -> GRU ok {row['gru_ok_when_plru_wrong']}, victim recency rank "
                  f"{row['victim_recency_rank_when_plru_wrong']}, candidate rank {row['cand_rank_when_candidate']}")
        res[d] = out
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
