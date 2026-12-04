"""Long streams: is the free-running error growth just compounding, or new behaviour later on?

For each stream (pool > 16, so evictions happen), find the L2 model's FIRST wrong prediction
(free-running on the true L1-miss sub-stream). Before it, the model's contents equal the
hardware's, so the first error is a fresh mistake from a correct state. Hazard per eviction
decision = first errors in a bucket / decisions at risk in that bucket (decision = a miss
with a full set). A flat hazard means a constant per-decision error rate (growth = pure
compounding); a rising hazard means behaviour the model has not learned appears later.
Also reports textbook-reference bit-PLRU (reset sets all bits) the same way.

    PYTHONPATH=src python scripts/first_error_hazard.py --l2 runs/x/best.pt --test-dir D
"""
import argparse

import numpy as np
import torch

from cpl.eval_hierarchy import load_tiers, run_slot
from cpl.model.slot_cache import slot_from_ckpt

BK = (0, 10, 30, 100, 300, 10 ** 9)
W = 16


def bitplru(a):
    line, bit, out = [None] * W, [1] * W, np.zeros(len(a), bool)
    for t, b in enumerate(a.tolist()):
        if b in line:
            out[t] = True; i = line.index(b)
        else:
            i = line.index(None) if None in line else bit.index(1)
            line[i] = b
        bit[i] = 0
        if 1 not in bit:
            bit = [1] * W
    return out


def decisions(a):                       # index (in the sub-stream) of every miss with a full set
    seen, res, out = set(), [], []
    for t, b in enumerate(a.tolist()):
        if b in res:
            continue
        if len(res) == W:
            out.append(t)
            res.pop(0)                  # contents do not matter for counting decisions
        res.append(b)
    return out


def hazard(preds, truths, subs):
    first = np.zeros(len(BK) - 1); risk = np.zeros(len(BK) - 1); n_err_streams = 0
    for p, t, a in zip(preds, truths, subs):
        wrong = np.nonzero(p != t)[0]
        fe = int(wrong[0]) if len(wrong) else None
        n_err_streams += fe is not None
        # decisions counted with the TRUE miss labels: a miss when the set is full
        k = 0; resident = 0
        for i in range(len(t)):
            if fe is not None and i > fe:
                break
            if not t[i]:
                if resident >= W:
                    b = np.searchsorted(BK, k, side="right") - 1
                    risk[b] += 1
                    if fe is not None and i >= fe - 0:   # first error at or after this decision
                        pass
                    k += 1
                else:
                    resident += 1
            if fe is not None and i == fe:
                b = np.searchsorted(BK, max(k - 1, 0), side="right") - 1
                first[b] += 1
    return first, risk, n_err_streams


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True)
    ap.add_argument("--test-dir", required=True)
    a = ap.parse_args()
    m2 = slot_from_ckpt(torch.load(a.l2, map_location="cpu", weights_only=False)).eval()
    acc, tier, pools, _ = load_tiers(a.test_dir)
    sel = [i for i, p in enumerate(pools) if p > 16]
    subs = [acc[i][tier[i] != 0] for i in sel]
    tru = [tier[i][tier[i] != 0] == 1 for i in sel]
    for name, preds in (("GRU", run_slot(m2, subs)), ("bit-PLRU (reset all)", [bitplru(s) for s in subs])):
        first, risk, ne = hazard(preds, tru, subs)
        print(f"{name}: streams with an error {ne}/{len(subs)}")
        for k in range(len(BK) - 1):
            if risk[k]:
                print(f"   eviction decisions {BK[k]:3d}-{BK[k + 1] if BK[k + 1] < 10 ** 9 else 'end'}: "
                      f"first-error hazard {first[k] / risk[k]:.4f} per decision (first errors {int(first[k])}, "
                      f"decisions at risk {int(risk[k])})")


if __name__ == "__main__":
    main()
