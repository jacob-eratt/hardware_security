"""Score tl_policy_model.py (and FIFO / SRRIP baselines) on tl_policy_check.npz.

    python tl_policy_eval.py [tl_policy_check.npz]
"""
import sys

import numpy as np

from tl_policy_model import L3Set

THR = 160


def predict(kind, seq):
    S = L3Set(kind)
    for a in seq:
        S.lookup(a)            # the load: an L3 hit updates the age (the line then moves to L2)
        S.access(a)            # the L2 victim arrives (a no-op if still present)
    return S


def main():
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else "tl_policy_check.npz", allow_pickle=True)
    for kind in ("tl", "srrip", "fifo"):
        right = tot = exact = 0
        for seq, pr, lat in zip(d["progs"], d["probes"], d["lats"]):
            S = predict(kind, list(seq))
            pred = np.array([a in S for a in pr]); meas = np.array(lat) < THR
            right += (pred == meas).sum(); tot += len(pr); exact += bool((pred == meas).all())
        print(f"{kind:6s}: probes right {right}/{tot} = {right / tot:.3f}   trials fully right {exact}/{len(d['progs'])}")


if __name__ == "__main__":
    main()
