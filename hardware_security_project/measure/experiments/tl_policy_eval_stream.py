"""Score the written-down in-set policy (tl_policy_model.py) on a Tiger Lake L3 stream dataset
(cpl.data.tl_l3_stream_dataset): per access, predict hit = line present before the access, starting
from an empty set (the pool is flushed before every run). Accuracy against measured p_hit > 0.5, on
all accesses and on consistent ones (both repeats agree).

    python tl_policy_eval_stream.py <dataset dir> [split]
"""
import sys

import numpy as np
import pandas as pd

from tl_policy_model import L3Set


def main():
    d = pd.read_parquet(sys.argv[1] + "/samples.parquet", columns=["accesses", "p_hit", "split"])
    if len(sys.argv) > 2:
        d = d[d["split"] == sys.argv[2]]
    for kind in ("tl", "srrip", "fifo"):
        right = tot = rc = tc = 0
        for acc, ph in zip(d["accesses"], d["p_hit"]):
            S = L3Set(kind)
            for a, p in zip(acc, ph):
                hit = S.lookup(int(a))
                if not hit:
                    S.access(int(a))
                ok = hit == (p > 0.5)
                right += ok; tot += 1
                if p in (0.0, 1.0):
                    rc += ok; tc += 1
        print(f"{kind:6s}: accuracy {right / tot:.4f}   on consistent accesses {rc / tc:.4f}   ({tot} accesses)")


if __name__ == "__main__":
    main()
