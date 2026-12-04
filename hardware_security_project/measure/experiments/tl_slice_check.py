"""Tiger Lake L3: does the published 4-slice hash predict which lines share an L3 set?

For several L3 indices: group every candidate by predicted slice, then measure the eviction
rate of a target x by k lines of the SAME predicted slice vs k lines of ANOTHER predicted
slice. Correct hash: same ~1, other ~0. Also prints the eviction curve over k for the
same-slice case (how many congruent lines it takes, given the adaptive policy).

    PYTHONPATH=src ~/train_env/bin/python measure/experiments/tl_slice_check.py
"""
import json
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine


def main():
    rng = np.random.default_rng(1)
    sets = [100, 517, 1500, 2000, 3000, 4000]
    out = {}
    with L3Engine() as e:
        e.cmd("setthr 46 120"); e.cmd("setvote 5 3")
        print(json.dumps({k: e.info[k] for k in ("prefetchers_disabled", "phys_addr_available")}))
        for s in sets:
            sl = e.slices(s)
            counts = np.bincount(sl, minlength=4).tolist()
            rows, kinds = [], []
            for target_sl in range(4):
                same = np.flatnonzero(sl == target_sl)
                for _ in range(6):
                    pick = rng.permutation(same)
                    x = int(pick[0])
                    for k in (12, 16, 24, 36, 48):
                        rows.append((x, pick[1:1 + k].tolist())); kinds.append(("same", k))
                    other = rng.permutation(np.flatnonzero(sl != target_sl))[:48]
                    rows.append((x, other.tolist())); kinds.append(("other", 48))
            r = e.evsel(s, rows, trials=10)
            res = {}
            for (kind, k), v in zip(kinds, r):
                res.setdefault(f"{kind}_{k}", []).append(float(v))
            out[s] = {"slice_counts": counts, **{k: round(float(np.mean(v)), 3) for k, v in res.items()}}
            print(s, json.dumps(out[s]), flush=True)
    json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "tl_slice_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
