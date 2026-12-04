"""Tiger Lake L3: is a line pushed out of L2 always kept by the L3?

Interleaved over time at several indices: target x with an EMPTY pool (x loaded, pushed out of
L2, re-read), with 40 same-slice lines, and with 40 other-slice lines. If the empty pool also
"evicts", the L3 did not keep x (no allocation of the L2 victim); if that rate moves over time
together with the other-slice rate, the earlier off-diagonal evictions were non-allocation, not
a wrong slice hash."""
import json
import time

import numpy as np

from cpl.data.l3_engine import L3Engine


def main():
    rng = np.random.default_rng(3)
    with L3Engine() as e:
        e.cmd("setthr 46 120"); e.cmd("setvote 5 3")
        sets = (100, 517, 1500, 2000)
        sls = {s: e.slices(s) for s in sets}
        t0 = time.time()
        for rnd in range(12):
            line = {}
            for s in sets:
                sl = sls[s]
                rows, key = [], []
                for rep in range(8):
                    t = int(rng.integers(4)); x = int(rng.choice(np.flatnonzero(sl == t)))
                    same = rng.permutation(np.flatnonzero((sl == t) & (np.arange(len(sl)) != x)))[:40]
                    oth = rng.permutation(np.flatnonzero(sl != t))[:40]
                    rows += [(x, []), (x, same.tolist()), (x, oth.tolist())]; key += ["empty", "same", "other"]
                r = e.evsel(s, rows, trials=10)
                line[s] = {k: round(float(np.mean([v for kk, v in zip(key, r) if kk == k])), 2)
                           for k in ("empty", "same", "other")}
            print(f"t={time.time() - t0:5.0f}s", json.dumps(line), flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
