"""Tiger Lake L3 allocation of L2 victims over time: empty-pool miss rate (x loaded, pushed
out of L2, re-read; miss = the L3 did not keep x) sampled every ~1 s, in phases separated by
idle gaps, to see what switches allocation off and whether idling switches it back on."""
import json
import sys
import time

import numpy as np

from cpl.data.l3_engine import L3Engine


def rate(e, rng, sets=(100, 517, 1500, 2000), n=16):
    out = []
    for s in sets:
        xs = rng.choice(e.npages * 8, n, replace=False)
        out.append(float(np.mean(e.evsel(s, [(int(x), []) for x in xs], trials=5))))
    return round(float(np.mean(out)), 2)


def main():
    idle = [int(a) for a in sys.argv[1:]] or [0, 30, 120]
    rng = np.random.default_rng(4)
    with L3Engine() as e:
        e.cmd("setthr 46 120"); e.cmd("setvote 5 3")
        for gap in idle:
            time.sleep(gap)
            seq = []
            for k in range(10):
                seq.append(rate(e, rng)); time.sleep(1)
            print(f"after idle {gap:4d}s: empty-pool miss rate per second {json.dumps(seq)}", flush=True)


if __name__ == "__main__":
    main()
