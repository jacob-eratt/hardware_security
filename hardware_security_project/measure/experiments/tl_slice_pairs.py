"""Tiger Lake L3: eviction of a target in predicted slice t by 40 lines of predicted slice u,
for every (t, u), at a few indices. A correct slice hash gives a diagonal matrix."""
import json

import numpy as np

from cpl.data.l3_engine import L3Engine


def main():
    rng = np.random.default_rng(2)
    with L3Engine() as e:
        e.cmd("setthr 46 120"); e.cmd("setvote 5 3")
        for s in (100, 1500, 2000, 517):
            sl = e.slices(s)
            rows, key = [], []
            for t in range(4):
                for rep in range(5):
                    x = int(rng.choice(np.flatnonzero(sl == t)))
                    for u in range(4):
                        pool = np.flatnonzero((sl == u) & (np.arange(len(sl)) != x))
                        rows.append((x, rng.permutation(pool)[:40].tolist())); key.append((t, u))
            r = e.evsel(s, rows, trials=10)
            M = np.zeros((4, 4)); n = np.zeros((4, 4))
            for (t, u), v in zip(key, r):
                M[t, u] += v; n[t, u] += 1
            print(s, json.dumps(np.round(M / n, 2).tolist()), flush=True)


if __name__ == "__main__":
    main()
