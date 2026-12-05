"""Tiger Lake: log every L3 keep/drop trial with physical addresses, to find what predicts a drop.

Same trial as tl_latency_check's 'L3?' kind (flush x, load x, 28 fresh pushers in x's L2 set with
bit 16/17 flipped, timed re-read), with L2 / DRAM reference reads mixed in. One fresh engine
process per seed. Saves tl_trial_log_<seed>.npz with, per L3 trial: x's PA, the 28 pusher PAs,
latency, sample number, and position in the program; plus reference latencies per sample.

    python tl_trial_log.py 1 2 3 4
"""
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine

BASE = [100 + 37 * k for k in range(16)]
FLIPS = (0x400, 0x800, 0xC00)


def run(seed, samples=10, per=4):
    rng = np.random.default_rng(seed)
    rec = {"x_pa": [], "p_pa": [], "lat": [], "sample": [], "pos": [], "ref_kind": [], "ref_lat": [], "ref_sample": []}
    with L3Engine() as e:
        n = e.npages * 8
        tgt = {s: list(rng.permutation(n)) for s in BASE}
        psh = {s: [(s ^ f, int(i)) for f in FLIPS for i in rng.permutation(n)] for s in BASE}
        for s in BASE:
            rng.shuffle(psh[s])
        for k in range(samples):
            prog, kinds, meta = [], [], []
            for s in BASE:
                for _ in range(per):
                    for kind in rng.permutation(["L2", "DRAM", "L3?"]):
                        x = int(tgt[s].pop())
                        if kind == "DRAM":
                            prog += [("f", s, x), ("a", s, x)]; meta.append(None)
                        elif kind == "L2":
                            prog += [("f", s, x), ("l", s, x), ("a", s, x)]; meta.append(None)
                        else:
                            ps = [psh[s].pop() for _ in range(28)]
                            prog += [("f", s, x), ("l", s, x)] + [("l", a, i) for a, i in ps] + [("a", s, x)]
                            pp = np.array([int(e.phys(a, i)) for a, i in ps], dtype=np.uint64)
                            meta.append((int(e.phys(s, x)), pp))
                        kinds.append(kind)
            t = e.ops(prog, npush=1).astype(int)
            for j, (kind, m) in enumerate(zip(kinds, meta)):
                if kind == "L3?":
                    rec["x_pa"].append(m[0]); rec["p_pa"].append(m[1]); rec["lat"].append(t[j])
                    rec["sample"].append(k); rec["pos"].append(j)
                else:
                    rec["ref_kind"].append(kind); rec["ref_lat"].append(t[j]); rec["ref_sample"].append(k)
    np.savez(f"tl_trial_log_{seed}.npz", **{k: np.array(v) for k, v in rec.items()})
    lat = np.array(rec["lat"])
    print(f"seed {seed}: {len(lat)} trials, fraction < 160: {(lat < 160).mean():.2f}", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["1", "2"]:
        run(int(s))
