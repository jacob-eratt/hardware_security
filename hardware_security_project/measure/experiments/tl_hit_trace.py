"""Tiger Lake L3: full victim sequences for scenarios with L3 hits (exact set, leader index, npush 0).

A scenario is a list of loads by name (A0.., X1..); a name seen before is a reload (an L3 hit if the
line is still there). Each load is followed by 28 safe pushers. For every cut c >= c0 of the scenario,
the prefix is run from a cleared set and every name used so far is probed (in groups of <= 12 per
trial, so probes do not overflow the L2 set). Prints which names are present after each cut, and the
line that disappeared at each step. Writes tl_hit_trace.json.

    NPUSH=0 python tl_hit_trace.py [trials] [scenario ...]
    NPUSH=0 python tl_hit_trace.py [trials] @scenarios.json   (dict name -> {"seq": [...], "c0": first cut})
      writes <scenarios>_out.json
    FOLLOWER=1 ...: run in a follower set instead, with a keep-mode driver step (load 29 new lines in one
      leader set, then reload the previous step's 29: first L3 hits) before every load; writes
      <scenarios>_follower_out.json
    BUF=1024: engine buffer in MB (default 256; pushers and driver lines repeat less with more)
"""
import json
import os
import sys

import numpy as np

from cpl.data.l3_engine import L3Engine, set_of
from tl_counter import THR, A_SETS, REST

SAFE = (0x400, 0xC00)
NPUSH = int(os.environ.get("NPUSH", "0"))
FOLLOWER = os.environ.get("FOLLOWER", "0") == "1"
A = [f"A{i}" for i in range(12)]
X = [f"X{i}" for i in range(1, 25)]
SCEN = {
    "S1_hit_in_fill": A[:6] + ["A0"] + A[6:] + X[:16],
    "S2_two_hits": A + ["A0", "A0"] + X[:16],
    "S3_hit_aged": A + X[:3] + ["A5"] + X[3:16],
    "S4_hit_fresh": A + X[:3] + ["X1"] + X[3:16],
    "S5_three_hits": A + ["A0", "A1", "A2"] + X[:16],
}


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    names = sys.argv[2:] or list(SCEN)
    scen, c0s, outf = SCEN, {}, "tl_hit_trace.json"
    if names and names[0].startswith("@"):                  # scenarios from a file (e.g. random programs)
        f = names[0][1:]; d = json.load(open(f))
        scen = {k: v["seq"] for k, v in d.items()}; c0s = {k: v.get("c0", 12) for k, v in d.items()}
        names, outf = list(d), f.replace(".json", "_follower_out.json" if FOLLOWER else "_out.json")
    rng = np.random.default_rng(391)
    out = {}
    with L3Engine(buf_mb=int(os.environ.get("BUF", "256"))) as e:
        n = e.npages * 8
        T = int(rng.choice(REST if FOLLOWER else A_SETS))
        DRV = int(rng.choice(A_SETS))                       # keep driver: chain in one leader set
        chain = [None]

        def drive():
            if not FOLLOWER:
                return []
            new = [int(x) for x in rng.integers(n, size=29)]
            ops = [("l", DRV, x) for x in new] + ([("l", DRV, x) for x in chain[0]] if chain[0] else [])
            chain[0] = new
            return ops
        gs = set_of(e.phys(T, np.arange(n)))
        same = np.where(gs == int(gs[int(rng.integers(n))]))[0]

        def ins(a):
            return drive() + [("l", T, a)] + [("l", T ^ int(rng.choice(SAFE)), int(i)) for i in rng.integers(n, size=28)]

        for sc in names:
            seq = scen[sc]
            c0 = c0s.get(sc, 12)
            prev, res = None, []
            for c in range(c0, len(seq) + 1):
                used = list(dict.fromkeys(seq[:c]))
                groups = [used[i:i + 12] for i in range(0, len(used), 12)]
                present = {}
                prog, order = [], []
                for _ in range(trials):
                    for g in groups:
                        lines = {nm: int(a) for nm, a in zip(used, rng.choice(same, 24 + len(used), replace=False)[24:])}
                        Z = [int(z) for z in rng.choice(np.setdiff1d(same, list(lines.values())), 24, replace=False)]
                        for z in Z:
                            prog += ins(z)
                        prog += [("f", T, z) for z in Z]
                        for nm in seq[:c]:
                            prog += ins(lines[nm])
                        prog += [("a", T, lines[nm]) for nm in g] + [("f", T, a) for a in lines.values()]
                        order += g
                lat = e.ops(prog, npush=NPUSH)
                for nm, l in zip(order, lat):
                    present.setdefault(nm, []).append(l < THR)
                pres = {nm: float(np.mean(v)) for nm, v in present.items()}
                now = {nm for nm, v in pres.items() if v >= 0.5}
                gone = sorted(set(prev) - now, key=lambda s: (s[0], int(s[1:]))) if prev is not None else []
                unsure = [nm for nm, v in pres.items() if 0.2 < v < 0.8]
                res.append({"cut": c, "load": seq[c - 1], "present": pres})
                print(f"{sc} cut {c:2d} load {seq[c - 1]:4s}: gone now {gone}  {'unsure ' + str(unsure) if unsure else ''}", flush=True)
                prev = now | ({seq[c - 1]} if seq[c - 1] not in now else set())
                prev = now
            out[sc] = {"seq": seq, "cuts": res}
    json.dump(out, open(outf, "w"))


if __name__ == "__main__":
    main()
