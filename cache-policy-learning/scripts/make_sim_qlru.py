"""SIMULATED CONTROL DATA: the Celeron access streams relabelled by the fitted L2 rule, plus
extra simulated streams. For testing the TRAINING METHOD on a policy whose answer we know;
never for training the hardware model.

The rule (scripts/qlru_reference.py, QLRU_H00_M0_R1_U3, empty ways keep their ages) matches
every measured stream, so its hit/miss labels equal the hardware's. What simulation adds is the
hidden part: the true victim way of every miss (column filled_way, the way each access used,
fill-order naming as in the model). With --victim-labels the trainer can then supervise every
eviction exactly, the upper bound of what any label-only method can reach.

Extra streams (--add N): random streams over 17..19 lines (W+1..W+3) of one set, policy-agnostic
generators (uniform, loop with noise, hot/cold), long enough to reach hundreds of evictions.

    python scripts/make_sim_qlru.py --src D_mix --out D_sim [--add 2200 --len 2000 6000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def qlru_ways(a, W=16):
    """(hit [T] bool, way used [T]) under QLRU_H00_M0_R1_U3 from the sync start state."""
    age = [3] + [0] * (W - 1); line = [None] * W; pos = {}
    hit = np.zeros(len(a), bool); way = np.zeros(len(a), np.int64)
    for t, b in enumerate(a):
        if b in pos:
            hit[t] = True; w = pos[b]
        else:
            w = line.index(None) if None in line else next((j for j in range(W) if age[j] == 3), 0)
            if line[w] is not None:
                del pos[line[w]]
            line[w] = b; pos[b] = w
        age[w] = 0
        if 3 not in age:
            for j in range(W):
                if j != w:
                    age[j] = min(3, age[j] + 1)
        way[t] = w
    return hit, way


def gen_stream(rng, k, L, n_ids):
    ids = rng.choice(n_ids, k, replace=False)
    fam = rng.choice(["uniform", "loop", "hotcold"])
    if fam == "uniform":
        s = rng.integers(0, k, L)
    elif fam == "loop":                                   # cycle a random order, with random jumps
        order = rng.permutation(k); p = rng.uniform(0.0, 0.3)
        s = np.empty(L, np.int64); j = 0
        for t in range(L):
            j = rng.integers(0, k) if rng.random() < p else (j + 1) % k
            s[t] = order[j]
    else:                                                 # a hot subset gets most accesses
        h = rng.integers(2, k - 1); ph = rng.uniform(0.5, 0.9)
        hot = rng.random(L) < ph
        s = np.where(hot, rng.integers(0, h, L), rng.integers(h, k, L))
    return ids[s], fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--add", type=int, default=0)
    ap.add_argument("--lines", type=int, nargs="+", default=[17, 18, 19])
    ap.add_argument("--len", type=int, nargs=2, default=[2000, 6000])
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    meta = json.loads((Path(a.src) / "meta.json").read_text())
    W = int(meta.get("W", 16))
    df = pd.read_parquet(Path(a.src) / "samples.parquet")
    n_ids = max(int(np.max(x)) for x in df.accesses) + 1
    hits, ways, bad = [], [], 0
    for acc, ph in zip(df.accesses, df.p_hit):
        h, w = qlru_ways(np.asarray(acc).tolist(), W)
        bad += int((h != (np.asarray(ph) > 0.5)).any())
        hits.append(h.astype(np.float32)); ways.append(w)
    df = df.assign(p_hit=hits, filled_way=ways, family="hardware_stream")
    print(f"{len(df)} measured streams relabelled; streams where the rule differs from the hardware: {bad}")
    rng = np.random.default_rng(a.seed); rows = []
    for n in range(a.add):
        k = int(rng.choice(a.lines)); L = int(rng.integers(a.len[0], a.len[1] + 1))
        s, fam = gen_stream(rng, k, L, n_ids)
        h, w = qlru_ways(s.tolist(), W)
        rows.append({"stream_id": f"sim{n}", "accesses": s, "p_hit": h.astype(np.float32),
                     "split": "val" if rng.random() < a.val_frac else "train", "pool": k,
                     "source": f"sim_qlru_{k}lines", "filled_way": w, "family": fam})
    if rows:
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    dec = [int(((~(np.asarray(r["p_hit"]) > 0.5))).sum()) for r in rows]
    meta_out = {"generator": "scripts/make_sim_qlru.py", "SIMULATED": True, "rule": "QLRU_H00_M0_R1_U3",
                "W": W, "src": a.src, "rule_differs_from_hardware_streams": bad,
                "added": a.add, "added_lines": a.lines, "added_len": a.len, "seed": a.seed,
                "splits": df.split.value_counts().to_dict(),
                "added_train_accesses": int(sum(len(r["accesses"]) for r in rows if r["split"] == "train")),
                "added_misses_mean": float(np.mean(dec)) if dec else 0}
    (out / "meta.json").write_text(json.dumps(meta_out, indent=1))
    print(json.dumps(meta_out, indent=1))


if __name__ == "__main__":
    main()
