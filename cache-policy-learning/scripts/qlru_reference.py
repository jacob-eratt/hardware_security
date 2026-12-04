"""The fitted Celeron L2 rule as a free-running predictor (a reference, NOT a model input).

Rule (fitted on exact eviction sequences, scripts/fit_exact_victims.py; nanoBench naming
QLRU_H00_M0_R1_U3, Abel & Reineke ISPASS'20 -- R1: the leftmost age-3 way, way 0 if none;
first written here as "R0", which nanoBench leaves undefined for that case and does not test
with U3; confirmed 2026-11-29 by nanoBench's own replPolicy.py, see REFERENCES.md): every way
holds a 2-bit age, kept also while the way is empty (invalid).
  hit            the line's age -> 0                         (H00)
  miss           fill the leftmost empty way, else the leftmost way with age 3 (way 0 if
                 none); age -> 0                                                    (M0, R1)
  after every access, if no way (empty ways included) has age 3, every other way's age += 1  (U3)
Start state = what the engine's sync reset leaves: way 0 age 3, the others 0 (--init).

Scores per-access hit/miss accuracy and the share of streams right at every access, on the
L2 sub-stream datasets (tier_split *_l2 outputs), optionally by position and by pattern, and
the crafted eviction-trace probes (counterexamples, as scripts/eval_traces_model.py).

    python scripts/qlru_reference.py --data D1 [D2 ...] --split val [--traces T1 ...]
"""
import argparse
import json

import numpy as np
import pandas as pd

EDGES = (0, 50, 200, 500, 1000, 10 ** 9)


def qlru(a, W=16, init=None, empty_ages_count=True):
    age = list(init) if init is not None else [3] + [0] * (W - 1)
    line = [None] * W; pos = {}
    out = np.zeros(len(a), bool)
    for t, b in enumerate(a.tolist() if hasattr(a, "tolist") else a):
        if b in pos:
            out[t] = True; w = pos[b]
        else:
            w = line.index(None) if None in line else next((j for j in range(W) if age[j] == 3), 0)
            if line[w] is not None:
                del pos[line[w]]
            line[w] = b; pos[b] = w
        age[w] = 0
        idx = range(W) if empty_ages_count else [j for j in range(W) if line[j] is not None]
        if not any(age[j] == 3 for j in idx):
            for j in idx:
                if j != w:
                    age[j] = min(3, age[j] + 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--split", default="val")
    ap.add_argument("--traces", nargs="*", default=[])
    ap.add_argument("--init", default="sync", choices=["sync", "zeros", "threes"])
    ap.add_argument("--empty-ignored", action="store_true", help="ablation: empty ways do not take part")
    ap.add_argument("--ways", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    W = a.ways
    init = {"sync": [3] + [0] * (W - 1), "zeros": [0] * W, "threes": [3] * W}[a.init]
    res = {"rule": "QLRU_H00_M0_R1_U3", "init": a.init, "empty_ages_count": not a.empty_ignored}
    for d in a.data:
        df = pd.read_parquet(f"{d}/samples.parquet")
        if a.split != "all":
            df = df[df.split == a.split].reset_index(drop=True)
        ok = tot = full = 0
        pos_ok = np.zeros(len(EDGES) - 1); pos_n = np.zeros(len(EDGES) - 1)
        by_pat = {}
        wrong_streams = []
        for i, (acc, ph) in enumerate(zip(df.accesses, df.p_hit)):
            acc = np.asarray(acc); t = np.asarray(ph) > 0.5
            p = qlru(acc, W, init, not a.empty_ignored)
            r = p == t
            ok += int(r.sum()); tot += len(r); full += int(r.all())
            if not r.all() and len(wrong_streams) < 20:
                wrong_streams.append({"row": i, "first_wrong": int(np.argmin(r)), "len": len(r)})
            for j, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
                s = r[lo:hi]; pos_ok[j] += s.sum(); pos_n[j] += len(s)
            if "pattern" in df.columns:
                q = by_pat.setdefault(df.pattern[i], [0, 0, 0, 0])
                q[0] += int(r.sum()); q[1] += len(r); q[2] += int(r.all()); q[3] += 1
        row = {"streams": len(df), "accesses": tot, "acc": ok / max(tot, 1), "exact_stream": full / max(len(df), 1),
               "by_position": {f"{lo}-{hi if hi < 10 ** 9 else 'end'}": (o / n if n else None)
                               for lo, hi, o, n in zip(EDGES[:-1], EDGES[1:], pos_ok, pos_n)},
               "first_wrong_examples": wrong_streams}
        if by_pat:
            row["by_pattern"] = {k: {"acc": v[0] / v[1], "exact_stream": v[2] / v[3]} for k, v in by_pat.items()}
        res[d] = row
        print(f"{d} [{a.split}]: streams {len(df)}, accesses {tot}: acc {row['acc']:.6f}, "
              f"streams fully right {row['exact_stream']:.4f}")
        print(f"    by position {{{', '.join(f'{k}: {v:.5f}' for k, v in row['by_position'].items() if v is not None)}}}")
        if by_pat:
            print("    by pattern " + ", ".join(f"{k}: {v['acc']:.5f} ({v['exact_stream']:.3f})"
                                             for k, v in sorted(row["by_pattern"].items())))
    if a.traces:
        n = wrong = 0; fam_n, fam_w = {}, {}
        for p in a.traces:
            d = json.load(open(p)); R = d["R"]
            for q in d["probes"]:
                tot = q["l2"] + q["dram"]
                if q["l1"] > R / 2 or tot == 0:
                    continue
                f = q["l2"] / tot
                if 0.25 < f < 0.75:
                    continue
                s = [x for x in q["seq"] if x >= 0] + [q["probe"]]
                pred = qlru(s, W, init, not a.empty_ignored)[-1]
                n += 1; wrong += int(pred != (f >= 0.75))
                fam_n[q["fam"]] = fam_n.get(q["fam"], 0) + 1
                fam_w[q["fam"]] = fam_w.get(q["fam"], 0) + int(pred != (f >= 0.75))
        res["traces"] = {"consistent_probes": n, "wrong": wrong, "by_family_wrong": fam_w, "by_family_n": fam_n}
        print(f"crafted probes: {n} consistent, rule wrong on {wrong}  {dict(sorted(fam_w.items()))} of {dict(sorted(fam_n.items()))}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
