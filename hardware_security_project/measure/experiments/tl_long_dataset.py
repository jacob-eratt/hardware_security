"""Tiger Lake L3: turn long-program recordings (tl_long_follower.py npz) into a hit-model dataset
(samples.parquet + meta.json, the format cache-policy-learning's train_hits.py reads), and score the
hand-written rules on it the way train_hits.py scores a model (prediction vs the majority outcome).

One stream per (program, set kind): accesses = line ids (< 32), p_hit = share of runs that hit.
Programs are split train / val (5%) by program, so a program's leader and follower runs stay together;
--test puts every stream in "test".

    python tl_long_dataset.py build <out dir> <npz> [...] [--test]
    python tl_long_dataset.py baselines <dataset dir>
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

THR = 160


def build(out, files, test):
    import pandas as pd
    rows = []
    pid = 0
    for f in files:
        d = np.load(f)
        pats = d["pattern"] if "pattern" in d.files else np.array(["local"] * len(d["seq"]))
        for k, (s, lat, fol, M, pat) in enumerate(zip(d["seq"], d["lat"], d["follower"], d["pool"], pats)):
            if k % 2 == 0:
                pid += 1
            hits = (lat < THR).sum(0)
            split = "test" if test else ("val" if (pid * 2654435761) % 100 < 5 else "train")
            rows.append({"stream_id": len(rows), "program": pid, "source": Path(f).name, "W": 12,
                         "pool": int(M), "pattern": str(pat), "follower": bool(fol),
                         "accesses": np.asarray(s, np.int64), "hit_counts": hits.astype(np.int64),
                         "n_repeats": int(lat.shape[0]), "p_hit": (hits / lat.shape[0]).astype(np.float32),
                         "split": split})
    df = pd.DataFrame(rows)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    ph = np.concatenate(df["p_hit"].to_list())
    cons = np.maximum(ph, 1 - ph)
    meta = {"generator": "measure/experiments/tl_long_dataset.py", "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": "hw", "machine": "Tiger Lake i7-1185G7 L3 (clocks pinned, prefetchers off, quiet machine)",
            "W": 12, "pool": int(df["pool"].max()), "sets": "leader+follower (keep mode, driver before every access)",
            "pushers": 28, "files": [Path(f).name for f in files], "n": len(df),
            "splits": df["split"].value_counts().to_dict(), "thr": THR,
            "overall_hit_rate": round(float(ph.mean()), 4), "mean_access_consistency": round(float(cons.mean()), 4)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def baselines(ddir):
    import pandas as pd
    from tl_policy_model import L3Set
    df = pd.read_parquet(Path(ddir) / "samples.parquet")
    res = {}
    for kind in ("tl", "tl2"):
        ok = n = 0
        by = {}
        for s, ph, fol, pat in zip(df["accesses"], df["p_hit"], df["follower"], df["pattern"]):
            S = L3Set(kind)
            pred = []
            for x in s:
                p = S.lookup(int(x))
                if not p:
                    S.access(int(x))
                pred.append(p)
            c = (np.array(pred) == (np.asarray(ph) > 0.5))
            ok += c.sum(); n += len(c)
            b = by.setdefault(pat, [0, 0]); b[0] += c.sum(); b[1] += len(c)
        res[kind] = ok / n
        print(f"rule {kind}: {ok / n:.4f}  by pattern " + "  ".join(f"{k} {v[0] / v[1]:.4f}" for k, v in sorted(by.items())))
    ph = np.concatenate(df["p_hit"].to_list())
    r = float(ph.mean())
    print(f"base rate (always {'hit' if r > 0.5 else 'miss'}): {((ph > 0.5) == (r > 0.5)).mean():.4f}")
    rep = int(df["n_repeats"].iloc[0])
    print(f"runs agreeing with the majority (repeatability, {rep} runs): {np.maximum(ph, 1 - ph).mean():.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        args = [a for a in sys.argv[3:] if a != "--test"]
        build(sys.argv[2], args, "--test" in sys.argv)
    else:
        baselines(sys.argv[2])
