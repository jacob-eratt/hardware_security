"""Combine single-level stream datasets (tier_split outputs) into one training dataset.

Each input is DIR or DIR:N (keep at most N train streams; val streams are always kept);
the inputs' 'test' splits are dropped (held-out tests are separate datasets). Rows are
written source by source in the given order, so evaluation batches (taken in file order)
stay roughly length-homogeneous. All inputs must have the same associativity W.

    python scripts/combine_l2.py --out D/hw_celeron_mix_l2 D/hw_celeron_tiers_v4_l2:60000 \
        D/hw_celeron_v5_patterns_l2 D/hw_celeron_v5_long_l2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["stream_id", "accesses", "p_hit", "split", "pool"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    parts, sources, W = [], [], None
    for spec in a.inputs:
        d, _, n = spec.partition(":")
        meta = json.loads((Path(d) / "meta.json").read_text())
        W = W or int(meta["W"])
        if int(meta["W"]) != W:
            raise ValueError(f"{d}: W={meta['W']} differs from {W}")
        df = pd.read_parquet(Path(d) / "samples.parquet")
        df = df[[c for c in COLS if c in df.columns]]
        tr, va = df[df.split == "train"], df[df.split == "val"]
        if n and len(tr) > int(n):
            tr = tr.iloc[np.sort(rng.choice(len(tr), int(n), replace=False))]
        part = pd.concat([tr, va]).assign(source=Path(d).name)
        parts.append(part)
        sources.append({"dir": str(d), "train": len(tr), "val": len(va),
                        "train_accesses": int(tr.accesses.map(len).sum()),
                        "max_len": int(df.accesses.map(len).max())})
        print(f"{Path(d).name}: train {len(tr)}, val {len(va)}, train accesses {sources[-1]['train_accesses']:,}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    allp = pd.concat(parts, ignore_index=True)
    allp.to_parquet(out / "samples.parquet", index=False)
    meta = {"generator": "scripts/combine_l2.py", "W": W, "sources": sources,
            "splits": {s: int((allp.split == s).sum()) for s in ("train", "val")}, "seed": a.seed}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}: {meta['splits']}")


if __name__ == "__main__":
    main()
