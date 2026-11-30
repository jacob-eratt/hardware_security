"""Copy a stream dataset with every stream cut to its first L accesses (all per-access list
columns cut alike). For faster experiments; the cut keeps each stream's true start state.

    python scripts/crop_streams.py --src D --out D_crop --len 1500 [--max-train N] [--max-val N]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--len", type=int, required=True)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    a = ap.parse_args()
    src = Path(a.src)
    df = pd.read_parquet(src / "samples.parquet")
    parts = []
    for sp, cap in (("train", a.max_train), ("val", a.max_val), ("test", 0)):
        d = df[df.split == sp]
        parts.append(d.head(cap) if cap else d)
    df = pd.concat(parts, ignore_index=True)
    n_acc = df["accesses"].map(len)
    for c in df.columns:                      # every per-access list column
        if df[c].dtype == object and len(df) and hasattr(df[c].iloc[0], "__len__") \
                and not isinstance(df[c].iloc[0], str) and (df[c].map(len) == n_acc).all():
            df[c] = [np.asarray(x)[: a.len] for x in df[c]]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    meta = json.loads((src / "meta.json").read_text())
    meta.update({"cropped_from": str(src), "cropped_to": a.len, "crop_generator": "scripts/crop_streams.py"})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(df.split.value_counts().to_dict(), "accesses", int(df.accesses.map(len).sum()))


if __name__ == "__main__":
    main()
