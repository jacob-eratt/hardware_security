"""Merge Tiger Lake leader-set victim chunks (hardware_security_project cpl.data.tl_probe_victims)
into one training directory for cpl.train_hindsight --victim-labels.

Every victim was measured (proven by hit/miss, or probed from a clean replay). A chunk is refused if
any probe disagreed with a proof (validated != validated_agree). 5% of the programs (by a hash of
the stream id) become the validation split.

    python scripts/merge_tl_victims.py --out D_merged --src D1 D2 ...
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

COLS = ["stream_id", "pool", "family", "accesses", "p_hit", "filled_way", "method", "split"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", nargs="+", required=True)
    ap.add_argument("--val-share", type=float, default=0.05)
    a = ap.parse_args()
    dfs, metas = [], {}
    for s in a.src:
        m = json.loads((Path(s) / "meta.json").read_text())
        c = m["checks"]
        if c.get("validated", 0) != c.get("validated_agree", 0):
            raise SystemExit(f"{s}: probe != proof ({c['validated_agree']}/{c['validated']})")
        d = pd.read_parquet(Path(s) / "samples.parquet", columns=COLS)
        d["stream_id"] = d["stream_id"] + f"_s{m['tl_set_index']}"
        dfs.append(d); metas[s] = {k: m[k] for k in ("tl_set_index", "global_set", "seed", "status", "checks",
                                                  "evictions_by_pool", "seconds")}
    df = pd.concat(dfs, ignore_index=True)
    h = df["stream_id"].map(lambda x: int(hashlib.md5(x.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    df["split"] = ["val" if v < a.val_share else "train" for v in h]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet", index=False)
    ev = sum(int((pd.Series(m) > 0).sum()) for m in df["method"])
    meta = {"generator": "scripts/merge_tl_victims.py", "W": 12, "sources": metas, "streams": len(df),
            "splits": df["split"].value_counts().to_dict(), "evictions": ev,
            "accesses": int(df["accesses"].map(len).sum())}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("streams", "splits", "evictions", "accesses")}))


if __name__ == "__main__":
    main()
