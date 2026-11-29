"""Split a three-tier hardware stream dataset into one dataset per cache level.

Input: a dataset from ``cpl.data.hw_stream_dataset --tiers`` (columns ``p_l1``,
``p_l2``, ``p_dram`` per access). Output: two ordinary single-level stream datasets
that ``cpl.train_hindsight`` trains on unchanged:

  <out>_l1   every access; hit = served by L1 (p_hit = p_l1); W = L1 ways.
  <out>_l2   only the accesses that MISSED L1 (majority of repeats not L1), in
             order; hit = served by L2 given an L1 miss (p_hit = p_l2 / (p_l2 +
             p_dram)); W = L2 ways. Column ``orig_pos`` keeps each access's
             position in the original stream, for putting the levels back together.

This matches what the Celeron's hardware does (crafted tests, 2026-11-27): L2's
replacement state only sees L1 misses, an L2 eviction does not remove the line
from L1 (non-inclusive), and an L1 eviction does not write the line into L2.
Stream ids and train/val/test splits are kept, so the two levels see the same streams.

    python -m cpl.data.tier_split --in data/processed/hw_celeron_tiers --l1-ways 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def split_tiers(in_dir: Path, l1_ways: int, l2_ways: int | None = None,
                out_prefix: Path | None = None) -> tuple[Path, Path]:
    meta = json.loads((in_dir / "meta.json").read_text())
    if not meta.get("tiers"):
        raise ValueError(f"{in_dir} is not a three-tier dataset (meta.tiers is not true)")
    df = pd.read_parquet(in_dir / "samples.parquet")
    l2_ways = int(l2_ways or meta["W"])
    out_prefix = out_prefix or in_dir
    d1, d2 = Path(f"{out_prefix}_l1"), Path(f"{out_prefix}_l2")

    keep = ["stream_id", "source", "split", "n_repeats"]
    l1 = df[keep].copy()
    l1["W"] = np.int8(l1_ways)
    l1["pool"] = df["pool"]
    l1["accesses"] = df["accesses"]
    l1["p_hit"] = df["p_l1"]
    l1["hist_len"] = df["hist_len"]

    rows = []
    for acc, p1, p2, pd_ in zip(df["accesses"], df["p_l1"], df["p_l2"], df["p_dram"]):
        acc, p1, p2, pd_ = map(np.asarray, (acc, p1, p2, pd_))
        miss = p1 <= 0.5                                        # majority of repeats not L1
        pos = np.flatnonzero(miss)
        denom = np.maximum(p2[pos] + pd_[pos], 1e-9)
        rows.append((acc[pos].astype(np.int8), (p2[pos] / denom).astype(np.float32), pos.astype(np.int16)))
    l2 = df[keep].copy()
    l2["W"] = np.int8(l2_ways)
    l2["pool"] = df["pool"]
    l2["accesses"] = [r[0] for r in rows]
    l2["p_hit"] = [r[1] for r in rows]
    l2["orig_pos"] = [r[2] for r in rows]
    l2["hist_len"] = np.array([len(r[0]) for r in rows], np.int16)
    if (l2["hist_len"] == 0).any():                      # a stream always starts with cold misses
        raise RuntimeError("a stream has no L1 misses; unexpected for cold-start streams")

    for d, tab, level, ways in ((d1, l1, "L1", l1_ways), (d2, l2, "L2", l2_ways)):
        d.mkdir(parents=True, exist_ok=True)
        tab.to_parquet(d / "samples.parquet", index=False)
        n_acc = int(tab["hist_len"].sum())
        hit = float(np.concatenate([np.asarray(p) for p in tab["p_hit"]]).mean())
        m = {k: v for k, v in meta.items() if k not in ("tier_stats",)}
        m.update({"W": ways, "level": level, "derived_from": str(in_dir), "tiers": False,
                  "n_access": n_acc, "overall_hit_rate": round(hit, 4),
                  "source_tier_stats": meta.get("tier_stats")})
        (d / "meta.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"[tier_split] {level}: {d}  W={ways}  streams={len(tab)}  accesses={n_acc:,}  hit_rate={hit:.4f}")
    return d1, d2


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="in_dir", required=True, help="three-tier dataset directory")
    ap.add_argument("--l1-ways", type=int, required=True, help="L1 associativity (Celeron N3450: 6)")
    ap.add_argument("--l2-ways", type=int, default=None, help="L2 associativity (default: meta.json W)")
    ap.add_argument("--out-prefix", default=None, help="default: the input directory; writes <prefix>_l1, _l2")
    a = ap.parse_args(argv)
    split_tiers(Path(a.in_dir), a.l1_ways, a.l2_ways, Path(a.out_prefix) if a.out_prefix else None)


if __name__ == "__main__":
    main()
