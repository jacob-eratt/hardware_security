"""Tests for the three-tier dataset helpers: cpl.data.tier_split and the per-stream
pool option of cpl.data.hw_stream_dataset.gen_streams."""
import json

import numpy as np
import pandas as pd
import pytest

from cpl.data.hw_stream_dataset import gen_streams
from cpl.data.tier_split import split_tiers


def _write_tier_dataset(d, rows, W=16, tiers=True):
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    for i, (acc, tiers_) in enumerate(rows):
        t = np.asarray(tiers_)                       # 0 = L1, 1 = L2, 2 = DRAM (clean labels)
        recs.append({
            "stream_id": f"s{i}", "source": "hw", "split": ["train", "val", "test"][i % 3], "n_repeats": 64,
            "pool": 8, "accesses": np.asarray(acc, np.int8), "hist_len": len(acc),
            "p_l1": (t == 0).astype(np.float32), "p_l2": (t == 1).astype(np.float32),
            "p_dram": (t == 2).astype(np.float32),
        })
    pd.DataFrame(recs).to_parquet(d / "samples.parquet", index=False)
    (d / "meta.json").write_text(json.dumps({"W": W, "tiers": tiers, "tier_stats": {"x": 1}}))


def test_split_levels(tmp_path):
    rows = [([0, 1, 0, 2, 1], [2, 2, 0, 2, 1]),      # L1 hit at t=2, L2 hit at t=4
            ([3, 3, 3], [2, 0, 0]),
            ([4, 5, 4, 5], [2, 2, 1, 2])]
    src = tmp_path / "ds"
    _write_tier_dataset(src, rows)
    d1, d2 = split_tiers(src, l1_ways=6)
    l1 = pd.read_parquet(d1 / "samples.parquet")
    l2 = pd.read_parquet(d2 / "samples.parquet")
    m1, m2 = json.loads((d1 / "meta.json").read_text()), json.loads((d2 / "meta.json").read_text())
    assert (m1["W"], m2["W"], m1["level"], m2["level"]) == (6, 16, "L1", "L2")
    assert not m1["tiers"] and not m2["tiers"]
    # L1: every access, hit = L1
    assert [list(a) for a in l1["accesses"]] == [r[0] for r in rows]
    assert [list(p) for p in l1["p_hit"]] == [[1.0 if x == 0 else 0.0 for x in r[1]] for r in rows]
    # L2: only the L1 misses, in order, hit = L2 given an L1 miss, with original positions
    assert [list(a) for a in l2["accesses"]] == [[0, 1, 2, 1], [3], [4, 5, 4, 5]]
    assert [list(p) for p in l2["p_hit"]] == [[0, 0, 0, 1], [0], [0, 0, 1, 0]]
    assert [list(p) for p in l2["orig_pos"]] == [[0, 1, 3, 4], [0], [0, 1, 2, 3]]
    assert list(l2["hist_len"]) == [4, 1, 4]
    assert list(l1["split"]) == list(l2["split"]) == ["train", "val", "test"]   # same streams, same splits


def test_split_conditional_probability(tmp_path):
    """Noisy repeats: p_hit of L2 is P(L2 | not L1) on accesses where most repeats were not L1."""
    src = tmp_path / "noisy"
    src.mkdir()
    pd.DataFrame([{"stream_id": "s0", "source": "hw", "split": "train", "n_repeats": 64, "pool": 8,
                   "accesses": np.array([0, 0, 1], np.int8), "hist_len": 3,
                   "p_l1": np.array([0.0, 0.75, 0.25], np.float32),
                   "p_l2": np.array([0.0, 0.25, 0.5], np.float32),
                   "p_dram": np.array([1.0, 0.0, 0.25], np.float32)}]).to_parquet(src / "samples.parquet")
    (src / "meta.json").write_text(json.dumps({"W": 16, "tiers": True}))
    _, d2 = split_tiers(src, l1_ways=6)
    l2 = pd.read_parquet(d2 / "samples.parquet")
    assert list(l2["orig_pos"][0]) == [0, 2]                 # t=1 was mostly L1
    np.testing.assert_allclose(l2["p_hit"][0], [0.0, 0.5 / 0.75], rtol=1e-6)


def test_split_rejects_non_tier_data(tmp_path):
    src = tmp_path / "plain"
    _write_tier_dataset(src, [([0, 1], [2, 2])], tiers=False)
    with pytest.raises(ValueError):
        split_tiers(src, l1_ways=6)


def test_gen_streams_default_is_unchanged():
    """Without pool_min no extra random draw is made, so old seeds give the old streams."""
    def old_gen(n, pool, len_range, rng):                     # the generator before pool_min existed
        lo, hi = len_range
        return [rng.integers(0, pool, size=int(rng.integers(lo, hi + 1))).tolist() for _ in range(n)]
    new, pools = gen_streams(50, 24, (32, 96), np.random.default_rng(7))
    assert new == old_gen(50, 24, (32, 96), np.random.default_rng(7))
    assert pools == [24] * 50


def test_gen_streams_pool_min():
    streams, pools = gen_streams(400, 24, (32, 96), np.random.default_rng(3), pool_min=8)
    assert min(pools) == 8 and max(pools) == 24
    for s, p in zip(streams, pools):
        assert max(s) < p and 32 <= len(s) <= 96
