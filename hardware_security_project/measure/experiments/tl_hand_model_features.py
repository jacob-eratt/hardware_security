"""Add the hand-written model's per-access predictions to an adaptive stream dataset.

Columns written into <dataset>/samples.parquet (rows must be the raw streams in recording order):
  hm_pred : rule + counter, no outcomes (0/1)
  hm_fb   : rule + counter, set state corrected by the measured outcomes of earlier accesses (0/1)

    python tl_hand_model_features.py <raw dir> <dataset dir>
"""
import sys

import numpy as np
import pandas as pd

from tl_counter_fit import BEST, load, run, run_feedback


def main():
    raw, ds = sys.argv[1], sys.argv[2]
    streams = load(raw)
    p0, p1 = [], []
    a0 = run(streams, *BEST, preds=p0)
    a1 = run_feedback(streams, *BEST, preds=p1)
    df = pd.read_parquet(f"{ds}/samples.parquet")
    assert len(df) == len(streams), (len(df), len(streams))
    o = 0; c0, c1 = [], []
    for (acc, *_), row in zip(streams, df["accesses"]):
        assert np.array_equal(np.asarray(acc), np.asarray(row)), "row order differs from the raw recording"
        L = len(acc)
        c0.append(np.array(p0[o:o + L], np.int8)); c1.append(np.array(p1[o:o + L], np.int8)); o += L
    df["hm_pred"], df["hm_fb"] = c0, c1
    df.to_parquet(f"{ds}/samples.parquet", index=False)
    print(f"{ds}: hand model {a0:.4f}, with outcomes {a1:.4f}; columns hm_pred, hm_fb added")


if __name__ == "__main__":
    main()
