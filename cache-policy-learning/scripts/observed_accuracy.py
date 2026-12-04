"""Observed-outcome hit/miss accuracy of a trained slot model (cpl.observed): access t is
predicted from residency built with the TRUE outcomes of accesses < t, as a predictor would run
next to the hardware. Reported next to free-running accuracy on the same split.

    PYTHONPATH=src python scripts/observed_accuracy.py --ckpt runs/x/best.pt --data-dir D [--split val]
"""
import argparse
import json

import torch

from cpl.model.slot_cache import slot_from_ckpt
from cpl.train_hindsight import evaluate_observed
from cpl.train_hits import evaluate, load_streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    ap.add_argument("--final-test", action="store_true",
                    help="the ONE grading of a test split: needs --split test and a new --out file")
    a = ap.parse_args()
    if a.final_test:
        from pathlib import Path
        if a.split != "test" or not a.out or Path(a.out).exists():
            raise SystemExit("--final-test needs --split test and an --out file that does not exist yet")
    elif a.split == "test":
        raise SystemExit("diagnostics run on val only (the one test grading uses --final-test)")
    torch.set_num_threads(4)
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False)).eval()
    data = load_streams(a.data_dir, a.split, model.N)
    res = {"observed_outcome": evaluate_observed(model, data, bs=256),
           "free_running": evaluate(model, data, "cpu", bs=256)}
    print(json.dumps(res))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
