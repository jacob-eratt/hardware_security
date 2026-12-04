"""Score an L2 model on crafted eviction-trace probes (measure/experiments/eviction_traces.py):
the nanoBench-style counterexample count. For each probe the model runs free on the probe's
access sequence (D markers dropped: they do not touch the L2 set; every access in these
families reaches L2) followed by the probe line, and predicts whether it hits in L2.
Only probes the hardware answered consistently (>= 75 % of repeats) are scored.

    PYTHONPATH=src python scripts/eval_traces_model.py --l2 runs/x/best.pt runs/traces/traces_sync_32.json ...
"""
import argparse
import json
from collections import Counter

import numpy as np
import torch

from cpl.eval_hierarchy import run_slot
from cpl.model.slot_cache import slot_from_ckpt


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2", required=True)
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    m = slot_from_ckpt(torch.load(a.l2, map_location="cpu", weights_only=False)).eval()
    seqs, want, fams = [], [], []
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
            if max(s) >= m.N:
                continue
            seqs.append(np.asarray(s, np.int64)); want.append(f >= 0.75); fams.append(q["fam"])
    pred = run_slot(m, seqs)
    wrong = Counter(); n = Counter()
    for p, w, f in zip(pred, want, fams):
        n[f] += 1; wrong[f] += int(bool(p[-1]) != w)
    print(f"consistent probes {sum(n.values())}: model wrong on {sum(wrong.values())} "
          f"by family {dict(sorted(wrong.items()))} of {dict(sorted(n.items()))}")


if __name__ == "__main__":
    main()
