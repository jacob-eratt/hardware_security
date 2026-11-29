"""Eviction-decision accuracy from a correct state. VALIDATION split only.

Free-running accuracy mixes two things: how often the model picks a wrong victim, and
how long each wrong pick keeps its residency wrong afterwards. This script measures
the first one alone. Residency is kept consistent with the hardware labels at every
step, exactly as during training (cpl.train_hindsight.HindsightChooser, no
exploration): at each full-set miss the victim actually applied is an allowed one.
At every such decision where the labels rule some ways out (allowed set smaller than
W), it records whether the MODEL'S OWN first choice was allowed.

Note: "allowed" means consistent with every later hit/miss label of this stream. It
is the most the labels can say; it may contain more than the hardware's true victim.

    PYTHONPATH=src python scripts/decision_audit.py --data-dir <..._l2> --ckpt runs/x/best.pt
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import torch

from cpl.model.slot_cache import slot_from_ckpt
from cpl.train_hindsight import HindsightChooser
from cpl.train_hits import iterate, load_streams


class AuditChooser(HindsightChooser):
    def __init__(self, A, P, M, n_blocks, stats):
        super().__init__(A, P, M, explore=0.0, conf_weight=False, n_blocks=n_blocks)
        self.stats = stats

    def __call__(self, t, way_lines, score):
        lines = way_lines.cpu().numpy(); sc = score.detach().cpu().numpy()
        B, W = sc.shape
        for i in range(B):
            if not self.M[i, t] or self.lab[i, t]:
                continue
            b = int(self.A[i, t])
            if (lines[i] == b).any() or (lines[i] == self.N).any():
                continue                                   # not a replacement decision
            al = self._allowed(i, t, lines[i])
            self.stats["decisions"] += 1
            if not al:
                self.stats["inconsistent"] += 1
            elif len(al) < W:
                self.stats["constrained"] += 1
                self.stats["model_first_choice_allowed"] += int(int(np.argmax(sc[i])) in al)
                self.stats["chance"] += len(al) / W
                self.stats["allowed_sizes"][len(al)] += 1
        return super().__call__(t, way_lines, score)


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.split == "test":
        raise SystemExit("diagnostics run on val only")
    model = slot_from_ckpt(torch.load(a.ckpt, map_location="cpu", weights_only=False)).eval()
    data = load_streams(a.data_dir, a.split, model.N)
    stats = {"decisions": 0, "inconsistent": 0, "constrained": 0, "model_first_choice_allowed": 0,
             "chance": 0.0, "allowed_sizes": Counter()}
    for A, P, M, kw in iterate(data, 512, False, None):
        model(A, chooser=AuditChooser(A, P, M, model.N, stats), **kw)
    c = max(stats["constrained"], 1)
    out = {"split": a.split, "ways": model.W, "replacement_decisions": stats["decisions"],
           "inconsistent": stats["inconsistent"],
           "decisions_where_labels_rule_out_ways": stats["constrained"],
           "model_first_choice_allowed": stats["model_first_choice_allowed"] / c,
           "random_guess_would_be": stats["chance"] / c,
           "allowed_set_size_histogram": dict(sorted(stats["allowed_sizes"].items()))}
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
