"""Score fixed replacement rules (nanoBench's picks, textbook policies) on hardware-MEASURED victims,
with the same decisions and metrics as `eviction_accuracy.py --truth measured` uses for a model.
VALIDATION split only. The rules are what is being graded here; none of them feeds any model.

Metrics (definitions shared with eviction_accuracy.py):
  right victim       at each miss with the set full, given the true contents and history so far
                     (the rule's bookkeeping rebuilt from the measured ways), does the rule pick
                     the measured victim?
  per access         the rule alone, on its own contents: predicted hit/miss vs measured
  no wrong eviction  streams (with at least one eviction) whose contents never differ from the
                     measured contents

QLRU rules follow Abel & Reineke (nanoBench, ISPASS'20, s. V-B2), as scripts/fit_policy_traces.py.
Two ways to start a stream:
  sync   the state the engine's sync reset leaves (way 0 age 3, the others 0); empty ways keep
         their ages and count in the "no age 3" check. This is what nanoBench's simulator
         predicts with our sync as -initSeq (QLRU_H00_M0_R1_U3 scored 0 there).
  wbinvd nanoBench's default assumption: empty set, every age 3, only valid lines age.

--truth rule (sets with measured hit/miss but no measured victims, e.g. the long streams): the true
ways come from the answer-key rule (eviction_accuracy.rule_history), and a stream whose measured
hit/miss differs from the rule anywhere is dropped. Then nanoBench+sync's right victim is 100% by
construction; only its hit/miss is a check against the hardware.

    PYTHONPATH=src python scripts/compare_rules_measured.py --data-dir D1 [D2 ...] [--truth rule]
        [--out runs/x.json]
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eviction_accuracy import bucket, measured_history, rule_history  # noqa: E402

W = 16


class QLRU:
    def __init__(self, x, y, m, r, u, start):
        self.x, self.y, self.m, self.r, self.u = x, y, m, r, u
        self.sync = start == "sync"
        self.line = [None] * W
        self.age = [3] + [0] * (W - 1) if self.sync else [3] * W
        self.undefined = 0

    def victim(self):
        if None in self.line:
            return self.line.index(None)
        c = [k for k in range(W) if self.age[k] == 3]
        if c:
            return c[0]
        if self.r != "R1":
            self.undefined += 1          # R0 leaves this case open; take the leftmost, as R1
        return 0

    def access(self, b, w, hit):
        if hit:
            a = self.age[w]
            self.age[w] = self.x if a == 3 else (self.y if a == 2 else 0)
        else:
            self.line[w] = b
            self.age[w] = self.m
        ks = list(range(W)) if self.sync else [k for k in range(W) if self.line[k] is not None]
        if not ks or any(self.age[k] == 3 for k in ks):
            return
        mx = max(self.age[k] for k in ks)
        for k in ks:
            if self.u in ("U1", "U3") and k == w:
                continue
            self.age[k] = min(3, self.age[k] + ((3 - mx) if self.u in ("U0", "U1") else 1))


class LRU:
    def __init__(self):
        self.line = [None] * W; self.last = [-1] * W; self.t = 0

    def victim(self):
        return self.line.index(None) if None in self.line else int(np.argmin(self.last))

    def access(self, b, w, hit):
        self.line[w] = b; self.last[w] = self.t; self.t += 1


class BitPLRU:
    """Reset-all bit-PLRU, as eviction_accuracy.TrueStateChooser."""

    def __init__(self):
        self.line = [None] * W; self.cand = np.ones(W, bool)

    def victim(self):
        return self.line.index(None) if None in self.line else int(np.argmax(self.cand))

    def access(self, b, w, hit):
        self.line[w] = b; self.cand[w] = False
        if not self.cand.any():
            self.cand[:] = True


def qlru(name, start):
    h, m, r, u = name.split("_")[1:5]
    return lambda: QLRU(int(h[1]), int(h[2]), int(m[1]), r, u, start)


RULES = {
    "nanoBench+sync: QLRU_H00_M0_R1_U3": qlru("QLRU_H00_M0_R1_U3", "sync"),
    "nanoBench+sync runner-up (score 4): QLRU_H00_M0_R1_U2": qlru("QLRU_H00_M0_R1_U2", "sync"),
    "nanoBench plain best (score 24, tied): QLRU_H00_M0_R1_U0": qlru("QLRU_H00_M0_R1_U0", "wbinvd"),
    "right rule, nanoBench's default start: QLRU_H00_M0_R1_U3": qlru("QLRU_H00_M0_R1_U3", "wbinvd"),
    "Ice Lake L2 rule (uops.info): QLRU_H00_M1_R0_U1": qlru("QLRU_H00_M1_R0_U1", "wbinvd"),
    "LRU": LRU,
    "bit-PLRU": BitPLRU,
}


def true_history(a, lab, fw, truth):
    if truth == "measured":
        return measured_history(a, lab, fw, W)
    h, way, cont, _ = rule_history(a, W)
    return h, way, cont, bool((h == lab).all())


def score(make, streams, truth):
    right = dec_total = acc_ok = n_acc = undefined = 0
    free = []; per = []
    for row, (a, lab, fw) in enumerate(streams):
        h, way, cont, ok = true_history(a, lab, fw, truth)
        if not ok:
            continue
        s = make(); r_s = d_s = 0                           # given the true state
        for t, b in enumerate(a):
            w = int(way[t])
            if not h[t] and None not in s.line:
                r_s += s.victim() == w; d_s += 1
            s.access(b, w, bool(h[t]))
        right += r_s; dec_total += d_s
        undefined += getattr(s, "undefined", 0)
        s = make(); pos = {}; diff = np.zeros(len(a), bool); a_s = 0  # free-running
        for t, b in enumerate(a):
            hit = b in pos
            w = pos[b] if hit else s.victim()
            if not hit:
                if s.line[w] is not None:
                    del pos[s.line[w]]
                pos[b] = w
            s.access(b, w, hit)
            a_s += hit == bool(lab[t])
            diff[t] = any((-1 if x is None else x) != c for x, c in zip(s.line, cont[t]))
        acc_ok += a_s; n_acc += len(a)
        full = np.r_[False, (cont[:-1] >= 0).all(1)]
        dec = (~h) & full
        fwr = None
        if dec.sum():
            k_at = np.cumsum(dec) - 1
            fwr = None if not diff.any() else int(k_at[int(np.argmax(diff))])
            free.append(fwr)
        per.append({"row": row, "n_access": len(a), "decisions": d_s, "right": int(r_s),
                    "first_wrong": fwr, "acc_hits": int(a_s)})
    return per, {"decisions": dec_total, "right_victim": right / max(dec_total, 1),
            "per_access_hit_miss_acc": acc_ok / max(n_acc, 1),
            "streams_with_evictions": len(free), "no_wrong_eviction": sum(f is None for f in free),
            "first_wrong_depth": dict(sorted(Counter(bucket(f) for f in free if f is not None).items())),
            "undefined_R0_cases": undefined}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--truth", choices=["measured", "rule"], default="measured")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.split != "val":
        raise SystemExit("validation only")
    res = {}
    for d in a.data_dir:
        cols = ["accesses", "p_hit", "split"] + (["filled_way"] if a.truth == "measured" else [])
        df = pd.read_parquet(Path(d) / "samples.parquet", columns=cols)
        df = df[df.split == a.split]
        streams = [(np.asarray(r.accesses).tolist(), np.asarray(r.p_hit) > 0.5,
                    np.asarray(r.filled_way) if a.truth == "measured" else None) for r in df.itertuples()]
        res[d] = {}
        print(f"\n{d} [{a.split}] {len(streams)} streams, truth={a.truth}")
        for name, make in RULES.items():
            per, r = score(make, streams, a.truth); res[d][name] = {**r, "per_stream": per}
            print(f"  {name:58s} right victim {r['right_victim']:.4%} of {r['decisions']}  per access "
                  f"{r['per_access_hit_miss_acc']:.4%}  no wrong eviction {r['no_wrong_eviction']}/"
                  f"{r['streams_with_evictions']}" + (f"  (R0 undefined {r['undefined_R0_cases']})"
                                                      if r["undefined_R0_cases"] else ""))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
