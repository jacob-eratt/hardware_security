"""How many evictions do hit/miss labels PROVE? Validation split only.

The training "correction" (cpl.train_hindsight.HindsightChooser._allowed) deduces from the
hit/miss labels which resident lines could have been the victim of each miss:
  - a line whose next access is a hit must still be there (protected);
  - a line whose next access is a miss must be gone by then, and all such deadlines must be
    met by the misses still to come;
  - a line never used again could go any time.
When exactly one line is possible, the labels prove the victim. When several are, this
script asks whether that is a real limit of the data or a weakness of the deduction. For a
sample of such decisions it builds a WITNESS: an alternative history that evicts another line
there and then continues to the end of the stream, agreeing with every hit and miss. If a
witness exists, two different evictions give the identical hit/miss record, so no algorithm
can tell them apart from hit/miss alone.

The true history (needed to stand at the right state) comes from the fitted rule
(scripts/qlru_reference.py), used only for grading. The deduction itself uses labels only.
Way positions: a new line takes its victim's way, so after one unproven eviction the way
positions of later lines are unknown too, even when the contents become certain again.

    PYTHONPATH=src python scripts/provable_victims.py --data-dir D1 [D2 ...] [--witnesses 1500]
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from cpl.train_hindsight import FAR, next_access
from cpl.train_hits import load_streams

BK = (0, 10, 30, 100, 300, 10 ** 9)


def qlru_victims(a, W):
    """Way used at each access under the fitted rule (true history)."""
    age = [3] + [0] * (W - 1); line = [None] * W; pos = {}; way = []
    for b in a:
        if b in pos:
            w = pos[b]
        else:
            w = line.index(None) if None in line else next((j for j in range(W) if age[j] == 3), 0)
            if line[w] is not None:
                del pos[line[w]]
            line[w] = b; pos[b] = w
        age[w] = 0
        if 3 not in age:
            for j in range(W):
                if j != w:
                    age[j] = min(3, age[j] + 1)
        way.append(w)
    return way


class Deduce:
    """The trainer's victim deduction for one stream, labels only."""

    def __init__(self, a, lab):
        self.a, self.lab, self.L = a, lab, len(a)
        self.nxt = next_access(np.asarray(a)[None], np.array([len(a)]))[0]
        self.cm = np.cumsum(~lab)                                   # misses during [0, t]
        self.last_at = np.full(len(a), -1)                          # previous access of a[t]'s line
        seen = {}
        for t, b in enumerate(a):
            self.last_at[t] = seen.get(b, -1); seen[b] = t

    def allowed(self, t, lines, last):
        free, must = [], []
        for w, x in enumerate(lines):
            d = int(self.nxt[last[x]])
            if d >= FAR or d >= self.L:
                free.append(w)
            elif not self.lab[d]:
                must.append((d, w))
        must.sort()

        def between(d):
            return int(self.cm[d - 1] - self.cm[t]) if d - 1 > t else 0

        def feasible(ms):
            return all(k + 1 <= between(d) for k, (d, _) in enumerate(ms))

        if feasible(must):
            return free + [w for _, w in must]
        return [w for j, (_, w) in enumerate(must) if feasible(must[:j] + must[j + 1:])]

    def witness(self, t0, lines, last, alt_w, true_way):
        """Continue from decision t0 with victim alt_w; True if the run agrees with every label."""
        lines = list(lines); last = dict(last)
        for t in range(t0, self.L):
            b = self.a[t]
            if t > t0:
                res = b in lines
                if res != bool(self.lab[t]):
                    return False
                if res:
                    last[b] = t; continue
                if None in lines:
                    lines[lines.index(None)] = b; last[b] = t; continue
                al = self.allowed(t, lines, last)
                if not al:
                    return False
                w = true_way[t] if true_way[t] in al else al[0]       # rejoin the true history if possible
            else:
                w = alt_w
            lines[w] = b; last[b] = t
        return True


def bucket(k):
    for lo, hi in zip(BK[:-1], BK[1:]):
        if lo <= k < hi:
            return f"{lo}-{hi if hi < 10 ** 9 else 'end'}"


def lines_bucket(n):
    return "17" if n == 17 else "18-19" if n <= 19 else "20-24" if n <= 24 else "25+"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", nargs="+", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--ways", type=int, default=16)
    ap.add_argument("--witnesses", type=int, default=1500, help="unproven decisions to test per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.split == "test":
        raise SystemExit("diagnostics run on val only")
    W = a.ways; rng = np.random.default_rng(a.seed); res = {}
    for d in a.data_dir:
        data = load_streams(d, a.split)
        by_lines = defaultdict(lambda: [0, 0]); by_depth = defaultdict(lambda: [0, 0])
        n_cand = defaultdict(int); bad = 0; unproven = []
        first_unproven = []
        for i in range(len(data["lens"])):
            s = data["A"][i, : data["lens"][i]].tolist(); lab = data["P"][i, : data["lens"][i]] > 0.5
            if len(s) < 2:
                continue
            tw = qlru_victims(s, W); de = Deduce(s, lab)
            nl = lines_bucket(len(set(s)))
            lines = [None] * W; last = {}; k = 0; fu = None
            for t, b in enumerate(s):
                if b in lines:
                    last[b] = t; continue
                if None in lines:
                    lines[lines.index(None)] = b; last[b] = t; continue
                al = de.allowed(t, lines, last)
                if tw[t] not in al:
                    bad += 1
                proved = len(al) == 1
                by_lines[nl][0] += proved; by_lines[nl][1] += 1
                by_depth[bucket(k)][0] += proved; by_depth[bucket(k)][1] += 1
                n_cand[min(len(al), 16)] += 1
                if not proved:
                    if fu is None:
                        fu = k
                    unproven.append((i, t, k))
                lines[tw[t]] = b; last[b] = t; k += 1
            if k:
                first_unproven.append(fu)
        # witnesses on a random sample of the unproven decisions
        sample = [unproven[j] for j in rng.permutation(len(unproven))[: a.witnesses]]
        found = 0; tried = 0
        for i, t0, _ in sample:
            s = data["A"][i, : data["lens"][i]].tolist(); lab = data["P"][i, : data["lens"][i]] > 0.5
            tw = qlru_victims(s, W); de = Deduce(s, lab)
            lines = [None] * W; last = {}
            for t in range(t0):                                       # true state just before t0
                b = s[t]
                if b not in lines:
                    lines[lines.index(None) if None in lines else tw[t]] = b
                last[b] = t
            al = de.allowed(t0, lines, last)
            alts = [w for w in al if w != tw[t0]]
            tried += 1
            found += any(de.witness(t0, lines, last, w, tw) for w in alts[:3])
        tot = sum(v[1] for v in by_lines.values()); prov = sum(v[0] for v in by_lines.values())
        fu = [x for x in first_unproven]
        row = {"decisions": tot, "proved": prov / max(tot, 1), "true_victim_not_allowed (bug check)": bad,
               "proved_by_lines": {k: {"n": v[1], "proved": v[0] / v[1]} for k, v in sorted(by_lines.items())},
               "proved_by_depth": {k: {"n": v[1], "proved": v[0] / v[1]}
                                   for k, v in sorted(by_depth.items(), key=lambda x: int(x[0].split("-")[0]))},
               "possible_victims_count": dict(sorted(n_cand.items())),
               "streams_with_evictions": len(fu), "streams_all_proved": sum(x is None for x in fu),
               "first_unproven_decision_median": float(np.median([x for x in fu if x is not None])) if any(
                   x is not None for x in fu) else None,
               "witness_tested": tried, "witness_found": found}
        res[d] = row
        print(f"\n{d} [{a.split}]: {tot} evictions, hit/miss proves the victim in {row['proved']:.4f} "
              f"(bug check: true victim excluded {bad} times)")
        print("   by lines in stream: " + ", ".join(f"{k}: {v['proved']:.3f} (n {v['n']})"
                                                   for k, v in row["proved_by_lines"].items()))
        print("   by depth: " + ", ".join(f"{k}: {v['proved']:.3f}" for k, v in row["proved_by_depth"].items()))
        print(f"   possible victims at a decision: {row['possible_victims_count']}")
        print(f"   streams fully proved {row['streams_all_proved']}/{row['streams_with_evictions']}; "
              f"median first unproven eviction {row['first_unproven_decision_median']}")
        print(f"   unproven decisions with a witness (another eviction, same hit/miss record): {found}/{tried}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
