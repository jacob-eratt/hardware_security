"""Set-dueling test: does a set's behaviour change when miss traffic elsewhere pushes a
shared policy switch? Compares each set's labels under a push (one-condition sweep file)
with the same set's two no-traffic runs from sweep 1 (its own noise baseline).

    python scripts/dueling_compare.py sweep_none.jsonl sub_thrash.jsonl [sub_reuse.jsonl ...]
"""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "scripts")
from analyze_set_sweep import labels  # noqa: E402

GROUP = {5, 67, 69, 139, 181, 244, 261, 322, 326, 327, 395, 505, 585, 586, 707, 709, 721, 770, 836, 902, 951, 966}


def load(path):
    return {r["set"]: r for r in (json.loads(l) for l in open(path)) if r["ok"]}


def dist(a, b):
    m = (a != 0) & (b != 0)
    return int(((a != b) & m).sum())


base = load(sys.argv[1])
R = next(iter(base.values()))["R"]
NA = {s: np.concatenate(labels(r["counts"][0], R)) for s, r in base.items()}
NB = {s: np.concatenate(labels(r["counts"][1], R)) for s, r in base.items()}
maj_sets = [s for s in NA if s not in GROUP]
maj = np.array([Counter(c).most_common(1)[0][0] for c in np.stack([NA[s] for s in maj_sets]).T])
grp = np.array([Counter(c).most_common(1)[0][0] for c in np.stack([NA[s] for s in GROUP if s in NA]).T])
print(f"no traffic: majority vs group typical behaviour {dist(maj, grp)} labels apart")

for path in sys.argv[2:]:
    push = load(path)
    cond = next(iter(push.values()))["cond"]
    P = {s: np.concatenate(labels(r["counts"][0], R)) for s, r in push.items()}
    both = [s for s in P if s in NA]
    rows = []
    for s in both:
        noise = dist(NA[s], NB[s])
        change = min(dist(P[s], NA[s]), dist(P[s], NB[s]))
        rows.append((s, s in GROUP, noise, change, dist(P[s], maj), dist(P[s], grp)))
    print(f"\n===== push: {cond}   ({len(both)} sets measured; failed self-test: "
          f"{sorted(set(push) ^ set(json.loads(l)['set'] for l in open(path)))})")
    for name, sel in (("majority sets", False), ("22-group sets", True)):
        rr = [r for r in rows if r[1] == sel]
        if not rr:
            continue
        noise = np.array([r[2] for r in rr]); ch = np.array([r[3] for r in rr])
        closer_grp = sum(r[5] < r[4] for r in rr)
        print(f"  {name:14s} n={len(rr):3d}  own noise median {np.median(noise):4.1f}  change under push median "
              f"{np.median(ch):5.1f} (max {ch.max():3d})  sets changed by >=10: {int((ch >= 10).sum()):3d}  "
              f"now closer to the group's no-traffic behaviour: {closer_grp}")
    pm = np.array([Counter(c).most_common(1)[0][0] for c in np.stack([P[s] for s in both if s not in GROUP]).T])
    print(f"  majority under push vs majority without traffic: {dist(pm, maj)} labels apart; "
          f"vs group without traffic: {dist(pm, grp)}")
    odd = [r[0] for r in rows if dist(P[r[0]], pm) >= 10]
    print(f"  sets that stand out from the majority UNDER this push: {len(odd)} {odd[:40]}")
