"""Do the deviating sets form their own consistent group? Pairwise label distances
(L2-vs-DRAM on accesses that missed L1 in both sets), run A only; and how many sets sit
closer to the outlier group's typical behaviour than to the majority's."""
import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, "scripts")
from analyze_set_sweep import labels  # noqa: E402

recs = [json.loads(l) for l in open(sys.argv[1])]
ok = {r["set"]: r for r in recs if r["ok"]}
R = next(iter(ok.values()))["R"]
sets = sorted(ok)
X = np.stack([np.concatenate(labels(ok[s]["counts"][0], R)) for s in sets])
Y = np.stack([np.concatenate(labels(ok[s]["counts"][1], R)) for s in sets])


def dist(a, b):
    m = (a != 0) & (b != 0)
    return int(((a != b) & m).sum())


maj = np.array([Counter(c).most_common(1)[0][0] for c in X.T])
dev = np.array([dist(x, maj) for x in X])
grp_idx = [i for i in range(len(sets)) if dev[i] >= 10]
grp = np.array([Counter(c).most_common(1)[0][0] for c in X[grp_idx].T])
print(f"majority vs outlier-group typical behaviour: {dist(maj, grp)} labels apart")
inside = [dist(X[i], grp) for i in grp_idx]
print(f"outlier sets' distance to their OWN group's typical behaviour: median {np.median(inside):.0f}, max {max(inside)}")
print(f"outlier sets' distance to the majority:                       median {np.median(dev[grp_idx]):.0f}")
to_maj = np.array([dist(x, maj) for x in X]); to_grp = np.array([dist(x, grp) for x in X])
closer = [sets[i] for i in range(len(sets)) if to_grp[i] < to_maj[i]]
print(f"sets closer to the outlier group than to the majority: {len(closer)}")
print("   ", closer)
# the same classification from run B (independent measurement)
to_majB = np.array([dist(y, maj) for y in Y]); to_grpB = np.array([dist(y, grp) for y in Y])
closerB = [sets[i] for i in range(len(sets)) if to_grpB[i] < to_majB[i]]
print(f"same, using run B: {len(closerB)}; agree with run A on {len(set(closer) & set(closerB))}")
