"""Score the in-set rule (tl_policy_model.L3Set) on recorded eviction traces.

Accepts tl_victim.json / tl_victim_x.json (k / reuse sweeps) and tl_hit_trace.py outputs (scenario ->
cuts with per-line presence). Probes where the trials disagree (0.2 < presence < 0.8) are skipped.
Also prints how often the trials of a probe disagree (repeatability: ~0.15% per run in leader sets,
~5% in follower sets in keep mode).

    python tl_trace_eval.py <trace.json> [...]
"""
import json
import re
import sys

import numpy as np

from tl_policy_model import L3Set


def cases(path):
    d = json.load(open(path))
    out = []
    if all("cuts" in v for v in d.values()):                      # tl_hit_trace.py
        for sc, v in d.items():
            for c in v["cuts"]:
                out.append((f"{sc}-cut{c['cut']}", v["seq"][:c["cut"]], c["present"]))
        return out
    probe_x = path.endswith("_x.json")                             # tl_victim.py
    for key, gone in d.items():
        m = re.match(r"T(\d+)-k(\d+)-r(\w+)", key)
        k, r = int(m[2]), (None if m[3] == "None" else int(m[3]))
        seq = [f"A{i}" for i in range(12)] + ([f"A{r}"] if r is not None else []) + [f"X{j}" for j in range(1, k + 1)]
        names = [f"X{j}" for j in range(1, k + 1)] if probe_x else [f"A{i}" for i in range(12)]
        out.append((key, seq, {nm: 1 - g for nm, g in zip(names, gone)}))
    return out


def main():
    for path in sys.argv[1:]:
        wrong = tot = 0
        bad = set()
        allp = []
        for name, seq, pres in cases(path):
            S = L3Set("tl")
            for a in seq:
                if not S.lookup(a):
                    S.access(a)
            for nm, p in pres.items():
                allp.append(p)
                if 0.2 < p < 0.8:
                    continue
                e = (nm in S) != (p >= 0.5)
                wrong += e; tot += 1
                if e:
                    bad.add(name.split("-")[0])
        v = np.array(allp)
        print(f"{path}: rule wrong on {wrong}/{tot} probes ({1 - wrong / tot:.4f}); cases with an error {len(bad)}; "
              f"trial disagreement per run {np.minimum(v, 1 - v).mean():.4f}")


if __name__ == "__main__":
    main()
