"""Grade probe-measured victims (hardware_security_project cpl.data.probe_victims) against the
fitted L2 rule (scripts/qlru_reference.py). The rule is only a REFERENCE here: the probes
measured the victims without it, so agreement checks the probe method (and the rule) on
evictions that hit/miss could not settle.

    python scripts/check_probe_victims.py --data D [--ways 16]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from make_sim_qlru import qlru_ways


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ways", type=int, default=16)
    a = ap.parse_args()
    df = pd.read_parquet(Path(a.data) / "samples.parquet")
    meta = json.loads((Path(a.data) / "meta.json").read_text())
    agg = defaultdict(lambda: [0, 0]); hm = [0, 0]; streams_exact = 0
    for _, r in df.iterrows():
        acc = np.asarray(r.accesses).tolist(); lab = np.asarray(r.p_hit) > 0.5
        hit, way = qlru_ways(acc, a.ways)
        hm[0] += int((hit == lab).sum()); hm[1] += len(lab)
        fw = np.asarray(r.filled_way); m = np.asarray(r.method)
        exact = True
        for name, code in (("proven", 1), ("probed", 2)):
            sel = m == code
            ok = int((fw[sel] == way[sel]).sum())
            agg[(name, int(r.pool))][0] += ok; agg[(name, int(r.pool))][1] += int(sel.sum())
            exact &= ok == int(sel.sum())
        streams_exact += exact
    print(f"{a.data}: {len(df)} streams; probe checks {meta['checks']}; status {meta['status']}")
    print(f"  rule vs measured hit/miss: {hm[0]}/{hm[1]}")
    for (name, pool), (ok, n) in sorted(agg.items()):
        if n:
            print(f"  {name:7s} victims, {pool} lines: rule agrees {ok}/{n}")
    tot = {nm: [sum(v[0] for k, v in agg.items() if k[0] == nm), sum(v[1] for k, v in agg.items() if k[0] == nm)]
           for nm in ("proven", "probed")}
    print(f"  all: proven {tot['proven'][0]}/{tot['proven'][1]}, probed {tot['probed'][0]}/{tot['probed'][1]}; "
          f"streams where every victim agrees {streams_exact}/{len(df)}")
    print(f"  cost: base {meta['base_accesses']} accesses, probes {meta['probe_accesses']} "
          f"({meta['probe_accesses'] / max(meta['base_accesses'], 1):.0f}x), rounds {meta['rounds']}, "
          f"engine {meta['engine_seconds']} s, total {meta['seconds']} s")


if __name__ == "__main__":
    main()
