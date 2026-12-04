# DIAGNOSIS ONLY (train/val chunks): which streams hold victims the answer key disagrees with,
# and would a RULE-FREE check (measured ways vs measured hit/miss) have caught them?
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from make_sim_qlru import qlru_ways
for d in sys.argv[2:]:
    df = pd.read_parquet(d + "/samples.parquet")
    bad = []
    for _, r in df.iterrows():
        a = np.asarray(r.accesses).tolist(); lab = np.asarray(r.p_hit) > 0.5
        h, w = qlru_ways(a, 16); fw = np.asarray(r.filled_way); m = np.asarray(r.method)
        dis = np.nonzero((m > 0) & (fw != w))[0]; hm = int((h != lab).sum())
        # rule-free consistency
        line = [None]*16; pos = {}; ok = True; first_incons = None
        for t, b in enumerate(a):
            x = int(fw[t])
            if b in pos:
                if not (lab[t] and pos[b] == x): ok = False; first_incons = first_incons or t
            else:
                if lab[t]: ok = False; first_incons = first_incons or t
                if line[x] is not None: del pos[line[x]]
                line[x] = b; pos[b] = x
        if len(dis) or hm or not ok:
            bad.append((r.stream_id, int(r.pool), r.family, len(a), int((m > 0).sum()), len(dis),
                        int(dis[0]) if len(dis) else None, hm, ok, first_incons))
    print(d.split("/")[-1], f"{len(df)} streams; streams with any problem: {len(bad)}")
    for b in bad[:10]:
        print("   id %s pool %d %s L=%d evictions=%d rule_disagrees=%d (first at %s) hitmiss_vs_rule=%d rule_free_ok=%s first_incons=%s" % b)
