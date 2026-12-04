"""Exact eviction sequences from streams that touch exactly W+1 lines (train/val only).

With W+1 distinct lines in one set, after the set is full exactly one line is absent. A miss
evicts one resident line, which is then the only absent line, so the next miss in the stream
is its next access: every victim is known with certainty (except after the last miss). Way
positions follow too, given the fill rule (empty ways filled leftmost, the new line takes the
victim's way). This is the eviction sequence nanoBench-style probing would give, but over
thousands of accesses.

On these exact histories every candidate rule is scored from the TRUE state at every
decision (its own bookkeeping, e.g. PLRU bits, rebuilt from the true history), by decision
depth, and the state at each rule's first failure in each stream is summarised.

Candidates (cand = "may be evicted" bit per way; an access clears its way's bit):
  plru_all      when no bit is left, every bit is set again (the reset-all variant)
  plru_text     when no bit is left, every bit except the accessed way's is set (textbook MRU)
  lru           least recently used line

    PYTHONPATH=src python scripts/exact_victims.py --data-dir D [--splits train val] [--out f.json]
"""
import argparse
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

BK = (0, 10, 30, 100, 300, 10 ** 9)


def analyse(a, hit, W):
    """Exact decisions of one stream (list of dicts), or None if its labels are not W+1-exact."""
    a = a.tolist(); hit = hit.tolist()
    T = len(a)
    nxt_miss = [None] * T                        # index of the next miss after t
    nm = None
    for t in range(T - 1, -1, -1):
        nxt_miss[t] = nm
        if not hit[t]:
            nm = t
    way = [None] * W
    pos = {}
    last = {}
    cand = {"plru_all": [True] * W, "plru_text": [True] * W}
    resets = {"plru_all": 0, "plru_text": 0}
    since = {"plru_all": 0, "plru_text": 0}
    recs = []
    k = 0
    for t, b in enumerate(a):
        if hit[t]:
            if b not in pos:
                return None                       # label says hit for a line never seen: not exact
            w = pos[b]
        elif None in way:
            if b in pos:
                return None                       # a miss on a resident line while the set is not full
            w = way.index(None)
        else:
            if b in pos:
                return None                       # miss on a line that must be resident: data not W+1-exact
            j = nxt_miss[t]
            if j is None:
                break                             # victim unknown (no later miss)
            v = a[j]
            if v not in pos:
                return None
            w = pos[v]
            rec = {"k": k, "t": t, "victim": w}
            ls = way
            lt = np.array([last[x] for x in ls])
            rec["rec_rank"] = int((lt > last[v]).sum())                     # W-1 = LRU
            rec["lru_ok"] = int(np.argmin(lt)) == w
            for r, c in cand.items():
                pick = c.index(True)
                rec[r + "_ok"] = pick == w
                rec[r + "_vcand"] = c[w]
                rec[r + "_ncand"] = sum(c)
                rec[r + "_crank"] = sum(c[:w]) if c[w] else -1
                rec[r + "_pick"] = pick
                rec[r + "_resets"] = resets[r]
                rec[r + "_since"] = since[r]
                rec[r + "_bits"] = "".join("1" if x else "0" for x in c)
            recs.append(rec)
            k += 1
            del pos[v]
        way[w] = b; pos[b] = w; last[b] = t
        for r, c in cand.items():
            c[w] = False
            since[r] += 1
            if not any(c):
                for i in range(W):
                    c[i] = True
                if r == "plru_text":
                    c[w] = False
                resets[r] += 1; since[r] = 0
    return recs


def bucket(k):
    for lo, hi in zip(BK[:-1], BK[1:]):
        if lo <= k < hi:
            return f"{lo}-{hi if hi < 10 ** 9 else 'end'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--ways", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if "test" in a.splits:
        raise SystemExit("no test split here")
    W = a.ways
    df = pd.read_parquet(f"{a.data_dir}/samples.parquet")
    df = df[df.split.isin(a.splits)].reset_index(drop=True)
    streams, skipped, recs_all = 0, 0, []
    for acc, ph in zip(df.accesses, df.p_hit):
        acc = np.asarray(acc); ph = np.asarray(ph)
        if len(set(acc.tolist())) != W + 1:
            continue
        if (np.abs(2 * ph - 1) < 0.5).any():
            skipped += 1; continue                # a label the hardware did not repeat
        r = analyse(acc, ph > 0.5, W)
        if r is None:
            skipped += 1; continue
        streams += 1
        recs_all.append(r)
    flat = [x for r in recs_all for x in r]
    print(f"{a.data_dir} {a.splits}: streams with exactly {W + 1} lines {streams} (+{skipped} not exact/skipped), "
          f"exact decisions {len(flat)}")
    rules = ("plru_all", "plru_text", "lru")
    by = defaultdict(list)
    for x in flat:
        by[bucket(x["k"])].append(x)
    print("  decisions      n   " + "   ".join(f"{r:>9}" for r in rules))
    res = {"streams": streams, "decisions": len(flat), "by_depth": {}}
    for key in sorted(by, key=lambda s: int(s.split("-")[0])):
        xs = by[key]
        accs = {r: float(np.mean([x[r + "_ok"] for x in xs])) for r in rules}
        res["by_depth"][key] = {"n": len(xs), **accs}
        print(f"  {key:>9} {len(xs):6d}   " + "   ".join(f"{accs[r]:9.4f}" for r in rules))
    for r in ("plru_all", "plru_text"):
        firsts = []
        for rs in recs_all:
            bad = [x for x in rs if not x[r + "_ok"]]
            if bad:
                firsts.append(bad[0])
        wrong = [x for x in flat if not x[r + "_ok"]]
        print(f"\n  {r}: wrong on {len(wrong)} of {len(flat)} decisions; streams with a failure "
              f"{len(firsts)} of {streams}")
        print(f"    at the FIRST failure per stream:")
        print(f"      depth (decision index)  {sorted(Counter(bucket(x['k']) for x in firsts).items())}")
        print(f"      victim was a candidate  {sum(x[r + '_vcand'] for x in firsts)} of {len(firsts)}")
        print(f"      candidates at the time  {dict(sorted(Counter(x[r + '_ncand'] for x in firsts).items()))}")
        print(f"      victim's candidate rank {dict(sorted(Counter(x[r + '_crank'] for x in firsts).items()))}  "
              f"(0 = leftmost; -1 = not a candidate)")
        print(f"      victim way {dict(sorted(Counter(x['victim'] for x in firsts).items()))}")
        print(f"      rule's pick way {dict(sorted(Counter(x[r + '_pick'] for x in firsts).items()))}")
        print(f"      bit resets so far {dict(sorted(Counter(min(x[r + '_resets'], 20) for x in firsts).items()))}")
        print(f"      accesses since last reset {dict(sorted(Counter(min(x[r + '_since'], 40) for x in firsts).items()))}")
        print(f"      victim recency rank {dict(sorted(Counter(x['rec_rank'] for x in firsts).items()))}  (15 = LRU)")
        res[r] = {"wrong": len(wrong), "streams_failing": len(firsts),
                  "first_fail_examples": [{k: x[k] for k in ("k", "t", "victim", r + "_pick", r + "_bits",
                                                             r + "_resets", r + "_since", "rec_rank")}
                                          for x in firsts[:40]]}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, default=int)


if __name__ == "__main__":
    main()
