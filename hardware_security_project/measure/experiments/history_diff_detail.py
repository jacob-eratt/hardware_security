"""Detail of where history_independence2.py found differences (run on the Celeron after it).
Usage: history_diff_detail.py <in.txt> <out.txt> <kind index 1..5>
Prints, for the differing accesses of M: tier change (base -> junk), position in M,
and the raw L1/L2 counts, plus how far into M the first difference appears."""
import sys
from collections import Counter

IN, OUT, J = sys.argv[1], sys.argv[2], int(sys.argv[3])
R, K = 64, 6
streams = [list(map(int, ln.split()[1:])) for ln in open(IN).read().splitlines()[1:] if ln.strip()]
rows = [ln.split() for ln in open(OUT) if ln.strip()]


def tiers(row, L):
    out = []
    for tok in row[:L]:
        n1, nh = map(int, tok.split(","))
        out.append((0 if n1 > R / 2 else 1 if nh > R / 2 else 2, n1, nh))
    return out


change, first_pos, frac_pos, ex = Counter(), Counter(), Counter(), []
n_streams = len(streams) // K
for i in range(n_streams):
    m = streams[K * i]; L = len(m)
    b = tiers(rows[K * i], L); t = tiers(rows[K * i + J], L)
    diffs = [p for p in range(L) if b[p][0] != t[p][0]]
    if not diffs:
        continue
    first_pos[min(diffs[0] // 8 * 8, 96)] += 1
    for p in diffs:
        change[("L1", "L2", "DRAM")[b[p][0]] + "->" + ("L1", "L2", "DRAM")[t[p][0]]] += 1
        frac_pos[int(10 * p / L)] += 1
    if len(ex) < 6:
        ex.append((i, L, [(p, m[p], b[p][1:], t[p][1:]) for p in diffs[:4]]))
print("tier changes:", dict(change))
print("first difference at position (bucket of 8):", dict(sorted(first_pos.items())))
print("differences by relative position in M (tenths):", dict(sorted(frac_pos.items())))
for e in ex:
    print("  stream", e[0], "len", e[1], "(pos, line, base nL1/nHit, junk nL1/nHit):", e[2])
