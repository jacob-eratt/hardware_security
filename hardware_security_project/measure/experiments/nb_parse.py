"""Parse nanoBench replPolicy HTML tables: per policy, mismatches and hit-count errors over sets."""
import re, sys, collections
tot = collections.Counter(); err = collections.defaultdict(list); actual_all = {}
for f in sys.argv[1:]:
    h = open(f).read()
    heads = [re.sub("<br>", "", x) for x in re.findall(r"<th>(.*?)</th>", h)][2:]
    for row in re.findall(r"<tr><td>(.*?)</tr>", h, re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", "<td>" + row)
        seq, act, sims = cells[0], cells[1], cells[2:]
        a = int(act.strip("{}").split(",")[0]); actual_all[(f, seq)] = a
        for p, s in zip(heads, sims):
            d = float(s) - a
            if d: tot[p] += 1; err[p].append(d)
pol = sorted(set(err) | set(heads), key=lambda p: tot[p])
n = len(actual_all)
print(f"{n} sequences; mean actual hits {sum(actual_all.values())/n:.1f}")
print("policy                      wrong  (sim-actual on wrong ones)")
for p in pol[:20]:
    e = err[p]
    print(f"{p:28s} {tot[p]:4d}   {sorted(collections.Counter(int(x) for x in e).items())}")
