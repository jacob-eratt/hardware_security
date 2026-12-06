"""Parse replPolicy HTML (with -rep): actual may be '{a, b}'. Per policy: sequences where the
simulated hit count is not among the measured ones, and signed error to the nearest measured."""
import re, sys, collections
tot = collections.Counter(); err = collections.defaultdict(list)
nvar = nseq = 0; spreads = collections.Counter(); heads_all = None
for f in sys.argv[1:]:
    h = open(f).read()
    heads = [re.sub("<br>", "", x) for x in re.findall(r"<th>(.*?)</th>", h)][2:]
    for row in re.findall(r"<tr><td>(.*?)</tr>", h, re.S):
        cells = re.findall(r"<td[^>]*>(.*?)</td>", "<td>" + row)
        act = [int(float(x)) for x in cells[1].strip("{}").split(",")]
        nseq += 1
        if len(act) > 1: nvar += 1; spreads[max(act) - min(act)] += 1
        for p, s in zip(heads, cells[2:]):
            s = int(float(s))
            if s not in act:
                tot[p] += 1; err[p].append(min((s - a for a in act), key=abs))
            else:
                tot[p] += 0
print(f"{nseq} sequences; measured hit count varied between the 3 repeats in {nvar} (spread: {dict(spreads)})")
print("policy                      wrong  (sim - nearest measured, on wrong ones)")
for p in sorted(tot, key=lambda p: tot[p])[:15]:
    print(f"{p:28s} {tot[p]:4d}   {sorted(collections.Counter(err[p]).items())}")
