"""Detail for global_vs_local.py output (pure Python; run on the Celeron after it).
Per (variant, condition): share of M's L1-miss accesses whose repeats disagree (2..R-2 of R
L2-hit), and how well bit-PLRU (reset sets all bits) predicts M's L2 sub-stream.
Usage: global_vs_local_detail.py <in.txt> <out.txt> [R=32]"""
import sys

IN, OUT = sys.argv[1], sys.argv[2]
R = int(sys.argv[3]) if len(sys.argv) > 3 else 32
CONDS = ["none", "thrash", "miss:4000"]
W = 16
streams = [list(map(int, ln.split()[1:])) for ln in open(IN).read().splitlines()[1:] if ln.strip()]
rows = [ln.split() for ln in open(OUT) if ln.strip()]
C = len(CONDS)


def bitplru(a):
    line, bit, out = [None] * W, [1] * W, []
    for b in a:
        if b in line:
            out.append(True); i = line.index(b)
        else:
            out.append(False)
            i = line.index(None) if None in line else bit.index(1)
            line[i] = b
        bit[i] = 0
        if 1 not in bit:
            bit = [1] * W
    return out


for v, vname in ((0, "M alone"), (1, "M + own-set thrash")):
    for c in range(C):
        part = tot = ok = n2 = exact = ns = 0
        for i in range(len(streams) // 2):
            m = streams[2 * i]; L = len(m)
            row = rows[(2 * i + v) * C + c]
            sub, tru = [], []
            for b, tok in zip(m, row[:L]):
                n1, nh = map(int, tok.split(","))
                if n1 <= R / 2:
                    tot += 1; part += 1 < nh < R - 1
                    sub.append(b); tru.append(nh > R / 2)
            pr = bitplru(sub)
            ok += sum(p == t for p, t in zip(pr, tru)); n2 += len(tru)
            exact += all(p == t for p, t in zip(pr, tru)); ns += 1
        print(f"{vname:20s} {CONDS[c]:10s}: repeats disagree on {part / tot:.4f} of L1-miss accesses | "
              f"bit-PLRU(all) acc {ok / n2:.4f}, streams fully right {exact / ns:.3f}")
