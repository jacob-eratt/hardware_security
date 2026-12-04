"""Right victim, streams with no wrong eviction, and per-access hit/miss, split by stream length,
from per-stream records (eviction_accuracy.py --per-stream for a model, compare_rules_measured.py
for fixed rules). All datasets in a file are pooled.

    python scripts/by_length_table.py --edges 500,1000 --model H3=runs/a.json --rules runs/b.json
        [--only NAME ...] [--out runs/x.json]
"""
import argparse
import json
from pathlib import Path


def buckets(edges):
    lo = [0] + edges; hi = edges + [None]
    return [(a, b, f"<{b}" if a == 0 else (f"{a}+" if b is None else f"{a}-{b - 1}")) for a, b in zip(lo, hi)]


def summarise(per, bks):
    out = {}
    for lo, hi, name in bks:
        ps = [p for p in per if p["n_access"] >= lo and (hi is None or p["n_access"] < hi)]
        ev = [p for p in ps if p["decisions"] > 0]
        d = sum(p["decisions"] for p in ps); n = sum(p["n_access"] for p in ps)
        out[name] = {"streams": len(ps), "max_len": max((p["n_access"] for p in ps), default=0),
                     "decisions": d,
                     "right_victim": sum(p["right"] for p in ps) / d if d else None,
                     "no_wrong_eviction": sum(p["first_wrong"] is None for p in ev), "streams_with_evictions": len(ev),
                     "per_access": sum(p["acc_hits"] for p in ps) / n if n else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="500,1000")
    ap.add_argument("--model", action="append", default=[], help="NAME=eviction_accuracy json (with per_stream)")
    ap.add_argument("--rules", action="append", default=[], help="compare_rules_measured json")
    ap.add_argument("--only", nargs="*", default=None, help="rule names to keep (substring match)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    bks = buckets([int(x) for x in a.edges.split(",")])
    rows = {}
    for spec in a.model:
        name, path = spec.split("=", 1)
        r = json.loads(Path(path).read_text())
        rows[name] = [p for v in r.values() for p in v["per_stream"]]
    for path in a.rules:
        r = json.loads(Path(path).read_text())
        for v in r.values():
            for name, x in v.items():
                if a.only is None or any(o in name for o in a.only):
                    rows.setdefault(name, []).extend(x["per_stream"])
    res = {name: summarise(per, bks) for name, per in rows.items()}
    cols = [b[2] for b in bks]
    first = next(iter(res.values()))
    print("buckets (accesses reaching the L2): " + ", ".join(
        f"{c}: {first[c]['streams']} streams, {first[c]['decisions']} evictions, longest {first[c]['max_len']}"
        for c in cols))
    for metric, fmt in (("right_victim", lambda s: f"{s['right_victim']:.2%}" if s["right_victim"] is not None else "-"),
                        ("no_wrong_eviction", lambda s: f"{s['no_wrong_eviction']}/{s['streams_with_evictions']}"),
                        ("per_access", lambda s: f"{s['per_access']:.2%}" if s["per_access"] is not None else "-")):
        print(f"\n{metric}")
        print(f"  {'':60s}" + "".join(f"{c:>14s}" for c in cols))
        for name, s in res.items():
            print(f"  {name:60s}" + "".join(f"{fmt(s[c]):>14s}" for c in cols))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
