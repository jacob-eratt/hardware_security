"""Tiger Lake L3: many-set recordings (tl_multiset_program.py) -> multi-set hit-model dataset for
cache-policy-learning's train_hindsight (one stream per program, all its target sets), and scoring of
a trained multi-set slot model on leader / follower sets.

Per access: the line (id unique within the stream; set slot k gets ids k*POOL + 0.. for lines used
more than once, k*POOL + 16.. for one-off lines), its set (target key), the outcome, and three extra
inputs (meta side_cols, given to the model as log1p(v) / 4):
  leader    the accessed set is a leader set (1) or a follower set (0)
  push_new  new leader-set lines loaded since the previous access (the pushers of a leader access;
            drop evidence for the keep/drop mode)
  push_old  leader-set lines loaded again since the previous access (keep evidence)

  keep_p    (with --keep) the keep/drop model's P(keep) for a new fetch cast out of the L2 at this step
            (cpl.train_keepdrop run dir, or "counter" for the refit hand counter's keep 0/1), given
            as is (meta side_raw). Computed from leader traffic and simulated leader-set events only.

    python tl_multiset_dataset.py build <out dir> <recording dir> [...] [--test] [--keep <run dir | counter>]
    python tl_multiset_dataset.py eval <dataset dir> <run dir> [...]
"""
import glob
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

THR = 160
POOL = 128
SETS = 9
SIDE = ["leader", "push_new", "push_old"]


def program_stream(f):
    d = np.load(f)
    tg, ln, ld, hit = d["target"], d["line"], d["leader"], d["lat"] < THR
    cnt = {}
    for t, x in zip(tg, ln):
        cnt[(int(t), int(x))] = cnt.get((int(t), int(x)), 0) + 1
    slot, ids, nxt_re, nxt_one = {}, {}, {}, {}
    acc = []
    for t, x in zip(tg, ln):
        t, x = int(t), int(x)
        k = slot.setdefault(t, len(slot))
        if (t, x) not in ids:
            if cnt[(t, x)] > 1:
                ids[(t, x)] = nxt_re.get(t, 0); nxt_re[t] = ids[(t, x)] + 1
                assert ids[(t, x)] < 16, "more than 16 reused lines in a set"
            else:                                   # one-off: 16..POOL-1, recycled only after 112 others
                o = nxt_one.get(t, 0); nxt_one[t] = o + 1
                ids[(t, x)] = 16 + o % (POOL - 16)
        acc.append(k * POOL + ids[(t, x)])
        if cnt[(t, x)] == 1:
            del ids[(t, x)]
    n = len(tg)
    pnew = np.zeros(n, np.int64); pold = np.zeros(n, np.int64)
    seen = set()
    for st, ln_ in zip(d["push_step"], d["push_line"]):
        st = int(st)
        if st + 1 < n:                              # pushers after step st count before access st+1
            if int(ln_) in seen:
                pold[st + 1] += 1
            else:
                pnew[st + 1] += 1; seen.add(int(ln_))
    pf = float(d["pfresh"]) if "pfresh" in d.files else 0.0
    return {"accesses": np.array(acc, np.int64), "sets": tg.astype(np.int64), "p_hit": hit.astype(np.float32),
            "leader": ld.astype(np.int64), "push_new": pnew, "push_old": pold, "pfresh": pf}


def keep_column(f, keep):
    from tl_keepdrop_dataset import from_ms, program_rows
    from tl_keepdrop_l3_check import counter_keep, keep_probs
    X = program_rows(from_ms(np.load(f)), ms=True)[0]
    if keep == "counter":
        return counter_keep(X).astype(np.float32)
    return keep_probs(keep, X)[:, 0].astype(np.float32)


def build(out, recs, test, keep=None):
    import pandas as pd
    rows = []
    for r in recs:
        for f in sorted(glob.glob(f"{r}/prog_*.npz")):
            row = program_stream(f)
            if keep:
                row["keep_p"] = keep_column(f, keep)
            k = len(rows)
            row.update({"stream_id": k, "source": f"{Path(r).name}/{Path(f).name}", "n_repeats": 1,
                        "split": "test" if test else ("val" if (k * 2654435761) % 100 < 5 else "train")})
            rows.append(row)
    df = pd.DataFrame(rows)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "samples.parquet")
    ph = np.concatenate(df["p_hit"].to_list()); ld = np.concatenate(df["leader"].to_list()).astype(bool)
    meta = {"generator": "measure/experiments/tl_multiset_dataset.py", "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": "hw", "machine": "Tiger Lake i7-1185G7 L3 (clocks pinned, prefetchers off, quiet machine)",
            "W": 12, "pool": POOL, "sets_range": [SETS, SETS], "S": 0,
            "side_cols": SIDE + (["keep_p"] if keep else []), "side_raw": ["keep_p"] if keep else [], "keep_model": keep,
            "recordings": [str(r) for r in recs], "n": len(df), "splits": df["split"].value_counts().to_dict(),
            "thr": THR, "hit_rate_leader": round(float(ph[ld].mean()), 4),
            "hit_rate_follower": round(float(ph[~ld].mean()), 4),
            "pfresh_counts": {str(k): int(v) for k, v in df["pfresh"].value_counts().items()}}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def evaluate(ddir, runs):
    import torch
    from cpl.model.slot_cache import slot_from_ckpt
    from cpl.train_hits import data_geometry, iterate, load_streams
    g = data_geometry(ddir)
    data = load_streams(ddir, None, g["num_blocks"])
    import pandas as pd
    pf = pd.read_parquet(Path(ddir) / "samples.parquet", columns=["pfresh"])["pfresh"].to_numpy()
    for run in runs:
        ck = torch.load(f"{run}/last.pt", map_location="cpu", weights_only=False)
        ck["model"] = torch.load(f"{run}/best.pt", map_location="cpu", weights_only=False)["model"]
        model = slot_from_ckpt(ck).eval()
        res = {}
        with torch.no_grad():
            for j0, (A, P, M, kw) in enumerate(iterate(data, 64, False, None)):
                lo = model(A, **kw) > 0
                ok = (lo == (P > 0.5)) & (M > 0)
                lead = kw["side"][..., 0] > 0
                rows = np.arange(j0 * 64, j0 * 64 + A.shape[0])
                for nm, m in (("all", M > 0), ("leader", (M > 0) & lead), ("follower", (M > 0) & ~lead)):
                    r = res.setdefault(nm, [0, 0]); r[0] += int(ok[m].sum()); r[1] += int(m.sum())
                for k, i in enumerate(rows):
                    key = f"follower pfresh {pf[i]:g}"
                    m = (M[k] > 0) & ~lead[k]
                    r = res.setdefault(key, [0, 0]); r[0] += int(ok[k][m].sum()); r[1] += int(m.sum())
        print(run.rstrip("/").split("/")[-1] + ": " + "  ".join(f"{k} {v[0] / max(v[1], 1):.4f} (n {v[1]})" for k, v in res.items()))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        av = sys.argv[3:]
        keep = None
        if "--keep" in av:
            i = av.index("--keep"); keep = av[i + 1]; av = av[:i] + av[i + 2:]
        build(sys.argv[2], [a for a in av if a != "--test"], "--test" in sys.argv, keep)
    else:
        evaluate(sys.argv[2], sys.argv[3:])
