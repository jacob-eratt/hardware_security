"""Per-access hit/miss streams in one exact set of the Tiger Lake L3 -> a black-box dataset.

Same task and format as ``cpl.data.hw_stream_dataset`` (the Celeron L2): a stream of accesses to a
pool of lines that all map to one cache set; predict whether each access hits. Here the cache is the
i7-1185G7 L3, measured with the root engine (``measure/l3probe.c``, ``cpl.data.l3_engine``):

  - the pool: ``pool`` lines of one exact L3 set (``set_of``: slice, PA bits 6-16, hashed bit)
  - each access: a timed load of the line, then 28 pushers in its L2 set but other L3 sets (index
    ^0x400 / ^0xC00), so the line leaves L2 and the next access to it is served by the L3 or DRAM
  - engine ``npush 0`` (no helper loads, which could keep lines in L1)
  - each stream is run ``repeats`` times back to back; before every run the pool lines are flushed
  - hit = latency below ``thr`` (160 TSC cycles with clocks pinned); L1/L2-speed reads (< 92) are
    kept apart as ``upper`` counts (they should be rare: the first access after a flush is a miss)

``--sets leader`` uses the 64 leader indexes, which always keep L2 victims, so the labels show the
replacement inside the set only. ``--sets follower`` uses the other indexes, whose keep/drop mode
follows the global counter; there the labels also depend on the mode (record the counter inputs
with them; see docs/lab_notebook/RESULTS_2026-12-04.md).

    # on the Tiger Lake (clocks pinned), in ~/l3_checks with PYTHONPATH=py:
    python -m cpl.data.tl_l3_stream_dataset record --n 20000 --out tl_l3_leader_raw
    # locally, after copying the raw directory back:
    python -m cpl.data.tl_l3_stream_dataset build --raw tl_l3_leader_raw \
        --out data/processed/hw_l3_tl_leader_stream

Adaptive data (``record-adaptive``): the pool is in a FOLLOWER set, whose keep/drop mode for L2
victims is global and set by the leader-set counter. Between follower accesses the stream drives that
counter in phases (6-24 steps each):
  drop  : 29-87 fresh lines in leader sets per step (never reused: drop evidence)
  keep  : a chain in one leader set: load 29 NEW lines, then reload the previous step's 29, which the
          new ones just pushed into L3. Only the first L3 hit on a line after it came from DRAM is
          keep evidence (tl_firsthit.py), so the reloaded lines are never reused again
  mixed : 29 fresh + one chain step per step
  idle  : nothing
Each stream starts from a keep reset (8 untimed chain steps). Per follower access the dataset records
``drv_fresh`` (fresh leader loads since the previous access) and ``drv_hits`` (how many of the leader
reloads were measured L3 hits) as model inputs, and ``phase`` (0 idle, 1 drop, 2 keep, 3 mixed).
One run per stream (repeats 1): the mode also depends on background traffic, so it does not repeat.

    python -m cpl.data.tl_l3_stream_dataset record-adaptive --n 10000 --out tl_l3_adapt_raw

``record`` writes ``chunk_XXXXX.npz`` files (resumable: existing chunks are skipped) and
``record.json``. ``build`` writes ``samples.parquet`` (columns as hw_stream_dataset, plus
``set_index``, ``gset``, ``upper_counts``) and ``meta.json``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("cpl.tl_l3_stream_dataset")

SAFE = (0x400, 0xC00)       # pusher index flips that never share the target's L3 set
W = 12


def leader_sets() -> np.ndarray:
    s = np.arange(4096)
    return s[(((s >> 5) & 31) == (s & 31)) & ((s & 2) == 0)]


def split_of_stream(accesses, all_test: bool) -> str:
    if all_test:
        return "test"
    u = int(hashlib.sha1(",".join(map(str, accesses)).encode()).hexdigest()[:8], 16) / 16**8
    return "train" if u < 0.90 else ("val" if u < 0.95 else "test")


# ---------------------------------------------------------------------------------------------
def record(a) -> None:
    from cpl.data.l3_engine import L3Engine, set_of

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")
    lead = leader_sets()
    follow = np.setdiff1d(np.arange(4096), lead)
    nchunks = (a.n + a.chunk - 1) // a.chunk
    t0 = time.perf_counter()
    with L3Engine() as e:
        n_lines = e.npages * 8
        for c in range(nchunks):
            # draw everything for this chunk first, so a resumed run gives the same streams
            crng = np.random.default_rng([a.seed, c])
            f = out / f"chunk_{c:05d}.npz"
            if f.exists():
                continue
            m = min(a.chunk, a.n - c * a.chunk)
            streams, pools, Ts, gsets, prog, kinds = [], [], [], [], [], []
            for _ in range(m):
                T = int(crng.choice(lead if a.sets == "leader" else follow))
                gs = set_of(e.phys(T, np.arange(n_lines)))
                g0 = int(gs[int(crng.integers(n_lines))])
                cand = np.where(gs == g0)[0]
                p = int(crng.integers(a.pool_min, a.pool + 1))
                lines = [int(x) for x in crng.choice(cand, p, replace=False)]
                L = int(crng.integers(a.len_min, a.len_max + 1))
                acc = crng.integers(0, p, size=L)
                for _r in range(a.repeats):
                    prog += [("f", T, x) for x in lines]
                    for b in acc:
                        prog.append(("a", T, lines[int(b)]))
                        prog += [("l", T ^ int(crng.choice(SAFE)), int(i)) for i in crng.integers(n_lines, size=a.pushers)]
                streams.append(acc.astype(np.int8)); pools.append(p); Ts.append(T); gsets.append(g0)
            lat = e.ops(prog, npush=0).astype(np.uint16)
            # split the flat latency vector back into [stream][repeat][access]
            lats, k = [], 0
            for s in streams:
                L = len(s)
                lats.append(lat[k:k + a.repeats * L].reshape(a.repeats, L)); k += a.repeats * L
            assert k == len(lat)
            # flat storage: accesses [sum L], lat [repeats, sum L], lens [m]
            np.savez(f, accesses=np.concatenate(streams), lat=np.concatenate(lats, axis=1),
                     lens=np.array([len(x) for x in streams]), pool=np.array(pools),
                     set_index=np.array(Ts), gset=np.array(gsets))
            done = min((c + 1) * a.chunk, a.n)
            el = time.perf_counter() - t0
            log.info("chunk %d/%d (%d streams) %.0fs, hit rate %.3f", c + 1, nchunks, done, el,
                     float(np.mean(np.concatenate([x.ravel() for x in lats]) < a.thr)))


# ---------------------------------------------------------------------------------------------
def record_adaptive(a) -> None:
    from cpl.data.l3_engine import L3Engine, set_of

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(json.dumps(dict(vars(a), sets="follower", repeats=1), indent=2), encoding="utf-8")
    lead = leader_sets()
    follow = np.setdiff1d(np.arange(4096), lead)
    lead_l2 = np.unique(lead & 0x3FF)                           # 16 L2 sets hold all 64 leader indexes
    probs = np.array([float(x) for x in a.phase_probs.split(",")]); probs /= probs.sum()
    plen = [tuple(int(v) for v in x.split("-")) for x in a.phase_len.split(",")]      # per kind: lo-hi steps
    fresh_choices = [int(x) for x in a.drop_fresh.split(",")]
    nchunks = (a.n + a.chunk - 1) // a.chunk
    t0 = time.perf_counter()
    with L3Engine() as e:
        n_lines = e.npages * 8
        for c in range(nchunks):
            f = out / f"chunk_{c:05d}.npz"
            if f.exists():
                continue
            crng = np.random.default_rng([a.seed, c])
            # leader lines: 8 of the 16 leader L2 groups hold the warmed reload pool, the rest get fresh lines
            l2 = crng.permutation(lead_l2)
            pool_sets = lead[np.isin(lead & 0x3FF, l2[:8])]
            fresh_sets = lead[np.isin(lead & 0x3FF, l2[8:])]
            prog = []
            m = min(a.chunk, a.n - c * a.chunk)
            meta, layout = [], []          # per stream; layout: list of (kind, count) per follower step
            for _ in range(m):
                T = int(crng.choice(follow))
                gs = set_of(e.phys(T, np.arange(n_lines)))
                g0 = int(gs[int(crng.integers(n_lines))])
                p = int(crng.integers(a.pool_min, a.pool + 1))
                lines = [int(x) for x in crng.choice(np.where(gs == g0)[0], p, replace=False)]
                L = int(crng.integers(a.len_min, a.len_max + 1))
                acc = crng.integers(0, p, size=L)
                # keep reset: 8 untimed chain steps, then flush the follower pool
                sx = int(crng.choice(pool_sets)); prev = None
                for _r in range(a.reset_steps + 1 if a.reset_steps else 0):
                    new = [int(x) for x in crng.integers(n_lines, size=a.chain)]
                    prog += [("l", sx, x) for x in new]
                    if prev is not None:
                        prog += [("l", sx, x) for x in prev]
                    prev = new
                prog += [("f", T, x) for x in lines]
                chain = None                                    # (set, lines loaded last chain step)
                steps, phases, t = [], [], 0
                while t < L:
                    kind = int(crng.choice(4, p=probs))
                    nf = int(crng.choice(fresh_choices)) if kind == 1 else (29 if kind == 3 else 0)
                    if kind in (2, 3):
                        chain = (int(crng.choice(pool_sets)), None)
                    lo, hi = plen[kind]
                    for _s in range(int(crng.integers(lo, hi + 1))):
                        if t >= L:
                            break
                        k = 0
                        while k < nf:
                            sx = int(crng.choice(fresh_sets))
                            prog += [("l", sx, int(x)) for x in crng.integers(n_lines, size=min(29, nf - k))]
                            k += 29
                        nr = 0
                        if kind in (2, 3):
                            sx, prev = chain
                            new = [int(x) for x in crng.integers(n_lines, size=a.chain)]
                            prog += [("l", sx, x) for x in new]
                            if prev is not None:
                                prog += [("a", sx, x) for x in prev]; nr = len(prev)
                            chain = (sx, new)
                            nf_step = nf + a.chain
                        else:
                            nf_step = nf
                        prog.append(("a", T, lines[int(acc[t])]))
                        prog += [("l", T ^ int(crng.choice(SAFE)), int(i)) for i in crng.integers(n_lines, size=a.pushers)]
                        steps.append((nf_step, nr)); phases.append(kind); t += 1
                meta.append((acc.astype(np.int8), p, T, g0, steps, phases, e.phys(T, np.array(lines)).astype(np.uint64)))
            lat = e.ops(prog, npush=0).astype(np.uint16)
            # walk the timed ops in program order: per step nr reload timings, then 1 follower timing
            k = 0
            accs, fl, fresh, hits, phs, lens = [], [], [], [], [], []
            for acc, p, T, g0, steps, phases, _pa in meta:
                fo, fh = [], []
                for nf, nr in steps:
                    fh.append(int((lat[k:k + nr] < a.thr).sum())); k += nr
                    fo.append(int(lat[k])); k += 1
                accs.append(acc); fl.append(fo); fresh.append([nf for nf, _ in steps]); hits.append(fh)
                phs.append(phases); lens.append(len(acc))
            assert k == len(lat), (k, len(lat))
            np.savez(f, accesses=np.concatenate(accs), lat=np.concatenate(fl)[None, :].astype(np.uint16),
                     lens=np.array(lens), pool=np.array([x[1] for x in meta]),
                     set_index=np.array([x[2] for x in meta]), gset=np.array([x[3] for x in meta]),
                     drv_fresh=np.concatenate(fresh).astype(np.int16), drv_hits=np.concatenate(hits).astype(np.int16),
                     phase=np.concatenate(phs).astype(np.int8),
                     pool_pa=np.concatenate([x[6] for x in meta]))   # physical addresses of each stream's pool, to recheck the set later
            fl_all = np.concatenate(fl); ph_all = np.concatenate(phs)
            log.info("chunk %d/%d %.0fs: follower hit rate %.3f (keep phases %.3f, drop phases %.3f), leader reload hits %.3f",
                     c + 1, nchunks, time.perf_counter() - t0, float((fl_all < a.thr).mean()),
                     float((fl_all[ph_all == 2] < a.thr).mean()), float((fl_all[ph_all == 1] < a.thr).mean()),
                     float(np.concatenate(hits).sum() / max(1, sum(nr for x in meta for _, nr in x[4]))))
            # drv_fresh counts every new leader line (drop-phase fresh lines and new chain lines)


# ---------------------------------------------------------------------------------------------
def build(a) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = Path(a.raw); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rec = json.loads((raw / "record.json").read_text(encoding="utf-8"))
    acc, hit, upper, pools, Ts, gs = [], [], [], [], [], []
    extra = {"drv_fresh": [], "drv_hits": [], "phase": []}
    for f in sorted(raw.glob("chunk_*.npz")):
        d = np.load(f)
        cut = np.concatenate([[0], np.cumsum(d["lens"])])
        for j, (p, T, g) in enumerate(zip(d["pool"], d["set_index"], d["gset"])):
            s = d["accesses"][cut[j]:cut[j + 1]]
            l = d["lat"][:, cut[j]:cut[j + 1]].astype(np.int64)
            acc.append(np.asarray(s, dtype=np.int8)); hit.append((l < a.thr).sum(0).astype(np.int16))
            upper.append((l < a.upper).sum(0).astype(np.int16))
            pools.append(int(p)); Ts.append(int(T)); gs.append(int(g))
            for c_ in extra:
                if c_ in d.files:
                    extra[c_].append(d[c_][cut[j]:cut[j + 1]])
    n, R = len(acc), int(rec["repeats"])
    lens = np.array([len(s) for s in acc], dtype=np.int32)
    offs = pa.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))

    def lst(parts, dtype, pat):
        return pa.ListArray.from_arrays(offs, pa.array(np.concatenate(parts).astype(dtype), type=pat))

    splits = [split_of_stream(s.tolist(), a.all_test) for s in acc]
    target = a.target or out.name
    p_hit = [h.astype(np.float32) / R for h in hit]
    cols = {
        "stream_id": pa.array([f"{target}_{i:08d}" for i in range(n)], pa.string()),
        "source": pa.array(["hw"] * n, pa.string()),
        "W": pa.array(np.full(n, W, np.int8)),
        "pool": pa.array(np.array(pools, np.int16)),
        "pattern": pa.array(["uniform"] * n, pa.string()),
        "accesses": lst(acc, np.int8, pa.int8()),
        "hit_counts": lst(hit, np.int16, pa.int16()),
        "upper_counts": lst(upper, np.int16, pa.int16()),
        "p_hit": lst(p_hit, np.float32, pa.float32()),
        "hist_len": pa.array(lens),
        "n_repeats": pa.array(np.full(n, R, np.int16)),
        "set_index": pa.array(np.array(Ts, np.int16)),
        "gset": pa.array(np.array(gs, np.int32)),
        "split": pa.array(splits, pa.string()),
    }
    for c_, typ in (("drv_fresh", (np.int16, pa.int16())), ("drv_hits", (np.int16, pa.int16())), ("phase", (np.int8, pa.int8()))):
        if len(extra[c_]) == n:
            cols[c_] = lst(extra[c_], *typ)
    pq.write_table(pa.table(cols), out / "samples.parquet")
    ph = np.concatenate(p_hit)
    sp = np.array(splits)
    import cpl
    meta = {
        "generator": "cpl.data.tl_l3_stream_dataset", "code_version": cpl.__version__,
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "hw", "machine": "Tiger Lake i7-1185G7 L3 (clocks pinned, prefetchers off)",
        "W": W, "pool": rec["pool"], "pool_min": rec["pool_min"], "repeats": R,
        "len_range": [rec["len_min"], rec["len_max"]], "sets": rec["sets"], "pushers": rec["pushers"],
        "seed": rec["seed"], "all_test": a.all_test, "target": target, "n": n, "thr": a.thr,
        "splits": {s: int((sp == s).sum()) for s in ("train", "val", "test") if (sp == s).any()},
        "overall_hit_rate": round(float(ph.mean()), 4),
        "mean_access_consistency": round(float((np.abs(ph - (ph > 0.5)) < 0.25).mean()), 4),
        "upper_rate": round(float(np.concatenate(upper).sum() / (R * lens.sum())), 4),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("wrote %s: %d streams, %d accesses, hit rate %.3f, consistency %.3f", out, n, int(lens.sum()),
             meta["overall_hit_rate"], meta["mean_access_consistency"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--n", type=int, default=20000)
    r.add_argument("--pool", type=int, default=24)
    r.add_argument("--pool-min", type=int, default=12)
    r.add_argument("--len-min", type=int, default=32)
    r.add_argument("--len-max", type=int, default=96)
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--pushers", type=int, default=28)
    r.add_argument("--sets", choices=("leader", "follower"), default="leader")
    r.add_argument("--chunk", type=int, default=50)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--thr", type=int, default=160)
    r.add_argument("--out", required=True)
    ra = sub.add_parser("record-adaptive")
    ra.add_argument("--n", type=int, default=10000)
    ra.add_argument("--pool", type=int, default=24)
    ra.add_argument("--pool-min", type=int, default=12)
    ra.add_argument("--len-min", type=int, default=48)
    ra.add_argument("--len-max", type=int, default=96)
    ra.add_argument("--pushers", type=int, default=28)
    ra.add_argument("--chunk", type=int, default=50)
    ra.add_argument("--seed", type=int, default=0)
    ra.add_argument("--thr", type=int, default=160)
    ra.add_argument("--phase-probs", default="0.25,0.35,0.25,0.15", help="idle,drop,keep,mixed")
    ra.add_argument("--reset-steps", type=int, default=8, help="untimed chain steps at stream start (0: none)")
    ra.add_argument("--chain", type=int, default=29, help="new leader lines per keep chain step")
    ra.add_argument("--phase-len", default="6-24,6-24,6-24,6-24", help="steps per phase, idle,drop,keep,mixed")
    ra.add_argument("--drop-fresh", default="29,58,87", help="fresh leader lines per drop step (choices)")
    ra.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--target", default=None)
    b.add_argument("--thr", type=int, default=160)
    b.add_argument("--upper", type=int, default=92, help="below this: read at L1/L2 speed")
    b.add_argument("--all-test", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    {"record": record, "record-adaptive": record_adaptive, "build": build}[a.cmd](a)


if __name__ == "__main__":
    main()
