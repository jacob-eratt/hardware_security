"""Measure WHICH line each L2 miss evicted, by replay + probe (no policy assumed).

Hit/miss alone proves the victim of only a minority of evictions in streams with more than
W+1 lines (cache-policy-learning/scripts/provable_victims.py: alternative histories with the
identical hit/miss record exist). This driver measures the missing victims directly:

  1. Measure each random stream once (three tiers, sync reset): L1 / L2 / DRAM per access.
     The L2 sees the L1 misses; on them, L2 = hit, DRAM = miss.
  2. Walk the L2 sub-stream with exact contents (fill-order way naming, as the model). At
     every miss in a full set, deduce from the labels which resident lines could be the
     victim (the trainer's rule: next access a hit -> must stay; next access a miss -> must
     be gone by then, deadlines feasible). One possibility = proven, no measurement.
  3. Otherwise PROBE: a new stream = the original stream up to and including that access,
     then "D" (drain L1: same L1 set, other L2 sets, so the probes reach the L2), then the
     possible victims one by one. Hits do not change which lines are cached, so they are
     L2 hits until the evicted line, which comes from DRAM. The first DRAM probe is the
     victim; later probes are ignored (that miss evicted something else).
  4. Streams advance in rounds; every round measures one probe per open stream.

Checks, all from the measurements themselves:
  - every probe replays the prefix; its tiers must equal the first measurement (determinism);
  - probes before the victim must come from L2 (an L1 answer would mean the drain failed);
  - exactly one possible victim must come from DRAM first;
  - --validate-pools P: streams with P lines probe EVERY eviction, also the proven ones
    (with W+1 lines all are proven), and probe and proof must agree.

Output samples.parquet: per stream the L2 sub-stream (accesses, p_hit 0/1), filled_way (the
way each access used: hit way, filled way), how each eviction was settled (method: 0 no
eviction, 1 proven, 2 probed), and the full stream with its tiers. With filled_way the
trainer can supervise every eviction (cpl.train_hindsight --victim-labels).

    sudo -n ~/hwvenv/bin/python -c "import sys,runpy; sys.path.insert(0,'src'); \
        sys.argv=['probe_victims']+sys.argv[1:]; runpy.run_module('cpl.data.probe_victims', run_name='__main__')" \
        --config configs/hw_celeron_tiers_sync.yaml --pools 17 24 32 --n-per-pool 30 --out data/processed/probe_pilot

Training sets: --n-streams N draws each stream's line count from --pools; --families uniform loop
hotcold mixes policy-agnostic generators; --split train names the split.

Robustness (no answer key needed): each stream is measured --base-measurements times and dropped
if they disagree; a probe is accepted only from a CLEAN replay (prefix reproduced, every probe
up to the victim consistent, none from L1), otherwise it is repeated, up to --retries times, then
the stream is dropped. Per-stream check counts are stored (chk_* columns). --recheck DIR
re-measures an existing dataset's streams and records which ones reproduce.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cpl.data.generate import load_config
from cpl.data.hw_measure import ensure_engine
from cpl.data.hw_stream_dataset import run_engine_stream

log = logging.getLogger("cpl.probe_victims")
FAR = 1 << 30
L1, L2, DRAM = 0, 1, 2


def tier_of(tok: str, R: int):
    """(tier, share of repeats) of one engine token "nL1,nHit"; None for a marker."""
    if tok in ("D", "F", "X"):
        return None
    a, h = map(int, tok.split(","))
    c = (a, h - a, R - h)
    k = int(np.argmax(c))
    return k, c[k] / R


class Deduce:
    """Possible victims from the hit/miss labels of one L2 sub-stream (labels only)."""

    def __init__(self, a: list[int], lab: np.ndarray):
        self.L, self.lab = len(a), lab
        self.nxt = [FAR] * self.L
        seen: dict[int, int] = {}
        for t in range(self.L - 1, -1, -1):
            self.nxt[t] = seen.get(a[t], FAR); seen[a[t]] = t
        self.cm = np.cumsum(~lab)                                  # misses during [0, t]

    def allowed(self, t: int, lines: list, last: dict) -> list[int]:
        free, must = [], []
        for w, x in enumerate(lines):
            d = self.nxt[last[x]]
            if d >= self.L:
                free.append(w)
            elif not self.lab[d]:
                must.append((d, w))
        must.sort()

        def between(d):
            return int(self.cm[d - 1] - self.cm[t]) if d - 1 > t else 0

        def feasible(ms):
            return all(k + 1 <= between(d) for k, (d, _) in enumerate(ms))

        if feasible(must):
            return free + [w for _, w in must]
        return [w for j, (_, w) in enumerate(must) if feasible(must[:j] + must[j + 1:])]


class Stream:
    def __init__(self, sid: int, pool: int, full: list[int], tiers: list, W: int, force: bool,
                 raw: list[str] | None = None, family: str = "uniform", retries: int = 3):
        self.sid, self.pool, self.full, self.tiers, self.force = sid, pool, full, tiers, force
        self.raw, self.family = raw, family                         # raw base tokens: fast exact check
        self.retries, self.tries = retries, 0
        self.idx = [i for i, x in enumerate(tiers) if x[0] != L1]  # L2 sub-stream positions
        self.a = [full[i] for i in self.idx]
        self.lab = np.array([tiers[i][0] == L2 for i in self.idx])
        self.de = Deduce(self.a, self.lab)
        self.lines: list = [None] * W
        self.last: dict = {}
        self.p = 0
        self.way = [-1] * len(self.a)
        self.method = [0] * len(self.a)
        self.status = "active"
        self.pending: list[int] | None = None
        self.proof_pick: int | None = None
        self.checks = {"prefix_compared": 0, "prefix_mismatch": 0, "probe_from_l1": 0,
                       "probe_low_consistency": 0, "validated": 0, "validated_agree": 0,
                       "retried": 0, "victim_not_found": 0}

    def apply(self, w: int, method: int):
        t = self.p; b = self.a[t]
        self.lines[w] = b; self.way[t] = w; self.last[b] = t; self.method[t] = method; self.p += 1

    def advance(self) -> list[int] | None:
        """Move to the next eviction that needs a probe; returns its possible victim ways."""
        while self.p < len(self.a):
            t = self.p; b = self.a[t]
            if self.lab[t]:
                if b not in self.lines:
                    self.status = "label_hit_not_resident"; return None
                self.way[t] = self.lines.index(b); self.last[b] = t; self.p += 1; continue
            if b in self.lines:
                self.status = "label_miss_resident"; return None
            if None in self.lines:
                w = self.lines.index(None)
                self.lines[w] = b; self.way[t] = w; self.last[b] = t; self.p += 1; continue
            al = self.de.allowed(t, self.lines, self.last)
            if not al:
                self.status = "no_possible_victim"; return None
            if len(al) == 1 and not self.force:
                self.apply(al[0], 1); continue
            self.proof_pick = al[0] if len(al) == 1 else None
            return al
        self.status = "done"
        return None

    def probe_stream(self) -> list[int]:
        tau = self.idx[self.p]
        return self.full[: tau + 1] + [-1] + [self.lines[w] for w in self.pending]

    def take(self, row: list[str], R: int):
        tau = self.idx[self.p]
        # Determinism of the replay, checked on EVERY replayed access. A token identical to the
        # first measurement's token has the same tier, so only differing tokens are parsed.
        self.checks["prefix_compared"] += tau + 1
        mm = 0
        if self.raw is None or row[: tau + 1] != self.raw[: tau + 1]:
            for i in range(tau + 1):
                if self.raw is not None and row[i] == self.raw[i]:
                    continue
                mm += int(tier_of(row[i], R)[0] != self.tiers[i][0])
        self.checks["prefix_mismatch"] += mm
        if row[tau + 1] != "D":
            raise RuntimeError(f"stream {self.sid}: expected the drain marker at {tau + 1}, got {row[tau + 1]}")
        got = None; low = l1 = 0
        for j, w in enumerate(self.pending):
            k, share = tier_of(row[tau + 2 + j], R)
            low += int(share < 0.75)
            if k == DRAM:
                got = j; break
            if k == L1:
                l1 += 1
        self.checks["probe_low_consistency"] += low; self.checks["probe_from_l1"] += l1
        self.checks["victim_not_found"] += int(got is None)
        # Accept a probe only from a CLEAN replay: the prefix reproduced the first measurement,
        # every probe up to the victim was consistent over the repeats and none came from L1.
        # Otherwise keep the eviction pending (probed again next round), and drop the stream
        # after `retries` failed attempts. No answer is ever taken from a disturbed replay.
        if mm or low or l1 or got is None:
            self.tries += 1; self.checks["retried"] += 1
            if self.tries > self.retries:
                self.status = "replay_unreliable"; self.pending = None
            return
        self.tries = 0
        w = self.pending[got]
        if self.proof_pick is not None:
            self.checks["validated"] += 1; self.checks["validated_agree"] += int(w == self.proof_pick)
        self.pending = None; self.proof_pick = None
        self.apply(w, 2)


def gen_stream(rng, k: int, L: int, family: str) -> list[int]:
    """A random stream over k lines (ids 0..k-1). Policy-agnostic families (the same generators as
    cache-policy-learning/scripts/make_sim_qlru.py): uniform; loop = cycle a random order with
    random jumps; hotcold = a random hot subset gets most accesses."""
    if family == "uniform":
        s = rng.integers(0, k, L)
    elif family == "loop":
        order = rng.permutation(k); p = rng.uniform(0.0, 0.3)
        s = np.empty(L, np.int64); j = 0
        for t in range(L):
            j = int(rng.integers(0, k)) if rng.random() < p else (j + 1) % k
            s[t] = order[j]
    elif family == "hotcold":
        h = int(rng.integers(2, k - 1)); ph = rng.uniform(0.5, 0.9)
        hot = rng.random(L) < ph
        s = np.where(hot, rng.integers(0, h, L), rng.integers(h, k, L))
        s = rng.permutation(k)[s]                                  # hot lines are not always ids 0..h-1
    else:
        raise ValueError(family)
    return [int(x) for x in s]


def measure(exe, cfg, pool: int, streams: list[list[int]], tmp: Path, tag: str) -> list[list[str]]:
    hist, res = tmp / f"{tag}_in.txt", tmp / f"{tag}_out.txt"
    hist.write_text(f"{len(streams)}\n" + "\n".join(f"{len(s)} " + " ".join(map(str, s)) for s in streams) + "\n",
                    encoding="utf-8")
    run_engine_stream(exe, cfg, pool, hist, res, tiers=True)
    rows = [ln.split() for ln in res.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != len(streams):
        raise RuntimeError(f"engine returned {len(rows)} rows for {len(streams)} streams")
    return rows


class HwEngine:
    """The hardware measurement engine (cacheprobe), one fixed set and pool per run."""

    def __init__(self, exe, cfg, pool: int, tmp: Path):
        self.exe, self.cfg, self.pool, self.tmp = exe, cfg, pool, tmp

    def measure(self, streams: list[list[int]], tag: str) -> list[list[str]]:
        return measure(self.exe, self.cfg, self.pool, streams, self.tmp, tag)

    def meta(self) -> dict:
        return {"engine": "hardware"}


def recheck(a):
    """Re-measure the full streams of an existing probe dataset (no probes) and compare with the
    tiers it stored. A stream whose stored first measurement does not reproduce cannot be trusted
    (its probes were checked against that measurement). Writes DIR/recheck.parquet + recheck.json."""
    import pandas as pd
    d = Path(a.recheck)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(d / "samples.parquet", columns=["stream_id", "full_accesses", "full_tier"])
    cfg = load_config(a.config)
    cfg = {**cfg, "hw": {**cfg["hw"], "repeats": meta["repeats"], "set": meta["set"], "verbose": False}}
    R = int(meta["repeats"]); pool = max(meta["pools"])
    tmp = d / "_tmp"; tmp.mkdir(exist_ok=True)
    exe = ensure_engine()
    full = [np.asarray(x).tolist() for x in df.full_accesses]
    t0 = time.perf_counter()
    runs = [measure(exe, cfg, pool, full, tmp, f"recheck{m}") for m in range(a.base_measurements)]
    n_diff = np.zeros(len(df), np.int32); n_low = np.zeros(len(df), np.int32)
    for i, stored in enumerate(df.full_tier):
        stored = np.asarray(stored)
        for rows in runs:
            t = [tier_of(x, R) for x in rows[i][: len(stored)]]
            n_diff[i] = max(n_diff[i], int(sum(k != s for (k, _), s in zip(t, stored))))
            n_low[i] += sum(sh < 0.75 for _, sh in t)
    pq.write_table(pa.table({"stream_id": pa.array(df.stream_id.tolist(), pa.string()),
                             "recheck_tier_diff": pa.array(n_diff), "recheck_low_consistency": pa.array(n_low)}),
                   d / "recheck.parquet")
    res = {"measurements": a.base_measurements, "streams": len(df),
           "streams_reproduced": int((n_diff == 0).sum()), "streams_not_reproduced": int((n_diff > 0).sum()),
           "accesses_differing": int(n_diff.sum()), "low_consistency_tokens": int(n_low.sum()),
           "seconds": round(time.perf_counter() - t0, 1)}
    (d / "recheck.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log.info("recheck %s: %s", d, json.dumps(res))


def build_parser(description: str = __doc__, config_required: bool = True) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=config_required)
    ap.add_argument("--pools", type=int, nargs="+", default=[17, 24, 32], help="lines per stream")
    ap.add_argument("--n-per-pool", type=int, default=30)
    ap.add_argument("--n-streams", type=int, default=None,
                    help="instead of --n-per-pool: this many streams, each with a line count drawn "
                         "uniformly from --pools")
    ap.add_argument("--families", nargs="+", default=["uniform"], choices=["uniform", "loop", "hotcold"],
                    help="stream generators, one drawn uniformly per stream")
    ap.add_argument("--split", default="val", help="split name written to every stream")
    ap.add_argument("--len-min", type=int, default=400)
    ap.add_argument("--len-max", type=int, default=800)
    ap.add_argument("--validate-pools", type=int, nargs="*", default=[17],
                    help="streams with these line counts probe every eviction (probe must equal proof)")
    ap.add_argument("--repeats", type=int, default=16)
    ap.add_argument("--set", type=int, default=32, help="L2 set (fixed, so every engine call uses the same set)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-rounds", type=int, default=100000)
    ap.add_argument("--retries", type=int, default=3,
                    help="re-probe an eviction whose replay was not clean up to this many times, then drop the stream")
    ap.add_argument("--base-measurements", type=int, default=2,
                    help="measure each stream this many times before probing; drop streams whose tiers differ")
    ap.add_argument("--truncate-min", type=int, default=0,
                    help="instead of dropping a stream with an unrepeatable label or a failed replay, keep it up "
                         "to that point if at least this many accesses remain (0 = drop, the Celeron rule)")
    ap.add_argument("--recheck", default=None,
                    help="no probing: re-measure the full streams of an existing probe dataset DIR "
                         "--base-measurements times and write DIR/recheck.parquet (per stream: tiers reproduced?)")
    ap.add_argument("--out", default=None)
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("cpl.hw_stream_dataset").setLevel(logging.WARNING)
    if a.recheck:
        return recheck(a)
    if not a.out:
        ap.error("--out is required")
    t0 = time.perf_counter()
    cfg = load_config(a.config)
    cfg = {**cfg, "hw": {**cfg["hw"], "repeats": a.repeats, "set": a.set, "verbose": False}}
    W, R = int(cfg["W"]), a.repeats
    pool = max(a.pools)
    out = Path(a.out); tmp = out / "_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    run(a, HwEngine(ensure_engine(), cfg, pool, tmp), W, R, out, t0)


def run(a, engine, W: int, R: int, out: Path, t0: float) -> dict:
    """Generate the streams, measure them, probe the victims and write the dataset, with any
    engine that has ``measure(streams, tag) -> token rows`` (HwEngine; SimEngine in
    cpl.data.sim_probe_victims) and ``meta()``; optional ``extra_columns(streams)`` and
    ``decorate(rng, stream)`` (adds tokens the engine reports as L1, e.g. leader events)."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    full, pools, fams = [], [], []
    ks = ([int(rng.choice(a.pools)) for _ in range(a.n_streams)] if a.n_streams is not None
          else [k for k in a.pools for _ in range(a.n_per_pool)])
    for k in ks:
        L = int(rng.integers(a.len_min, a.len_max + 1))
        fam = str(rng.choice(a.families)) if len(a.families) > 1 else a.families[0]
        st = gen_stream(rng, k, L, fam)
        if hasattr(engine, "decorate"):                          # e.g. leader events (cpl.data.sim_adaptive_probe)
            st = engine.decorate(rng, st)
        full.append(st); pools.append(k); fams.append(fam)

    te = time.perf_counter()
    rows = engine.measure(full, "base")
    again = [engine.measure(full, f"base{m}") for m in range(1, a.base_measurements)]
    engine_s = time.perf_counter() - te
    streams, dropped, unrepro = [], 0, 0
    trunc = getattr(a, "truncate_min", 0)                           # 0: Celeron rule, drop whole streams
    for i, (s, r) in enumerate(zip(full, rows)):
        tiers = [tier_of(tok, R) for tok in r[: len(s)]]
        if trunc:
            # keep the stream up to its first label that is not repeatable or that another
            # measurement contradicts (hardware whose repeats drift apart late in a stream)
            bad = [j for j, t in enumerate(tiers) if t[1] < 0.75]
            bad += [j for rows2 in again for j, (x, t) in enumerate(zip(rows2[i][: len(s)], tiers))
                    if tier_of(x, R)[0] != t[0]]
            cut = min(bad) if bad else len(s)
            if cut < trunc:
                dropped += 1; continue
            s, tiers, r = s[:cut], tiers[:cut], r[:cut]; full[i] = s
        elif min(x[1] for x in tiers) < 0.75:
            dropped += 1; continue                                  # a label the hardware did not repeat
        elif any(tier_of(x, R)[0] != t[0] for rows2 in again for x, t in zip(rows2[i][: len(s)], tiers)):
            unrepro += 1; continue                                  # a separate measurement disagrees
        streams.append(Stream(i, pools[i], s, tiers, W, pools[i] in a.validate_pools,
                              raw=r[: len(s)], family=fams[i], retries=a.retries))
    log.info("base: %d streams measured %d times, %d dropped (a label not repeatable), %d dropped "
             "(measurements disagree)", len(full), a.base_measurements, dropped, unrepro)

    rounds = 0; probe_acc = 0
    while rounds < a.max_rounds:
        req = []
        for s in streams:
            if s.status != "active":
                continue
            if s.pending is None:
                s.pending = s.advance()
                if s.pending is None:
                    continue
            req.append(s)
        if not req:
            break
        te = time.perf_counter()
        ps = [s.probe_stream() for s in req]; probe_acc += sum(map(len, ps))
        rows = engine.measure(ps, "probe")
        engine_s += time.perf_counter() - te
        for s, r in zip(req, rows):
            s.take(r, R)
        rounds += 1
        if rounds % 10 == 0:
            done = sum(s.status != "active" for s in streams)
            log.info("round %d: %d probes this round, %d/%d streams finished, engine %.0fs",
                     rounds, len(req), done, len(streams), engine_s)

    if trunc:                                                       # keep the settled prefix of failed streams
        for s in streams:
            if s.status not in ("done", "active") and s.p >= 1 and s.idx[s.p - 1] + 1 >= trunc:
                p = s.p; tau = s.idx[p - 1]
                s.full, s.tiers = s.full[:tau + 1], s.tiers[:tau + 1]
                s.a, s.lab, s.way, s.method = s.a[:p], s.lab[:p], s.way[:p], s.method[:p]
                s.status = "done_truncated"
    tot = {k: sum(s.checks[k] for s in streams) for k in streams[0].checks}
    status = {}
    for s in streams:
        status[s.status] = status.get(s.status, 0) + 1
    ok = [s for s in streams if s.status in ("done", "done_truncated")]
    ev = [(s.pool, m) for s in ok for m in s.method if m]
    by_pool = {}
    for k in a.pools:
        ms = [m for p, m in ev if p == k]
        by_pool[str(k)] = {"evictions": len(ms), "proven": ms.count(1), "probed": ms.count(2)}

    def lst(vals, typ):
        lens = [len(v) for v in vals]
        offs = pa.array(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))
        flat = np.concatenate([np.asarray(v) for v in vals]) if vals else np.zeros(0)
        return pa.ListArray.from_arrays(offs, pa.array(flat.astype(typ[0]), type=typ[1]))

    cols = {
        "stream_id": pa.array([f"probe_{a.seed}_{s.sid:06d}" for s in ok], pa.string()),
        "pool": pa.array(np.array([s.pool for s in ok], np.int16)),
        "family": pa.array([s.family for s in ok], pa.string()),
        "accesses": lst([s.a for s in ok], (np.int8, pa.int8())),
        "p_hit": lst([s.lab.astype(np.float32) for s in ok], (np.float32, pa.float32())),
        "filled_way": lst([s.way for s in ok], (np.int8, pa.int8())),
        "method": lst([s.method for s in ok], (np.int8, pa.int8())),
        "full_accesses": lst([s.full for s in ok], (np.int8, pa.int8())),
        "full_tier": lst([[x[0] for x in s.tiers] for s in ok], (np.int8, pa.int8())),
        "split": pa.array([a.split] * len(ok), pa.string()),
    }
    for k in ("prefix_mismatch", "probe_low_consistency", "probe_from_l1", "retried", "validated", "validated_agree"):
        cols[f"chk_{k}"] = pa.array(np.array([s.checks[k] for s in ok], np.int32))   # per stream
    if hasattr(engine, "extra_columns"):
        cols.update(engine.extra_columns(ok, lst))
    pq.write_table(pa.table(cols), out / "samples.parquet")
    meta = {"generator": "cpl.data.probe_victims", "W": W, "repeats": R, "set": a.set, "pools": a.pools,
            "n_per_pool": a.n_per_pool, "n_streams": a.n_streams, "families": a.families, "split": a.split,
            "len_range": [a.len_min, a.len_max], "seed": a.seed,
            "validate_pools": a.validate_pools, "streams": len(full), "dropped_base": dropped,
            "base_measurements": a.base_measurements, "dropped_base_unreproducible": unrepro,
            "retries": a.retries, "accept_rule": "probes taken only from clean replays",
            "truncate_min": trunc,
            "status": status, "rounds": rounds, "evictions_by_pool": by_pool, "checks": tot,
            "base_accesses": sum(map(len, full)), "probe_accesses": probe_acc, "engine_seconds": round(engine_s, 1),
            "seconds": round(time.perf_counter() - t0, 1), **engine.meta()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("done: %s", json.dumps(meta))
    return meta


if __name__ == "__main__":
    main()
