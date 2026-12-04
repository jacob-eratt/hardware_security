"""Measure per-access hit/miss streams on real hardware -> a black-box cache dataset.

The task: given a sequence of accesses that all map to one cache set, predict
whether each access hits (served by this core's L1/L2) or misses (goes to DRAM).
We measure the ground-truth hit/miss vector on the Celeron by timing every access
(fast = hit, slow = miss), repeated R times to get a per-access hit probability.
No policy is assumed or simulated -- the goal is a model that reproduces the real
cache's hit/miss behavior, judged purely by predictive accuracy on held-out data.

    # training/val/test (hash-split) set:
    python -m cpl.data.hw_stream_dataset --config configs/hw_l2_celeron.yaml \
        --pool 24 --n 20000 --out data/processed/hw_l2_celeron_stream
    # a fresh, independent test set (different seed):
    python -m cpl.data.hw_stream_dataset --config configs/hw_l2_celeron.yaml \
        --pool 24 --n 4000 --seed 777 --all-test --out data/processed/hw_l2_celeron_stream_test

Output ``samples.parquet`` columns: ``accesses`` (block ids into the congruent
pool), ``p_hit`` (measured hit probability per access), ``hit_counts``, ``n_repeats``,
``hist_len``, ``split``.

Three tiers (``--tiers``, or ``hw.tiers: true``): every access is also labelled by
WHICH level served it, from its latency, with the L1|L2 and L2|DRAM cut-offs
calibrated on this run (engine ``--tiers``). Extra columns: ``l1_counts`` and
``p_l1``, ``p_l2``, ``p_dram`` (fractions of the R repeats; they sum to 1), so an
L1 model can be trained on every access and an L2 model on the L1 misses.
``--pool-min`` gives each stream its own pool size in [pool-min, pool]: small
pools exercise L1, large ones L2. ``--dump-times`` keeps every raw timing, to
check the cut-offs against the latencies seen inside real streams.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import cpl
from cpl.data.generate import _code_hash, load_config
from cpl.data.hw_measure import ensure_engine

log = logging.getLogger("cpl.hw_stream_dataset")


def gen_streams(n: int, pool: int, len_range: tuple[int, int],
                rng: np.random.Generator, pool_min: int | None = None) -> tuple[list[list[int]], list[int]]:
    """Uniform random streams. Each stream draws its own pool size in
    [pool_min, pool] (default: always ``pool``) and uses block ids below it."""
    lo, hi = len_range
    out, pools = [], []
    for _ in range(n):
        L = int(rng.integers(lo, hi + 1))
        # no extra draw without pool_min, so old seeds still give the same streams
        p = pool if pool_min is None else int(rng.integers(pool_min, pool + 1))
        out.append(rng.integers(0, p, size=L).tolist())
        pools.append(p)
    return out, pools


PATTERNS = ("loop", "hotcold", "scan", "uniform_big")


def gen_pattern_streams(n: int, pool: int, len_range: tuple[int, int],
                        rng: np.random.Generator) -> tuple[list[list[int]], list[int], list[str]]:
    """Structured streams for generalization tests (the training streams are uniform over
    8-24 lines). Kinds cycle loop, hotcold, scan, uniform_big:
      loop         cycle over k lines (k in 8..pool); each step is replaced by a random one
                   of the k lines with probability 0.1
      hotcold      h hot lines (2..8) get 80 % of the accesses, c cold lines (8..pool-h) the rest
      scan         sequential runs of 4..16 cold lines (each run continues where the last one
                   ended), each followed by 1..4 accesses to h hot lines (2..6)
      uniform_big  uniform over p lines, p in [25, pool]: more lines than any training stream
    Line ids are < pool; the returned 'pool' is the number of ids the stream can use."""
    if pool < 26:
        raise ValueError("pattern streams need --pool >= 26")
    lo, hi = len_range
    out, pools, kinds = [], [], []
    for i in range(n):
        kind = PATTERNS[i % len(PATTERNS)]
        L = int(rng.integers(lo, hi + 1))
        if kind == "loop":
            k = int(rng.integers(8, pool + 1))
            s = [int(rng.integers(0, k)) if rng.random() < 0.1 else t % k for t in range(L)]
            p = k
        elif kind == "hotcold":
            h = int(rng.integers(2, 9))
            c = int(rng.integers(8, pool - h + 1))
            s = [int(rng.integers(0, h)) if rng.random() < 0.8 else h + int(rng.integers(0, c)) for _ in range(L)]
            p = h + c
        elif kind == "scan":
            h = int(rng.integers(2, 7))
            c = pool - h
            s, pos = [], 0
            while len(s) < L:
                run = int(rng.integers(4, 17))
                s += [h + (pos + j) % c for j in range(run)]
                pos = (pos + run) % c
                s += [int(rng.integers(0, h)) for _ in range(int(rng.integers(1, 5)))]
            s, p = s[:L], pool
        else:
            p = int(rng.integers(25, pool + 1))
            s = rng.integers(0, p, size=L).tolist()
        out.append(s); pools.append(p); kinds.append(kind)
    return out, pools, kinds


def machine_state(core: int) -> dict[str, Any]:
    """Best-effort record of the measurement conditions (spec 7.1): CPU, online
    cores, governor, huge pages and the prefetcher-control MSR 0x1A4 (readable
    only as root with the msr module loaded). Missing items are reported as None."""
    def read(path: str) -> str | None:
        try:
            return Path(path).read_text(encoding="utf-8").strip()
        except OSError:
            return None

    model = None
    for ln in (read("/proc/cpuinfo") or "").splitlines():
        if ln.startswith("model name"):
            model = ln.split(":", 1)[1].strip()
            break
    msr = None
    try:
        with open(f"/dev/cpu/{core}/msr", "rb") as f:
            f.seek(0x1A4)
            msr = hex(int.from_bytes(f.read(8), "little"))
    except OSError:
        pass
    import platform
    return {
        "cpu_model": model, "kernel": platform.release(), "core": core,
        "online_cpus": read("/sys/devices/system/cpu/online"),
        "governor": read(f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_governor"),
        "hugepages_2M": read("/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages"),
        "prefetch_msr_0x1a4": msr,
    }


def split_of_stream(accesses: list[int], all_test: bool) -> str:
    if all_test:
        return "test"
    u = int(hashlib.sha1(",".join(map(str, accesses)).encode()).hexdigest()[:8], 16) / 16**8
    return "train" if u < 0.90 else ("val" if u < 0.95 else "test")


def run_engine_stream(exe: Path, cfg: dict[str, Any], pool: int, hist_file: Path, res_file: Path,
                      tiers: bool = False, dump_file: Path | None = None) -> list[str]:
    """Run the engine; returns its setup/calibration log lines (also echoed)."""
    hw = cfg["hw"]
    cmd = [
        str(exe), "--stream",
        "--core", str(hw.get("core", 0)),
        "--ways", str(cfg["W"]),
        "--pool", str(pool),
        "--repeats", str(hw.get("repeats", 16)),
        "--buf-mb", str(hw.get("buf_mb", 256)),
        "--in", str(hist_file), "--out", str(res_file),
    ]
    if hw.get("threshold"):
        cmd += ["--threshold", str(int(hw["threshold"]))]
    if hw.get("min_detect") is not None:
        cmd += ["--min-detect", str(float(hw["min_detect"]))]
    if hw.get("force"):
        cmd += ["--force"]
    if hw.get("l1_fill"):
        cmd += ["--l1-fill", str(int(hw["l1_fill"]))]
    if hw.get("l1_ways"):          # for the engine's capacity self-test (default: sysfs)
        cmd += ["--l1-ways", str(int(hw["l1_ways"]))]
    if hw.get("no_jit"):           # old C measurement loop, for comparisons only
        cmd += ["--no-jit"]
    if hw.get("reset"):            # "l1" (default), "flush", "fill" or "sync": per-repeat reset of the sets
        cmd += ["--reset", str(hw["reset"])]
    if hw.get("set") is not None:  # measure L2 set S (pool by address arithmetic, huge pages)
        cmd += ["--set", str(int(hw["set"]))]
    if hw.get("precond"):          # conditioning traffic in OTHER L2 sets before every repeat
        cmd += ["--precond-cycle", str(hw["precond"])]   # (one condition => one line per stream)
    if tiers:
        cmd += ["--tiers"]
        if hw.get("l1_threshold"):
            cmd += ["--l1-thr", str(int(hw["l1_threshold"]))]
    if dump_file is not None:
        cmd += ["--dump-times", str(dump_file)]
    log.info("engine: %s", " ".join(cmd))
    kept = []
    with subprocess.Popen(cmd, stderr=subprocess.PIPE, text=True) as proc:
        assert proc.stderr is not None
        for ln in proc.stderr:
            ln = ln.rstrip()
            log.info("%s", ln)
            if ln.startswith(("[calib", "[evset]", "[mem]", "[warn]", "[jit]", "[selftest]", "[precond]")):
                kept.append(ln)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return kept


def build(cfg: dict[str, Any], pool: int, n: int, len_range: tuple[int, int],
          out_dir: Path, seed: int | None = None, all_test: bool = False,
          tiers: bool = False, pool_min: int | None = None, dump_times: bool = False,
          pattern: str = "uniform", target_set: int | None = None) -> dict:
    t0 = time.perf_counter()
    if target_set is not None:
        cfg = {**cfg, "hw": {**cfg["hw"], "set": int(target_set)}}
    W = int(cfg["W"])
    tiers = tiers or bool(cfg["hw"].get("tiers"))
    if pool <= W:
        raise ValueError(f"--pool must exceed W={W} so the stream can miss")
    if pool_min is not None and not (1 <= pool_min <= pool):
        raise ValueError(f"--pool-min must be in [1, pool={pool}]")
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = ensure_engine()
    rng = np.random.default_rng(seed if seed is not None else int(cfg.get("seed", 1234)))

    if pattern == "uniform":
        streams, pools = gen_streams(n, pool, len_range, rng, pool_min)
        kinds = ["uniform"] * n
    elif pattern == "mixed":
        streams, pools, kinds = gen_pattern_streams(n, pool, len_range, rng)
    else:
        raise ValueError(f"unknown pattern {pattern!r} (uniform | mixed)")
    tmp = out_dir / "_tmp"
    tmp.mkdir(exist_ok=True)
    hist_file, res_file = tmp / "streams.txt", tmp / "res.txt"
    dump_file = tmp / "times.txt" if dump_times else None
    hist_file.write_text(f"{n}\n" + "\n".join(
        f"{len(s)} " + " ".join(map(str, s)) for s in streams) + "\n", encoding="utf-8")
    engine_log = run_engine_stream(exe, cfg, pool, hist_file, res_file, tiers, dump_file)

    R = int(cfg["hw"].get("repeats", 16))
    rows = [ln.split() for ln in res_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(rows) != n:
        raise RuntimeError(f"engine returned {len(rows)} streams, expected {n}")

    width = max(len(s) for s in streams)
    acc = np.full((n, width), -1, np.int8)
    hitc = np.zeros((n, width), np.int16)
    l1c = np.zeros((n, width), np.int16)
    lens = np.zeros(n, np.int16)
    splits = []
    for i, (s, r) in enumerate(zip(streams, rows)):
        L = len(s)
        acc[i, :L] = s
        if tiers:   # "nL1,nHit" per access
            pairs = [tok.split(",") for tok in r[:L]]
            l1c[i, :L] = [int(a) for a, _ in pairs]
            hitc[i, :L] = [int(b) for _, b in pairs]
        else:
            hitc[i, :L] = [int(x) for x in r][:L]
        lens[i] = L
        splits.append(split_of_stream(s, all_test))
    if tiers and ((l1c > hitc).any() or (hitc > R).any()):
        raise RuntimeError("engine tier counts inconsistent (need nL1 <= nHit <= R)")

    def _list(mat, dtype):
        valid = np.arange(width)[None, :] < lens[:, None]
        offs = pa.array(np.concatenate([[0], np.cumsum(lens, dtype=np.int64)]).astype(np.int32))
        return pa.ListArray.from_arrays(offs, pa.array(mat[valid].astype(dtype[0]), type=dtype[1]))

    p_hit = (hitc.astype(np.float32) / max(R, 1))
    target = cfg.get("target", "hw_stream")
    cols = {
        "stream_id": pa.array([f"{target}_{i:08d}" for i in range(n)], pa.string()),
        "source": pa.array(["hw"] * n, pa.string()),
        "W": pa.array(np.full(n, W, np.int8)),
        "pool": pa.array(np.array(pools, np.int16)),
        "pattern": pa.array(kinds, pa.string()),
        "accesses": _list(acc, (np.int8, pa.int8())),
        "hit_counts": _list(hitc, (np.int16, pa.int16())),
        "p_hit": _list(p_hit, (np.float32, pa.float32())),
        "hist_len": pa.array(lens),
        "n_repeats": pa.array(np.full(n, R, np.int16)),
        "split": pa.array(splits, pa.string()),
    }
    valid = np.arange(width)[None, :] < lens[:, None]
    tier_stats: dict[str, Any] = {}
    if tiers:
        p_l1 = l1c.astype(np.float32) / max(R, 1)
        p_l2 = p_hit - p_l1
        p_dram = 1.0 - p_hit
        cols.update({
            "l1_counts": _list(l1c, (np.int16, pa.int16())),
            "p_l1": _list(p_l1, (np.float32, pa.float32())),
            "p_l2": _list(p_l2, (np.float32, pa.float32())),
            "p_dram": _list(p_dram, (np.float32, pa.float32())),
        })
        probs = np.stack([p_l1, p_l2, p_dram], -1)[valid]          # [accesses, 3]
        top = probs.max(-1)
        l1_miss = p_l1[valid] <= 0.5                                # majority not L1
        tier_stats = {
            "rate_l1": round(float(p_l1[valid].mean()), 4),
            "rate_l2": round(float(p_l2[valid].mean()), 4),
            "rate_dram": round(float(p_dram[valid].mean()), 4),
            # an access is "consistent" when one tier wins >= 75% of its repeats
            "consistency_3way": round(float((top >= 0.75).mean()), 4),
            # per level: L1 model's label (L1 vs not), L2 model's label (L2 vs DRAM on L1 misses)
            "consistency_l1": round(float((np.abs(p_l1[valid] - (p_l1[valid] > 0.5)) < 0.25).mean()), 4),
            "consistency_l2_given_l1_miss": round(float((np.abs(
                (p_l2[valid] / np.maximum(1 - p_l1[valid], 1e-9)) -
                (p_l2[valid] > p_dram[valid]))[l1_miss] < 0.25).mean()), 4),
        }
    pq.write_table(pa.table(cols), out_dir / "samples.parquet")

    sp = np.array(splits)
    overall_hit = float(p_hit[valid].mean())
    per_split = {s: int((sp == s).sum()) for s in ("train", "val", "test") if (sp == s).any()}
    meta = {
        "generator": "cpl.data.hw_stream_dataset", "code_version": cpl.__version__,
        "code_hash": _code_hash(), "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "hw", "W": W, "pool": pool, "pool_min": pool_min, "repeats": R, "len_range": list(len_range),
        "seed": seed, "all_test": all_test, "target": target, "n": n, "tiers": tiers,
        "pattern": pattern, "set": cfg["hw"].get("set"),
        "splits": per_split, "overall_hit_rate": round(overall_hit, 4),
        "mean_access_consistency": round(float(
            (np.abs(p_hit - (p_hit > 0.5))[valid] < 0.25).mean()), 4),
        **({"tier_stats": tier_stats} if tiers else {}),
        "engine_log": engine_log,
        "machine": machine_state(int(cfg["hw"].get("core", 0))),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("wrote %s (%d streams, %d accesses) splits=%s hit_rate=%.3f",
             out_dir / "samples.parquet", n, int(lens.sum()), per_split, overall_hit)
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--pool", type=int, default=24)
    ap.add_argument("--n", type=int, default=20000, help="number of access streams")
    ap.add_argument("--len-min", type=int, default=32)
    ap.add_argument("--len-max", type=int, default=96)
    ap.add_argument("--seed", type=int, default=None, help="override seed (use a fresh one for the test set)")
    ap.add_argument("--all-test", action="store_true", help="put every stream in the 'test' split")
    ap.add_argument("--tiers", action="store_true", help="label each access L1 / L2 / DRAM (also hw.tiers)")
    ap.add_argument("--pool-min", type=int, default=None,
                    help="per-stream pool size drawn from [pool-min, pool] (default: always pool)")
    ap.add_argument("--dump-times", action="store_true", help="also keep raw timings in _tmp/times.txt")
    ap.add_argument("--pattern", default="uniform", choices=("uniform", "mixed"),
                    help="uniform random streams (training) or mixed loop/hotcold/scan/uniform_big streams")
    ap.add_argument("--set", type=int, default=None, help="measure this L2 set (address arithmetic, huge pages)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    build(load_config(args.config), args.pool, args.n, (args.len_min, args.len_max),
          Path(args.out), args.seed, args.all_test, args.tiers, args.pool_min, args.dump_times,
          args.pattern, args.set)


if __name__ == "__main__":
    main()
