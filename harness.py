"""Experiment harness + dataset generator for the GRU.

General same-set experiment (one training sample)
-------------------------------------------------
We work with a POOL of same-set blocks, each given a stable id:

    ids 0 .. W-1        : the initial fill blocks
    ids W .. W+K-1      : K "intruder" blocks (extra same-set lines)
    id  W+K             : the trigger block (fresh, forces the labeled eviction)

A sample is:
  1. FILL     : access ids 0..W-1          -> the LLC set is full with 0..W-1
  2. BODY     : a generated sequence of ids drawn from [0, W+K)
                - an id already resident  -> a hit (updates replacement meta)
                - an id not resident       -> a miss: insert + INTERMEDIATE evict
  3. TRIGGER  : access id W+K (never resident) -> exactly one labeled eviction
  4. LABEL    : which pool id was evicted by the trigger

The GRU learns:  access sequence (fill+body, as ids) -> evicted id.

Why intruders + coverage matter
--------------------------------
Re-reference-only histories that never touch all W ways make LRU and SRRIP
produce identical victims and make FIFO a constant -- policies become
indistinguishable. Intruder accesses (intermediate evictions) and full
coverage are what separate order-sensitive policies (LRU, PLRU) from
set/insertion-order policies (FIFO, SRRIP). See distinguishability_matrix().

Between every access we flush the private levels so the access reaches the LLC
replacement state -- the same thing we engineer on hardware.

Two labelers
------------
- oracle      : read LLC set contents before/after the trigger (ground truth;
                sim only; fast -> used for bulk generation).
- replay_probe: the hardware method. Residency-before = probe each pool id after
                replaying fill+body; residency-after = same after fill+body+
                trigger; the victim is the id resident before but not after.
                One replay per probe (probes are destructive on hardware).
                Used to VALIDATE that the hardware-recoverable label is correct.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from evset import known_eviction_set
from hierarchy import Config, Hierarchy


# --------------------------------------------------------------------------
# Pool + execution
# --------------------------------------------------------------------------
def build_pool(cfg: Config, size: int) -> list[int]:
    """`size` byte addresses that all map to LLC slice 0, set 0."""
    h = Hierarchy(cfg)
    return known_eviction_set(h, size, target_slice=0, target_set=0)


def _run(h: Hierarchy, pool: list[int], seq: list[int]) -> None:
    """Issue each access in `seq` (pool ids), flushing private levels so every
    access lands on the LLC set."""
    for sid in seq:
        h.access(pool[sid])
        h.flush_private(pool[sid])


def _resident_ids(h: Hierarchy, pool: list[int]) -> set[int]:
    """Ground-truth set of pool ids currently resident in the LLC set."""
    tags = {t for t in h.llc.set_state(h.block_of(pool[0])) if t is not None}
    return {i for i, a in enumerate(pool) if h.block_of(a) in tags}


# --------------------------------------------------------------------------
# Labelers
# --------------------------------------------------------------------------
def victim_by_oracle(cfg: Config, pool: list[int],
                     history: list[int], trigger_id: int) -> int:
    h = Hierarchy(cfg)
    _run(h, pool, history)
    before = _resident_ids(h, pool)
    _run(h, pool, [trigger_id])
    after = _resident_ids(h, pool)
    gone = before - after
    if len(gone) != 1:
        raise RuntimeError(f"expected 1 eviction at trigger, saw {sorted(gone)}")
    return gone.pop()


def victim_by_replay_probe(cfg: Config, pool: list[int],
                           history: list[int], trigger_id: int) -> int | None:
    """Hardware-faithful label. Returns None if residency vectors are
    inconsistent (would be a noisy sample to discard on hardware)."""
    def residency(seq: list[int]) -> list[bool]:
        out = []
        for i in range(len(pool)):
            h = Hierarchy(cfg)
            _run(h, pool, seq)
            out.append(h.in_llc(pool[i]))
        return out

    before = residency(history)
    after = residency(history + [trigger_id])
    victims = [i for i in range(len(pool))
               if before[i] and not after[i]]
    return victims[0] if len(victims) == 1 else None


# --------------------------------------------------------------------------
# History generation
# --------------------------------------------------------------------------
def make_history(ways: int, intruders: int, body_len: int,
                 rng: random.Random, cover: bool = True) -> list[int]:
    """Fill prefix (0..W-1) + a random body drawn from [0, W+intruders).

    cover=True shuffles the fill order and, when there are no intruders,
    guarantees every way is touched at least once so recency order (not just
    touched/untouched) drives the victim -- this is what separates LRU from
    SRRIP.
    """
    fill = list(range(ways))
    if cover:
        rng.shuffle(fill)
    pool_ids = ways + intruders
    body = [rng.randrange(pool_ids) for _ in range(body_len)]
    if cover and intruders == 0:
        # Ensure full coverage of resident ways within the body.
        missing = set(range(ways)) - set(body)
        body += list(missing)
        rng.shuffle(body)
    return fill + body


def trigger_id(ways: int, intruders: int) -> int:
    return ways + intruders  # the fresh block, never in fill/body


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
def generate_dataset(policy: str, ways: int, n_samples: int,
                     intruders: int = 4, body_len: int = 24,
                     seed: int = 0, slices: int = 4) -> dict:
    cfg = Config(llc_policy=policy, llc_ways=ways, llc_slices=slices)
    pool = build_pool(cfg, ways + intruders + 1)
    tid = trigger_id(ways, intruders)
    rng = random.Random(seed)

    n_classes = ways + intruders   # victim can be any resident pool id (not tid)
    samples = []
    victim_counts = [0] * n_classes
    for _ in range(n_samples):
        history = make_history(ways, intruders, body_len, rng)
        victim = victim_by_oracle(cfg, pool, history, tid)
        samples.append({"history": history, "victim": victim})
        victim_counts[victim] += 1

    return {
        "policy": policy, "ways": ways, "intruders": intruders,
        "body_len": body_len, "n_samples": n_samples, "seed": seed,
        "trigger_id": tid, "n_classes": n_classes,
        "victim_distribution": victim_counts, "samples": samples,
    }


def validate_labeling(policy: str, ways: int, intruders: int = 4,
                      n: int = 40, body_len: int = 24, seed: int = 7) -> None:
    cfg = Config(llc_policy=policy, llc_ways=ways)
    pool = build_pool(cfg, ways + intruders + 1)
    tid = trigger_id(ways, intruders)
    rng = random.Random(seed)
    for k in range(n):
        history = make_history(ways, intruders, body_len, rng)
        truth = victim_by_oracle(cfg, pool, history, tid)
        probed = victim_by_replay_probe(cfg, pool, history, tid)
        assert probed == truth, (
            f"[{policy}] sample {k}: replay-probe={probed} != oracle={truth}")


def distinguishability_matrix(policies: list[str], ways: int,
                              intruders: int = 4, body_len: int = 24,
                              n: int = 1000, seed: int = 0) -> dict:
    """For a SHARED set of histories, label under each policy and report, for
    each policy pair, the fraction of histories where the victims DIFFER.

    ~0% means the two policies are indistinguishable by these histories;
    higher means separable. This is the metric that tells us the history
    design is good enough for identification.
    """
    cfg0 = Config(llc_ways=ways, llc_slices=4)
    pool = build_pool(cfg0, ways + intruders + 1)
    tid = trigger_id(ways, intruders)
    rng = random.Random(seed)
    histories = [make_history(ways, intruders, body_len, rng) for _ in range(n)]

    labels: dict[str, list[int]] = {}
    for p in policies:
        cfg = Config(llc_policy=p, llc_ways=ways, llc_slices=4)
        labels[p] = [victim_by_oracle(cfg, pool, h, tid) for h in histories]

    matrix = {}
    for a in policies:
        for b in policies:
            if a < b:
                diff = sum(x != y for x, y in zip(labels[a], labels[b]))
                matrix[f"{a}-vs-{b}"] = diff / n
    return {"n": n, "pairs": matrix, "labels": labels}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Generate GRU datasets / diagnostics.")
    ap.add_argument("--policy", default="lru",
                    choices=["lru", "fifo", "plru", "srrip", "random"])
    ap.add_argument("--ways", type=int, default=16)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--intruders", type=int, default=4)
    ap.add_argument("--body-len", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--matrix", action="store_true",
                    help="print the distinguishability matrix and exit")
    args = ap.parse_args()

    if args.matrix:
        res = distinguishability_matrix(["lru", "fifo", "plru", "srrip"],
                                        args.ways, args.intruders,
                                        args.body_len, n=1000, seed=args.seed)
        print(f"Distinguishability over {res['n']} shared histories "
              f"(fraction of histories with DIFFERENT victims):")
        for pair, frac in sorted(res["pairs"].items()):
            flag = "  <-- indistinguishable" if frac < 0.02 else ""
            print(f"  {pair:16s} {frac*100:5.1f}%{flag}")
        return

    if args.validate:
        print(f"Validating labeling for {args.policy}...", end=" ", flush=True)
        validate_labeling(args.policy, args.ways, args.intruders)
        print("replay-probe matches ground truth.")

    ds = generate_dataset(args.policy, args.ways, args.samples,
                          args.intruders, args.body_len, args.seed)
    out = args.out or Path(f"dataset_{args.policy}_w{args.ways}.json")
    out.write_text(json.dumps(ds))
    distinct = len({tuple(s["history"]) for s in ds["samples"]})
    print(f"policy={args.policy} ways={args.ways} intruders={args.intruders} "
          f"body_len={args.body_len} samples={args.samples}")
    print(f"victim distribution ({ds['n_classes']} classes): "
          f"{ds['victim_distribution']}")
    print(f"distinct histories: {distinct}/{args.samples}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
