"""End-to-end sanity check: build the hierarchy, grab a known eviction set,
run a fill + access pattern, and show which LLC block gets evicted.

Run:  python demo.py            # default LLC policy (LRU)
      python demo.py --policy fifo
      python demo.py --policy plru --ways 8

This is the "is the simulator working?" step. It does NOT train anything.
"""
from __future__ import annotations

import argparse

from evset import known_eviction_set, verify_same_set
from hierarchy import Config, Hierarchy


def run(policy: str, ways: int) -> None:
    cfg = Config(llc_policy=policy, llc_ways=ways)
    h = Hierarchy(cfg)

    # W+1 addresses that all land in LLC slice 0, set 0.
    evset = known_eviction_set(h, ways + 1, target_slice=0, target_set=0)
    assert verify_same_set(h, evset), "eviction set is not same-set!"
    blocks = [h.block_of(a) for a in evset]

    print(f"LLC policy = {policy}, ways = {ways}")
    print(f"Eviction set ({ways + 1} blocks, all map to LLC slice 0 set 0):")
    print("  " + ", ".join(hex(b) for b in blocks))
    print()

    # --- Fill: bring the first W blocks into the LLC, oldest first. ---
    # Flush private levels between accesses so each one reaches the LLC and
    # the LLC replacement order reflects the access order (not L1/L2 hits).
    for a in evset[:ways]:
        h.access(a)
        h.flush_private(a)

    print("After filling W blocks, LLC set [slice 0, set 0]:")
    show_set(h, blocks[0])

    # --- Access pattern (the "history"): re-touch the OLDEST block. ---
    # This is the diagnostic case that separates recency- from insertion-order
    # policies: LRU/PLRU/SRRIP spare the re-touched block, FIFO still evicts it.
    touched = evset[0]
    h.access(touched)
    h.flush_private(touched)
    print(f"\nHistory: re-accessed block {hex(h.block_of(touched))} "
          f"(index 0, the oldest in fill order)")

    # --- Trigger: access the (W+1)-th block, forcing one eviction. ---
    before = {t for t in h.llc.set_state(blocks[0]) if t is not None}
    h.access(evset[ways])
    h.flush_private(evset[ways])
    after = {t for t in h.llc.set_state(blocks[0]) if t is not None}

    evicted = before - after
    print(f"\nTrigger: accessed new block {hex(h.block_of(evset[ways]))}")
    print("After trigger, LLC set [slice 0, set 0]:")
    show_set(h, blocks[0])
    print(f"\n==> Evicted block: "
          f"{', '.join(hex(b) for b in evicted) if evicted else 'NONE'}")

    # Cross-check via the hardware-like probe interface.
    print("\nResidency by probe (what the labeler would see on hardware):")
    for i, a in enumerate(evset[:ways]):
        print(f"  block {hex(h.block_of(a))} (fill idx {i}): "
              f"{'HIT ' if h.in_llc(a) else 'MISS'}")


def show_set(h: Hierarchy, any_block_in_set: int) -> None:
    state = h.llc.set_state(any_block_in_set)
    cells = [("--" if t is None else hex(t)) for t in state]
    print("  ways: " + " ".join(f"{c:>8}" for c in cells))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="lru",
                    choices=["lru", "fifo", "plru", "srrip", "random"])
    ap.add_argument("--ways", type=int, default=16)
    args = ap.parse_args()
    run(args.policy, args.ways)


if __name__ == "__main__":
    main()
