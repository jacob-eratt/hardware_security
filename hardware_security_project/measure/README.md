# Hardware measurement (eviction sets + eviction labeling)

This is the hardware counterpart of the NumPy simulator in
`src/cpl/policies/`. Instead of computing the victim from an assumed policy, it
**observes** which way a real cache set evicts, so the GRU can be trained on
evictions measured from the machine itself (e.g. the Intel Celeron L2).

Only memory from one buffer we allocate ourselves is ever accessed; this
reverse-engineers the policy of a machine we own and mounts no attack (see the
report's "Reverse-Engineering Setting").

## Files
- `cacheprobe.c` — the measurement engine: finds a congruent-address pool (an
  eviction set) for one cache set by timing, then for each access history runs
  R fill/replay/trigger/probe trials and reports the evicted way per trial.
- `../src/cpl/data/hw_measure.py` — Python driver: generates histories with the
  shared split-stable generator, runs the engine, and writes
  `samples.parquet` + `meta.json` in the **same schema the simulator uses**, so
  the trainer consumes hardware and simulated data identically.

## Build
```
gcc -O2 -march=native -o cacheprobe.exe cacheprobe.c
```
The Python driver compiles it automatically if missing (it finds MSYS2 gcc).

## Run
```
# full pipeline (build dataset from real measurements)
python -m cpl.data.hw_measure --config configs/hw_l2_celeron.yaml --scale 0.01

# self-test: replace measurement with a software tree-PLRU oracle.
#   set hw.sim: true in the config. A --sim dataset MUST have
#   agreement_with_label[plru] == 1.0, which checks the whole pipeline
#   (tokenization, counts, splits, schema) without any hardware.
```

## Tuning on the target machine (important)
Cycle-accurate eviction measurement needs a quiet environment. The engine
prints calibration and eviction-set diagnostics to stderr; use them:

- **`--ways W`** must equal the real L2 associativity. Check with
  `Get-CimInstance Win32_CacheMemory` or CPUID leaf 4.
- **Pin to an idle core** (`hw.core`). Close background load. On an SMT part the
  sibling logical core shares the L2 and adds noise — prefer a part/core without
  an active sibling.
- **`--buf-mb`** larger makes a full eviction set easier to find.
- **`--repeats`** more trials per history → cleaner `victim_counts` under noise.
- **`--min-detect`** is the victim-detection rate required when validating the
  eviction set (default 0.6). The engine prints the rate it achieves; if it
  cannot reach the target it retries with fresh candidates, then errors.
- **`--force`** proceeds with the best-effort set even below `--min-detect`
  (expect noisier labels) — useful while tuning.
- **`--l1-fill N`** accesses N extra lines before probing to push the set out of
  the (smaller) L1 so the probe reads L2 residency.
- **`--threshold T`** overrides the auto hit/miss threshold (in TSC cycles) if
  the calibrated `hit`/`miss` distributions printed at startup overlap.

The `victim_counts` field holds the per-trial outcomes, so measurement noise
becomes soft labels exactly as in the simulator's noise model (spec §6.3, §8.1).

## Tiger Lake L3 engine (`l3probe.c`)
A second engine for the i7-1185G7 L3 (12-way, 4 slices × 4096 sets, non-inclusive). It runs as a
root-owned copy, `/usr/local/bin/l3probe`, through one passwordless sudo rule (installed by
`install_root.sh` in `~/l3_checks`): it reads physical addresses, turns the prefetchers off and takes
SCHED_FIFO, then drops root. Python driver: `src/cpl/data/l3_engine.py`; experiments:
`experiments/tl_*.py`; results: `docs/lab_notebook/RESULTS_2026-12-04.md`.

- After a reboot: `sudo modprobe msr`.
- **Fix the clocks before timing** (`sudo bash fix_clocks.sh on`, until reboot; `off` restores). With
  the core and the L3 clocks floating, L3 hits can be slower than the threshold and read as DRAM.
- To remove root access: `sudo rm /etc/sudoers.d/l3probe /usr/local/bin/l3probe`.
- `ops` op `c` reads three core counters with rdpmc (`L2_LINES_OUT.SILENT` 0x1f2,
  `L2_LINES_OUT.NON_SILENT` 0x2f2, `L2_LINES_IN.ALL` 0x1ff1, user mode only) into `<out>.pmc`
  (uint64 triples); Python: `L3Engine.ops_pmc`. Needs `kernel.perf_event_paranoid` <= 2; the engine
  opens the counters after dropping root and reports `[pmc] on` on stderr.
- `ops <npush>`: after every op the engine loads `npush` helper lines for that op's set. Use `npush 0`
  (no helper loads) for set experiments: a hot helper line can keep a target in L1 through any number
  of pushers.
- Set index: `l3_engine.set_of(pa)` = slice, PA bits 6–16 and a hashed bit (parity of PA 18, 22, 26, 29);
  PA bit 17 is not in the index.
- After changing `l3probe.c`, rebuild in `~/l3_checks` and run `install_root.sh` again.
