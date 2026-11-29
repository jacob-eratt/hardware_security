# Celeron hardware experiments (2026-11-27/28)

One-off experiments behind `RESULTS_2026-11-28.md`. Python drivers run as root on the
Celeron (via the hwvenv python) and call `../cacheprobe`; paths inside point at the
Celeron worktree `~/hw_two_level`. C probes build with `gcc -O2 -march=native`.

| File | What it tests |
|---|---|
| `inclusion_test.py` | L2 sees L1 hits? inclusive? L1 evictions written to L2? (crafted streams with the D marker) |
| `capacity_test.py` | effective L1/L2 capacity, old C loop vs generated code |
| `hist_times.py` | in-stream latency histogram from `--dump-times` |
| `l2_flip_analysis.py` | which L2 accesses flip between repeats, and where |
| `prefetch_probe.c`, `prefetch_probe_run.py` | neighbour lines fetched by short patterns, per MSR 0x1A4 setting |
| `prefetch_probe2.c` | the always-on stream prefetcher (most of a page read, skipped lines brought in) |
| `set_edge_test.py` | `--set` mode and self-test under traffic on edge-case sets |
| `sweep_sets.py` | per-set sweep of all L2 sets (analysis: `cache-policy-learning/scripts/analyze_set_sweep.py`, `sweep_groups.py`, `dueling_compare.py`) |
| `global_state_test2.py` | does traffic in other L2 sets change set 32's outcomes? |
| `counter_test.py` | do N extra misses before each repeat change outcomes periodically (shared counter)? |
