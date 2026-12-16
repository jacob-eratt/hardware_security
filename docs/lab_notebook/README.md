# Lab notebook

The dated record of the project's experiments, written as the work happened. Each entry gives
the method, every run (including failed and abandoned ones), and how each number was produced. Later
entries sometimes correct earlier ones, so for final numbers use [`../RESULTS.md`](../RESULTS.md).

Paths in these notes are relative to `cache-policy-learning/` (`runs/...`, `scripts/...`) or
`hardware_security_project/` (`data/processed/...`, `measure/...`). Paths starting with `~/` are on
the measurement machines. Most datasets named here were not committed (see
[`../REPRODUCING.md`](../REPRODUCING.md)).

| Entry | Contents |
|---|---|
| [`RESULTS_2026-11-25.md`](RESULTS_2026-11-25.md) | First Celeron hit/miss models; SRRIP; length generalisation; multi-set DRRIP in simulation |
| [`RESULTS_2026-11-28.md`](RESULTS_2026-11-28.md) | Measurement engine; Celeron datasets and hardware findings (inclusion, prefetchers, reset); two-level L1 + L2 model |
| [`RESULTS_2026-11-29.md`](RESULTS_2026-11-29.md) | Final Celeron result (H3, measured victims); comparison with nanoBench and fixed rules; results by stream length; probe datasets |
| [`RESULTS_2026-12-04.md`](RESULTS_2026-12-04.md) | Simulated adaptive DRRIP; first Tiger Lake L3 measurements; set dueling found |
| [`RESULTS_2026-12-05.md`](RESULTS_2026-12-05.md) | Tiger Lake set-index hash fix; follower sets; the mode counter |
| [`RESULTS_2026-12-06.md`](RESULTS_2026-12-06.md) | Tiger Lake leader-set measured victims; learned keep/drop model; reset test |

The design documents the notes refer to (`architecture_spec.md`, `simulation_spec.md`) are in
[`../design/`](../design/).

## Terms used throughout

- **Slot model / recipe C:** the model in the paper (`cpl/model/slot_cache.py`). It tracks the exact
  contents of each set, keeps one GRU state per way, and is given each line's recency and insertion
  rank.
- **Hindsight training:** training from hit/miss labels only. A later hit proves a line was not
  evicted, which narrows down the possible victims.
- **Measured victims / probe datasets:** replay a stream up to a miss, then time loads of the lines
  that could have been evicted. The slow one is the victim (`cpl.data.probe_victims`).
- **Answer key:** the policy identified independently (nanoBench on the Celeron). It is used only to
  grade, never as training data.
- **Free-running:** the model runs on its own predictions of the cache contents, never corrected by
  the truth.
- **Val / test:** models are chosen on validation; each test set is graded once.
