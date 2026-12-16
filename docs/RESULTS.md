# Results summary

Final numbers, as reported in the paper ("Eviction Notice: Reverse Engineering
Cache Replacement Behavior"). The dated files in `lab_notebook/` hold the full record:
methods, every run, and how each number was produced.

## Headline results (test sets, each graded once)

| | Celeron N3450 L2 | Tiger Lake i7-1185G7 L3 (leader sets) |
|---|---|---|
| Right victim, model trained on hit/miss labels | 91.1% | 71.2% |
| Right victim, model trained on measured victims | **99.94%** | **96.3%** |
| Same, on a set never used in training | 99.89% (set 517) | 96.4% (set 41) |
| Hit/miss per access, trained on measured victims | 99.87% | 99.81% (set 5) |
| Training victims | 2.2M (6,389 streams) | 382k (15,214 programs) |

- **Celeron L2 policy:** `QLRU_H00_M0_R1_U3`, found by nanoBench with our sync reset.
  It was used only as an answer key, never for training. The learned model agrees
  with it on 99.95% of validation victims.
- **Simulated tree-PLRU (hit/miss labels only):** LRU baseline 93.9%, plain GRU 94.1%,
  tracker + GRU 98.5%, with recency and insertion ranks 100.0%.
- **Simulated adaptive DRRIP (set dueling, 10-bit PSEL, BRRIP throttle 1/32):** right victim 99.3%
  given the true state, on a trained set and on an unseen set; hit/miss 96.2% free-running. The model
  needs the selector value as an input: without it, it cannot tell which mode a set is in (73.9%).
- **Tiger Lake L3 set dueling:** 64 leader indexes per slice always keep lines
  evicted from the L2. All follower sets switch together between keep mode (0.3%
  dropped) and drop mode (about 92% dropped), driven by reuse of the lines in the
  leader sets.

## Where each result comes from

| Result | Lab notebook entry | Run folder (`cache-policy-learning/runs/`) |
|---|---|---|
| Celeron L2, measured victims (99.94%) | `RESULTS_2026-11-29.md` | `hw_probe_H3_victims` |
| Celeron L2, hit/miss labels (91.1%) | `RESULTS_2026-11-29.md` | `hw_celeron_mix_l2_c2` |
| Celeron L2 vs nanoBench and fixed rules | `RESULTS_2026-11-29.md` | `compare_rules_*.json` |
| Simulated LRU / FIFO / PLRU / bit-PLRU / SRRIP | `RESULTS_2026-11-25.md`, `design/architecture_spec.md` §9 | `sim_*_capC`, `sim_suite_capC.txt` |
| Simulated adaptive DRRIP | `RESULTS_2026-12-04.md` | `sim_adapt_psel_cnt_ep16` |
| Tiger Lake set dueling, keep/drop mode | `RESULTS_2026-12-04.md`, `RESULTS_2026-12-05.md` | — |
| Tiger Lake leader sets, measured victims (96.3%) | `RESULTS_2026-12-06.md` | not in the repo (see `REPRODUCING.md`) |
