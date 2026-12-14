# Results summary

Final numbers, as reported in the paper ("Eviction Notice: Reverse Engineering
Cache Replacement Behavior"). The dated files in `notes/` hold the full record:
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
- **Tiger Lake L3 set dueling:** 64 leader indexes per slice always keep lines
  evicted from the L2. All follower sets switch together between keep mode (0.3%
  dropped) and drop mode (about 92% dropped), driven by reuse of the lines in the
  leader sets.

## Notes, in order (`notes/`)

| File | Contents |
|---|---|
| `architecture_spec.md` | Model design: set decoder, residency tracker, GRU replacement unit |
| `HANDOFF_2026-11-24.md` | Setup, reproduction, hardware access |
| `RESULTS_2026-11-25.md` | Early Celeron hit/miss models; SRRIP, length generalisation, multi-set DRRIP in simulation |
| `HANDOFF_2026-11-26.md` | Standing rules, state of the work, next steps |
| `RESULTS_2026-11-28.md` | Measurement engine, Celeron datasets and hardware findings, two-level (L1 + L2) model |
| `RESULTS_2026-11-29.md` | Final Celeron result (H3), comparison with nanoBench and fixed rules, results by length, probe datasets |
| `RESULTS_2026-12-04.md` | Simulated DRRIP mode switching; first Tiger Lake L3 measurements |
| `RESULTS_2026-12-05.md` | Tiger Lake set-index hash fix, follower sets, the mode counter |
| `RESULTS_2026-12-06.md` | Tiger Lake leader-set measured victims; keep/drop model; reset test |
