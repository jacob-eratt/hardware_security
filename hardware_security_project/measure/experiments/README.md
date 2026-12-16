# Celeron hardware experiments (2026-11-27/28)

One-off experiments behind `docs/lab_notebook/RESULTS_2026-11-28.md`. Python drivers run as root on the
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

# Tiger Lake L3 experiments (2026-12-04)

Run on the Tiger Lake (i7-1185G7) from `~/l3_checks` with `PYTHONPATH=py` (a copy of
`cpl/data/l3_engine.py`); the engine is the root-owned `/usr/local/bin/l3probe` (see
`docs/lab_notebook/RESULTS_2026-12-04.md`). Results in that file.

| File | What it tests |
|---|---|
| `tl_slice_check.py` | published 4-slice hash: same-slice vs other-slice eviction, eviction vs pool size |
| `tl_slice_pairs.py` | target slice × pool slice eviction matrix |
| `tl_alloc_check.py` | empty / same / other pool interleaved over time: does the L3 keep L2 victims? |
| `tl_alloc_recover.py` | keep/drop rate after idle gaps |
| `tl_dirty_check.py` | clean vs dirty L2 victims |
| `tl_pusher_check.py` | explicit L2 pushers at bit 16 / 17 flips |
| `tl_pc_check.py` | keep/drop per load instruction or global (global) |
| `tl_reuse_check.py` | does reusing targets or pushers switch keeping off? (no) |
| `tl_latency_check.py` | raw latency of L2 / DRAM references vs pushed-out lines, per sample |
| `tl_reset_check.py` | bulk traffic from another process between samples (exposed the clock problem) |
| `tl_trial_log.py` | every trial with physical addresses, for per-set / per-slice analysis |
| `tl_set_sweep.py` | keep/drop for all 4096 per-slice set indexes in random order (found the 64 leader sets) |
| `tl_duel_flip.py`, `tl_duel_drive.py`, `tl_duel_parts.py`, `tl_duel_gap.py` | traffic in leader vs other sets, split across engine calls (confused by the start-of-call transient) |
| `tl_duel_stream.py` | long continuous streams: followers only vs with leader-set trials mixed in |
| `tl_duel_dose.py` | follower drop vs number of leader-set items per 32 follower trials |
| `tl_duel_events.py` | fresh vs reused lines in the leader sets; recovery from drop mode |
| `tl_counter.py` | counter probes split over calls (confused by the start-of-call transient) |
| `tl_epoch.py` | long stream with sparse leader bursts: is the switch immediate or at epoch ends? (immediate) |
| `tl_ladder.py` | fresh-line ladder after reuse hits on a tight 58-line working set |
| `tl_dead_check.py` | dead lines vs lines with an L2 hit; `series` = both over time in one call |
| `tl_pmu_check.py` | core counters around whole engine calls (swamped by the engine's own parsing) |
| `tl_pmc_trial.py` | per-trial core counters (engine op `c`): the L2 sends victims out in both modes |
| `tl_cbox_scan.py` | scan of raw L3 (CBox) counter codes, system-wide (unusable: noise, and it changes the mode) |
| `tl_counter2.py` | keep signal (spread / tight reuse), relaxation, threshold vs keep time |
| `tl_counter3.py` | two-sided ladder after spread-reuse hold phases |
| `tl_firsthit.py` | first hits vs repeat hits as keep evidence; `margin` = fresh lines left to flip |
| `tl_decay.py` | margin decay with follower traffic vs idle time |
| `tl_weights.py` | ladders with 0 / 16 / 48 fresh lines and chain items per step: range and weights |
| `tl_follower_reuse.py` | follower trials with 0, 1, 2 re-reads before the ladder: does follower reuse count? |
| `tl_aging.py` | margin after N follower trials (keep side); first hits needed after 2000 fresh lines (drop side) |
| `tl_firsthit_dose.py` | first hits needed to flip drop back to keep, in steps of 1–16 |
| `tl_evict_vs_insert.py` | fresh lines pushing out reused vs unreused lines: when does drop evidence count? |
| `tl_repl.py` | eviction order inside one exact L3 set: survival of the first line vs later insertions |
| `tl_repl_sweep.py` | that survival for all 4096 indexes in two processes: any dueling of the insertion policy? |
| `tl_drop_is_bypass.py` | drop mode with pushers that never share the target set: real non-storage? |
| `tl_flip_check.py` | pushers per index flip / other slice: PA bit 17 is not a set-index bit |
| `tl_clear_check.py` | clearing variants before a capacity test (superseded: used same-set pushers) |
| `tl_l2_flip.py`, `tl_l2_push.py`, `tl_l2_index.py`, `tl_l2_mode.py`, `tl_l2_mix.py`, `tl_l2_recipe.py`, `tl_l2_group.py` | why targets survived pushers (single vs mixed flips, counts, groups): L1 pinning by helper loads |
| `tl_lat_levels.py`, `tl_lat_hist.py` | L1 / L2 / L3 / DRAM latency histograms (`NPUSH` env sets helper loads) |
| `tl_index_bit.py` | single PA bits as the 12th set-index bit (none) |
| `tl_index_hash.py`, `tl_index_hash_fit.py` | overfill trials and an exhaustive XOR-mask search: index bit = parity of PA 18, 22, 26, 29 (refit 12-05 with PA bits 31–33 varying: 18, 22, 26, 30) |
| `tl_capacity.py` | lines kept of M = 4–14 in one exact set (dead / reused / mixed) |
| `tl_victim.py` | victim order in one exact set after k insertions, with reuse; `x` probes the new lines |
| `tl_hit_trace.py` | full victim sequences for hit scenarios; `@file.json` runs given scenarios, `FOLLOWER=1` runs them in a follower set held in keep mode |
| `tl_trace_eval.py` | scores the in-set model on the victim / hit-trace JSONs, with trial-to-trial disagreement |
| `tl_policy_model.py` | the written-down in-set policy: `tl` (fits traces), `tl2` (better on long programs), FIFO / SRRIP baselines |
| `tl_policy_check.py`, `tl_policy_eval.py`, `tl_policy_eval_stream.py` | random insert/reuse programs in one set (`PREFILL`, `REPEAT` env) and their scoring |
| `tl_drop_npush.py` | drop-mode storage vs number of L2 pushers |
| `tl_follower_victim.py` | victim test in follower sets with a keep or drop driver step before each insertion |
| `tl_counter_fit.py` | fits the keep/drop counter on adaptive recordings; hand-written model with and without past outcomes |
| `tl_hand_model_features.py` | adds the hand-written model's predictions (`hm_pred`, `hm_fb`) to a dataset as hint inputs |
| `tl_counter_probe.py` | direct counter thresholds: fresh lines to drop (`NS` env), keep steps × reloads to keep (`KR` env) |
| `tl_random_insert.py` | follower randomness: dead / L2-reused / L3-hit lines after a fill, leader vs follower, counter levels (`EXP=2`: mixed, L3 hit) |
| `tl_long_follower.py` | long programs with many L3 hits, leader vs follower, 5 runs each (`FSETS` env picks follower sets) |
| `tl_rule_search.py`, `tl_qlru_search.py` | rule-variant searches (victim choice, QLRU family) on long programs + traces; gave `tl2` |
| `tl_victim_infer.py` | infers the real victims behind rule errors in the long programs |
| `tl_multiset_program.py` | `record` / `eval`: random programs over 3 leader + 6 follower sets, mode driven by their own traffic |
| `tl_long_dataset.py` | `build`: long-program recordings (`tl_long_follower.py`) -> single-set hit-model dataset for cache-policy-learning; `baselines`: scores `tl` / `tl2` on it |
| `tl_multiset_slot_eval.py` | scores trained single-set slot models next to `tl` / `tl2` on the many-set programs, per leader / follower set |
| `tl_multiset_dataset.py` | `build`: many-set recordings -> multi-set dataset (all sets of a program, leader flag and leader-traffic inputs; `--keep <run>`: adds a keep/drop model's P(keep) as input `keep_p`); `eval`: scores a multi-set model per leader / follower set and drop pressure (RESULTS 12-05 section 15, 12-06 section 3) |
| `tl_l2_castout_check.py` | replays the many-set programs through the measured L2 policy and rule `tl2`: follower-set losses vs L2 survival, previous outcome, gap and drop pressure (RESULTS 12-05 section 17) |
| `tl_keepdrop_program.py` | `record`: direct keep/drop labels: follower probe chains (a new line re-accessed after its L2 castout, nothing else entering its L3 set) under leader traffic with varied drop pressure; `REPEAT=1` runs every program twice; `PRELUDE` (use 600: 150 leaves a start-state bias, RESULTS 12-06 section 5); `WIPE=P` / `FILL=1` wipe (or wipe and refill) the L3 before each run; `labels`: summary |
| `tl_keepdrop_dataset.py` | `build`: keep/drop recordings (or `--ms`: labels mined from many-set recordings) -> dataset for `cpl.train_keepdrop`; `baselines`: always keep, hand counter (fitted / refitted), run-to-run ceiling |
| `tl_keepdrop_l3_check.py` | tl2 replay of many-set recordings with keep/drop from a trained keep/drop model or the hand counter (`counter`); follower-set hit/miss vs tl2 alone |
| `tl_drop_analysis.py` | what a drop does: probe-chain kept rate by gap; runs of extra errors in free-running replay; replay synchronised with measured outcomes |
| `tl_wipe_check.py` | `wipecheck`: does the user-space L3 wipe (`wipe_ops`: leader sweep, keep steps, chunked follower sweep) empty leader and follower sets; `compare`: run-to-run agreement of keep/drop recordings per reset setting (RESULTS 12-06 section 5) |
| `tl_victim_eval.py` | victim traces (`tl_hit_trace.py` outputs): right victim given the true set contents, for slot models, tl / tl2, LRU, FIFO, random (RESULTS 12-06 section 7b) |
| `tl_wbinvd_check.py`, `_wbinvd_run.sh` | WBINVD reset test: does `nbflush` empty the L3 (`flushcheck`), and do repeat recordings agree better with it (recorder `NBFLUSH=1`; RESULTS 12-06 section 5b) |
| `_tl_victims_run.sh` | measured victims in leader sets with `cpl.data.tl_probe_victims`: test sets s5 / s41, then 30 training chunks, one recorder at a time (RESULTS 12-06 section 8b) |
| `nbflush`, `install_nbflush.sh` | root script that runs WBINVD once on core 2 through the nanoBench module, and its one-time installer (passwordless sudo for that command only) |
| `tl_leader_eval.py` | leader-set streams of long-program recordings: rules, slot models and GRUs (free-running) vs the 5-run majority, by pattern and pool; noise ceiling; tl2 errors by gap (RESULTS 12-06 sections 6-7) |
| `nb_setup.sh` | nanoBench setup after each boot: prefetchers off, loads the patched module, 64 MB memory area, two L2 sanity checks |
| `nb_l2_policy.sh`, `nb_l2_policy2.sh` | L2 policy search with nanoBench `replPolicy.py` on L2 sets 10 and 600 (round 2: 80-access sequences, 3 repeats); gave `QLRU_H00_M1_R0_U1` |
| `nb_parse.py`, `nb_parse2.py` | score the `replPolicy.py` HTML tables: wrong sequences per policy and signed hit errors (`nb_parse2` accepts repeated measurements) |
| `nb_kernel7.patch` | fixes nanoBench's kernel module for Linux 6.10+ (`__vmalloc_node_range` renamed `_noprof`; refuses to load if a looked-up function is missing) |

Fix the clocks first: `sudo bash ../fix_clocks.sh on` (lasts until reboot; `off` restores).
Scripts using the engine's counter op `c` (`tl_pmc_trial.py`) need
`sudo sysctl kernel.perf_event_paranoid=2` or lower (until reboot); `tl_pmu_check.py` and
`tl_cbox_scan.py` count with `perf` and need 0.
Scripts from `tl_victim.py` on use exact sets (`set_of`), pushers at ^0x400 / ^0xC00 only, and the engine's `npush 0`.
The `nb_*` scripts use nanoBench (github.com/andreas-abel/nanoBench, commit 36c077f), set up on
the Tiger Lake in `~/l3_checks/nanoBench` (paths are hard-coded to `/home/jacob/l3_checks`):

    git clone https://github.com/andreas-abel/nanoBench.git ~/l3_checks/nanoBench
    cd ~/l3_checks/nanoBench/kernel && patch < <repo>/measure/experiments/nb_kernel7.patch && cd .. && make kernel

Without the patch, the module crashes the kernel on Linux 6.10+. Run `nb_setup.sh` once after each
boot (after `fix_clocks.sh on`), then the `nb_l2_policy*.sh` scripts, all with `sudo`. If the module
ever crashes, reboot; do not `rmmod` (it hangs, and then so does the reboot).
Scripts from `tl_latency_check.py` on assume fixed clocks; the earlier ones used the 120-cycle
threshold, which is wrong when clocks vary.
