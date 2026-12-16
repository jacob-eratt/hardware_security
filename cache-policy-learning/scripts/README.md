# Analysis scripts

Run from `cache-policy-learning/` as `PYTHONPATH=src python scripts/<name>.py`. Each script's
docstring gives its arguments and an example. Scripts that say "VALIDATION only" refuse the test split;
`eviction_accuracy.py` grades a test set once, with `--final-test`.

## Grading and final results

| Script | What it does |
|---|---|
| `eviction_accuracy.py` | How often does the L2 model evict the right line? VALIDATION split only. |
| `compare_rules_measured.py` | Score fixed replacement rules (nanoBench's picks, textbook policies) on hardware-MEASURED victims, with the same decisions and metrics as `eviction_accuracy.py --truth measured` uses for a model. VALIDATION split only. The rules are what is being graded here; none of them feeds any model. |
| `by_length_table.py` | Right victim, streams with no wrong eviction, and per-access hit/miss, split by stream length, from per-stream records (eviction_accuracy.py --per-stream for a model, compare_rules_measured.py for fixed rules). All datasets in a file are pooled. |
| `compare_machines.py` | Celeron N3450 L2 vs Tiger Lake L3 (leader sets): the same metrics, computed the same way. |
| `eval_generalization.py` | Generalization of the trained L1 + L2 models to data unlike the training streams. |
| `eval_traces_model.py` | Score an L2 model on crafted eviction-trace probes (measure/experiments/eviction_traces.py): the nanoBench-style counterexample count. For each probe the model runs free on the probe's access sequence (D markers dropped: they do not touch the L2 set; every access in these families reaches L2) followed by the probe line, and predicts whether it hits in L2. Only probes the hardware answered consistently (>= 75 % of repeats) are scored. |
| `observed_accuracy.py` | Observed-outcome hit/miss accuracy of a trained slot model (cpl.observed): access t is predicted from residency built with the TRUE outcomes of accesses < t, as a predictor would run next to the hardware. Reported next to free-running accuracy on the same split. |
| `eval_observed_position.py` | L2 model accuracy by position, free-running vs observed-outcome (cpl.observed), on the TRUE L1-miss sub-stream of a three-tier test set. Free-running errors compound (one wrong victim keeps the predicted contents wrong); observed mode predicts each access from residency built from the true outcomes of the earlier accesses, so it measures the per-step error rate at every position. Optionally grouped by the 'pattern' column. |

## Building training data

| Script | What it does |
|---|---|
| `merge_probe_sets.py` | Merge probe-labelled datasets (hardware_security_project cpl.data.probe_victims) into one training directory. Every victim in them was MEASURED (proven by hit/miss or probed); no policy is assumed anywhere, so the result is a policy-agnostic victim-labelled dataset for cpl.train_hindsight --victim-labels. |
| `merge_tl_victims.py` | Merge Tiger Lake leader-set victim chunks (hardware_security_project cpl.data.tl_probe_victims) into one training directory for cpl.train_hindsight --victim-labels. |
| `combine_l2.py` | Combine single-level stream datasets (tier_split outputs) into one training dataset. |
| `make_sim_qlru.py` | SIMULATED CONTROL DATA: the Celeron access streams relabelled by the fitted L2 rule, plus extra simulated streams. For testing the TRAINING METHOD on a policy whose answer we know; never for training the hardware model. |

## Identifying the Celeron L2 rule (answer key only)

| Script | What it does |
|---|---|
| `fit_qlru.py` | Search the QLRU / RRIP-style family of replacement rules for the one that matches the real L2 labels. VALIDATION split only (search on a subset, confirm the best on all of val). |
| `qlru_reference.py` | The fitted Celeron L2 rule as a free-running predictor (a reference, NOT a model input). |
| `fit_exact_victims.py` | Fit replacement rules to EXACT eviction sequences (streams touching exactly W+1 lines; see scripts/exact_victims.py). Train/val splits only. |
| `exact_victims.py` | Exact eviction sequences from streams that touch exactly W+1 lines (train/val only). |
| `fit_policy_traces.py` | Fit replacement rules to measured L2 eviction traces (measure/experiments/eviction_traces.py). |
| `fit_bitplru_reset.py` | Search bit-PLRU reset rules against the crafted traces AND the real random streams. |
| `eval_bitplru_l2.py` | Score bit-PLRU (MRU) variants as L2 predictors on the real random-stream data. VALIDATION split only. Each runs free-running on every stream's L2 sub-stream (the accesses that missed L1), from an empty set, and is compared with the measured labels. |
| `provable_victims.py` | How many evictions do hit/miss labels PROVE? Validation split only. |
| `check_probe_victims.py` | Grade probe-measured victims (hardware_security_project cpl.data.probe_victims) against the fitted L2 rule (scripts/qlru_reference.py). The rule is only a REFERENCE here: the probes measured the victims without it, so agreement checks the probe method (and the rule) on evictions that hit/miss could not settle. |
| `diag_probe_vs_rule.py` | DIAGNOSIS ONLY (train/val chunks): which streams hold victims the answer key disagrees with, and would a RULE-FREE check (measured ways vs measured hit/miss) have caught them? |

## Error analysis (validation only)

| Script | What it does |
|---|---|
| `decision_audit.py` | Eviction-decision accuracy from a correct state. VALIDATION split only. |
| `l2_val_diag.py` | Where does a trained single-level model go wrong? VALIDATION split only. |
| `hw_val_errors.py` | Break down hardware VAL-split errors of recipe C (and the plain GRU, for comparison). Val split only; the independent test set is not touched. |
| `victim_features.py` | What do the lines L2 actually evicts have in common? VALIDATION split only. |
| `late_victims.py` | What does the L2 evict late in long streams, where the model and bit-PLRU both go wrong? VALIDATION split only. |
| `first_error_hazard.py` | Long streams: is the free-running error growth just compounding, or new behaviour later on? |
| `errors_over_time.py` | Are a model's errors bunched in measurement time? VALIDATION split only. |
| `bitplru_error_vs_reset.py` | Where does bit-PLRU go wrong on real L2 streams, relative to its bit resets? VALIDATION only. Runs textbook bit-PLRU (MRU, leftmost fill) free-running on each L2 sub-stream; for every wrong prediction records how many L2 accesses ago the last reset (all bits set again) happened, and whether that stream ever reset before the error. |
| `bitplru_l1_interaction.py` | bit-PLRU (MRU) L2 plus possible L1 -> L2 interactions, on real streams. VALIDATION only. |
| `l1_eviction_hint.py` | Does an L1 EVICTION update the line's replacement state in L2? VALIDATION split only. |
| `drrip_val_diag.py` | DRRIP val-only error diagnostic for runs/sim_drrip_ms_capC (free-running model). |

## Per-set sweeps and set dueling (Celeron)

| Script | What it does |
|---|---|
| `analyze_set_sweep.py` | Analyse a per-set L2 sweep (sweep_sets.py output): do some sets behave differently? |
| `sweep_groups.py` | Do the deviating sets form their own consistent group? Pairwise label distances (L2-vs-DRAM on accesses that missed L1 in both sets), run A only; and how many sets sit closer to the outlier group's typical behaviour than to the majority's. |
| `sweep_outliers.py` | Look closer at the sets that deviate from the typical set in a sweep: in which probe, and in which direction (extra misses = something else using the set; extra hits = a policy that keeps more). |
| `dueling_compare.py` | Set-dueling test: does a set's behaviour change when miss traffic elsewhere pushes a shared policy switch? Compares each set's labels under a push (one-condition sweep file) with the same set's two no-traffic runs from sweep 1 (its own noise baseline). |
