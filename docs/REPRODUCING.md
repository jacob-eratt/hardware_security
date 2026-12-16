# Reproducing the results

Three levels, from cheapest to most expensive:

1. **Regrade** the committed models on the committed data. Minutes, no hardware.
2. **Retrain** from committed or regenerated data. Hours on a laptop CPU, no hardware.
3. **Re-measure** on the processors. Needs the same CPU models, root, and a quiet machine.

Conventions used below:

- `cpl` is defined twice. Run commands under `hardware_security_project/` or `cache-policy-learning/`
  exactly as shown, with `PYTHONPATH=src` (see the main README).
- `D=../hardware_security_project/data/processed` when working in `cache-policy-learning/`.
- Choose models on the validation split. Grade each test set once, with `--final-test`, after the model
  is fixed.

## What is committed

| | Committed | Not committed |
|---|---|---|
| Celeron L2, measured victims | all probe datasets (`data/processed/probe_*`), the final model `runs/hw_probe_H3_victims` and the H, H2 checkpoints before it | |
| Celeron L2, hit/miss | models (`runs/hw_celeron_*`) | the hit/miss datasets (`hw_celeron_*`); re-measure them |
| Simulated policies | models (`runs/sim_*`), result files | datasets; regenerate them (deterministic, seeded) |
| Tiger Lake L3 | code, recording script, experiment scripts | measured victim data and the final model (`tl_victims_V5`) |

Each committed dataset's `meta.json` records the parameters it was generated or measured with, and
each checkpoint (`best.pt`) stores its training arguments under the key `args`:

```python
import torch; print(torch.load("runs/hw_probe_H3_victims/best.pt", weights_only=False)["args"])
```

## 1. Celeron N3450 L2: measured victims (99.94%)

### Regrade

From `cache-policy-learning/`:

```bash
# validation (prints 99.95% right victims)
PYTHONPATH=src python scripts/eviction_accuracy.py --ckpt runs/hw_probe_H3_victims/best.pt \
    --data-dir $D/probe_val_fam_v2 --truth measured

# test: set 32 (trained on) and set 517 (never trained on)
PYTHONPATH=src python scripts/eviction_accuracy.py --ckpt runs/hw_probe_H3_victims/best.pt \
    --data-dir $D/probe_test_s32_v2 $D/probe_test_s517_v2 --truth measured --split test --final-test \
    --out runs/hw_probe_H3_victims_retest_TEST.json
```

Comparison with nanoBench's rule and with textbook policies on the same measured victims:
`scripts/compare_rules_measured.py`. Results by stream length: `scripts/by_length_table.py`.

### Retrain

Merge the committed chunks into the training set. This gives 6,389 training streams with 2,196,455
measured evictions:

```bash
PYTHONPATH=src python scripts/merge_probe_sets.py --out $D/probe_hw_train_v2 \
    --src $D/probe_train_c{1,2,3,4,5,6,7,8}_v2 $D/probe_val_fam_v2 $D/probe_pilot
```

The final model, H3, continues from H2 (committed) for 16 epochs:

```bash
PYTHONPATH=src python -m cpl.train_hindsight --data-dir $D/probe_hw_train_v2 \
    --victim-labels --use-ages --init-from runs/hw_probe_H2_victims/best.pt \
    --epochs 16 --lr 2.5e-4 --explore 0.1 --batch-size 256 --max-tokens 40000 --seed 1234 \
    --run-dir runs/hw_probe_H3_victims_retrain
```

H and H2 were trained the same way: H from `runs/hw_celeron_mix_l2_c2` (8 epochs, lr 5e-4,
explore 1.0), then H2 from H (16 epochs, lr 2.5e-4, explore 0.1). They were trained on an earlier
merge whose first four chunks were later re-measured and replaced by the `_v2` chunks. To train from
scratch, drop `--init-from`.

### Re-measure

Needs an Intel Celeron N3450 (Goldmont, 16-way L2) running Linux with root. Machine setup
(huge pages, the L2 sibling core offline, the `performance` governor):
[`hardware_security_project/measure/README.md`](../hardware_security_project/measure/README.md).

The measured victims come from `cpl.data.probe_victims`, which replays each stream up to a miss and
then times loads of the candidate lines; the slow one is the victim. From `hardware_security_project/`,
as root:

```bash
python -m cpl.data.probe_victims --config configs/hw_celeron_tiers_sync.yaml \
    --set 32 --pools 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 \
    --n-streams 800 --families uniform loop hotcold --len-min 400 --len-max 1600 \
    --repeats 16 --retries 3 --base-measurements 2 --validate-pools 17 \
    --split train --seed 4101 --out data/processed/probe_train_c1_v2
```

| Dataset | Changes from the command above |
|---|---|
| `probe_train_c1_v2` … `c8_v2` | `--seed 4101` … `4108` |
| `probe_val_fam_v2` | `--n-streams 200 --split val --seed 4201` |
| `probe_test_s32_v2` | `--n-streams 300 --split test --seed 4301` |
| `probe_test_s517_v2` | `--set 517 --n-streams 150 --split test --seed 4302` |

Under `sudo`, `PYTHONPATH` is dropped; the module docstring shows
how to run it through `runpy`.

## 2. Simulated policies

From `hardware_security_project/`, generate the datasets (train/val with seed 1, an independent test
set with seed 2):

```bash
for p in plru lru fifo bitplru srrip; do
  PYTHONPATH=src python -m cpl.data.sim_stream_dataset --policy $p --W 16 --pool 24 --n 100000 \
      --len-min 32 --len-max 96 --seed 1 --val-frac 0.05 --out data/processed/sim_${p}_stream
  PYTHONPATH=src python -m cpl.data.sim_stream_dataset --policy $p --W 16 --pool 24 --n 8000 \
      --len-min 32 --len-max 96 --seed 2 --all-test --out data/processed/sim_${p}_stream_test
done
```

From `cache-policy-learning/`, train the slot model from hit/miss labels and grade it (about an hour
per policy on a laptop CPU):

```bash
p=plru
PYTHONPATH=src python -m cpl.train_hindsight --data-dir $D/sim_${p}_stream --test-dir $D/sim_${p}_stream_test \
    --use-ages --epochs 15 --seed 1234 --run-dir runs/sim_${p}_capC
PYTHONPATH=src python -m cpl.eval_sim --test-dir $D/sim_${p}_stream_test --slot runs/sim_${p}_capC/best.pt \
    --out runs/sim_${p}_capC_eval.json
```

`eval_sim` also scores fixed-policy baselines. On tree-PLRU data an independent tree-PLRU predictor
must score 1.0, which checks the grader itself. Plain-GRU baseline: `python -m cpl.train_hits ...
--run-dir runs/sim_${p}_gru`, graded with `eval_sim --gru`.

Simulated adaptive DRRIP (set dueling) uses `cpl.data.sim_adaptive_probe` and
`train_hindsight --psel-input --counter-input 32`; the full setup is in
[`lab_notebook/RESULTS_2026-12-04.md`](lab_notebook/RESULTS_2026-12-04.md), section 1.

## 3. Tiger Lake i7-1185G7 L3: leader-set victims (96.3%)

**The measured data and the final model (`tl_victims_V5`) are not in this repository.** They remain
on the measurement machine. The pipeline below is complete, but reproducing the number means
re-measuring.

Machine setup: install the root-owned engine (`measure/install_root.sh`), `sudo modprobe msr`, and fix
the clocks (`sudo bash measure/fix_clocks.sh on`). See
[`hardware_security_project/measure/README.md`](../hardware_security_project/measure/README.md).

1. **Record** with [`measure/experiments/_tl_victims_run.sh`](../hardware_security_project/measure/experiments/_tl_victims_run.sh):
   two test sets (leader set 5, and leader set 41, never trained on) and 30 training chunks of 600
   programs alternating sets 5 and 20; about 10 minutes per chunk. Run one recorder at a time: two in
   parallel slow L3 hits past the timing threshold.
2. **Merge** the chunks (`--val-share` sets the 5% validation split by program id):
   `PYTHONPATH=src python scripts/merge_tl_victims.py --out <train_dir> --src <chunk dirs>`.
3. **Train** in stages, each starting from the previous one:
   `PYTHONPATH=src python -m cpl.train_hindsight --data-dir <train_dir> --victim-labels --use-ages
   --d-way 64 --d-glob 64 --ways 12 --init-from <previous>/best.pt ...`. The final stage, V5, ran
   15 epochs with lr 3e-4 and explore 0.15. The stages and their settings are in
   [`lab_notebook/RESULTS_2026-12-06.md`](lab_notebook/RESULTS_2026-12-06.md).
4. **Grade** with `scripts/eviction_accuracy.py --truth measured --split test --final-test --out <file>` on the
   two test sets.

The set-dueling findings (keep/drop mode, leader sets, the mode counter) come from the experiments in
`measure/experiments/tl_*.py`, listed in that folder's README. A simulator of the measured behaviour
is `cpl.policies.tigerlake`.
