# cache-policy-learning

The models, their training and their evaluation. Run everything from this folder with `PYTHONPATH=src`.
Datasets are read from `../hardware_security_project/data/processed/`.

## Models (`src/cpl/model/`)

- `slot_cache.py`: **the model in the paper.** It keeps an exact record of which line sits in each way
  of a set. A GRU state per way (shared weights), a global state and each line's recency and insertion
  rank feed a scorer that picks the victim on every miss. Design: [`../docs/design/architecture_spec.md`](../docs/design/architecture_spec.md).
- `hit_gru.py`: plain GRU baseline that predicts hit/miss directly from the access stream.
- `gru.py`, `losses.py`: the original simulation-phase victim classifier ([`../docs/design/simulation_spec.md`](../docs/design/simulation_spec.md)).

## Training

| Module | Trains |
|---|---|
| `cpl.train_hindsight` | the slot model. Default: from hit/miss labels only; a later hit proves a line was not evicted, which narrows down the victims. `--victim-labels`: from measured victims. |
| `cpl.train_hits` | the plain GRU baseline |
| `cpl.train_keepdrop` | the Tiger Lake L3 keep/drop mode model |
| `cpl.train` | the simulation-phase victim classifier |

Checkpoints go to `runs/<name>/best.pt` and store their training arguments under `args`.

## Evaluation

| Module / script | Grades |
|---|---|
| `cpl.eval_sim` | simulated test sets with full ground truth, against fixed-policy baselines |
| `cpl.analyze_sim` | where a model's decisions go wrong on simulated data (validation only) |
| `cpl.eval_hierarchy` | the two-level L1 + L2 Celeron model |
| `cpl.observed` | hit/miss accuracy when the true outcomes so far are given |
| `scripts/eviction_accuracy.py` | right-victim rate on hardware data; `--truth measured` grades against measured victims with no assumed policy |

The other scripts are listed in [`scripts/README.md`](scripts/README.md).

## `runs/`

Every reported run: checkpoint (`best.pt`), training summary (`hit_summary.json`) and the result
files written by the graders (`*_eval.json`, `*_TEST.json`). Training logs were not kept. Which
run backs which result: [`../docs/RESULTS.md`](../docs/RESULTS.md).

## Tests

```bash
PYTHONPATH=src python -m pytest -q tests
```
