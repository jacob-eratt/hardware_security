# Eviction Notice: Reverse Engineering Cache Replacement Behavior

Jacob Erattuparambil, Henry Tudor, Dhwanit Kumawat. The University of Texas at Austin.

Cache side-channel attacks such as Prime+Probe depend on knowing which line a cache evicts, but
commercial processors don't document their replacement policies. Earlier tools identify a policy by
matching measurements against a fixed list of candidates. This project instead **learns the policy
from measurements**. A neural model keeps an exact record of each cache set's contents and uses a GRU
to predict which line is evicted next. It is trained only on the timing of our own memory loads, so
nothing in the method is specific to one processor.

The paper is in [`paper/`](paper/) ([`paper/paper.pdf`](paper/paper.pdf)).

## Results

The model is validated on simulated caches, then applied to two real processors. All numbers are on
held-out test sets, each graded once.

| | Celeron N3450, L2 | Tiger Lake i7-1185G7, L3 (leader sets) |
|---|---|---|
| Right victim, model trained on hit/miss labels | 91.1% | 71.2% |
| Right victim, model trained on measured victims | **99.94%** | **96.3%** |
| Same, on a cache set never used in training | 99.89% | 96.4% |
| Hit/miss per access, trained on measured victims | 99.87% | 99.81% |

- **Hit/miss timing alone is not enough.** Models trained on hit/miss labels predict most accesses
  correctly but often pick the wrong victim. Measuring the victims directly (replay the access stream
  up to a miss, then probe which line went missing) closes the gap.
- **Simulated caches.** The model learns LRU, FIFO, tree-PLRU, bit-PLRU and SRRIP to at least 99.99%
  per-access accuracy from hit/miss labels alone. Multi-set DRRIP with set dueling is harder: see
  [`docs/RESULTS.md`](docs/RESULTS.md).
- **Celeron L2 policy.** nanoBench, run with our reset sequence, identifies the rule as
  `QLRU_H00_M0_R1_U3`. We used it only as an answer key to check the model, never for training. The
  learned model agrees with it on 99.95% of validation evictions.
- **Tiger Lake L3 set dueling.** 64 leader set indexes per slice always keep lines evicted from the L2.
  All other sets switch together between keeping them and dropping about 92% of them. The switch is
  driven by reuse of the lines in the leader sets.

More detail: [`docs/RESULTS.md`](docs/RESULTS.md). The full record of every experiment is in the lab
notebook, [`docs/lab_notebook/`](docs/lab_notebook/).

## Repository layout

```
paper/                       LaTeX source and PDF of the paper
cache-policy-learning/       the models: training, evaluation, analysis       (Python package `cpl`)
  src/cpl/model/             slot_cache.py (the model in the paper), hit_gru.py (plain GRU baseline)
  src/cpl/train_hindsight.py trains the slot model, from hit/miss labels or measured victims
  src/cpl/eval_sim.py        grader for simulated test sets
  scripts/                   evaluation and analysis scripts (index: scripts/README.md)
  runs/                      trained checkpoints and result files for every reported run
hardware_security_project/   simulators, measurement engines, dataset builders (also package `cpl`)
  src/cpl/policies/          reference simulators: LRU, FIFO, PLRU, bit-PLRU, SRRIP, BRRIP, DRRIP, Tiger Lake
  src/cpl/data/              dataset generators (simulated and hardware)
  measure/                   C measurement engines (cacheprobe.c for the Celeron, l3probe.c for Tiger Lake)
  measure/experiments/       one-off hardware experiments, each listed in its README
  configs/                   dataset and measurement configs
  data/processed/            datasets (only the ones behind the final results are committed)
docs/
  RESULTS.md                 summary of the final results
  REPRODUCING.md             how to rebuild the datasets, retrain and regrade the models
  design/                    model and simulator design specs
  lab_notebook/              dated record of all experiments
REFERENCES.md                sources cited
```

**Both code folders define a package named `cpl`.** Never put both `src/` folders on `PYTHONPATH` at
once. Run simulator and measurement code from `hardware_security_project/`, and model code from
`cache-policy-learning/`, each with `PYTHONPATH=src`.

## Setup

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r cache-policy-learning/requirements.txt
```

Both packages use the same dependencies (PyTorch, NumPy, pandas, pyarrow, PyYAML, matplotlib,
pytest). Training runs on a CPU; no GPU is needed.

Run the tests:

```bash
cd hardware_security_project && PYTHONPATH=src python -m pytest -q tests    # simulators and generators
cd cache-policy-learning     && PYTHONPATH=src python -m pytest -q tests    # models and graders
```

## Quick check: grade the final Celeron model

The final Celeron model and its measured datasets are committed, so this needs no hardware:

```bash
cd cache-policy-learning
PYTHONPATH=src python scripts/eviction_accuracy.py \
    --ckpt runs/hw_probe_H3_victims/best.pt \
    --data-dir ../hardware_security_project/data/processed/probe_val_fam_v2 --truth measured
```

It prints 99.95% right victims on the validation set (68k evictions), against 48% for LRU and 64% for
bit-PLRU. `--truth measured` grades against the victims measured on the hardware, with no
assumed policy.

To retrain the models, rebuild the datasets or take new measurements, see
[`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Hardware

Measurements need root on a Linux machine you own: physical addresses, huge pages, pinned cores and
fixed clocks. The engines only access a buffer they allocate themselves. This is reverse engineering
of our own machines, not an attack. Setup per machine is in
[`hardware_security_project/measure/README.md`](hardware_security_project/measure/README.md).
