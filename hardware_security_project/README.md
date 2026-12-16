# hardware_security_project

Reference simulators, hardware measurement engines and dataset builders. Run everything from this
folder with `PYTHONPATH=src`. Datasets are written to `data/processed/`.

## Simulators (`src/cpl/policies/`)

LRU, FIFO, tree-PLRU, bit-PLRU, SRRIP, BRRIP, DRRIP (single and multi-set with set dueling) and a
model of the Tiger Lake L3 as measured (`tigerlake.py`). `fast*.py` are vectorised versions used by the
generators. The tree-PLRU conventions and test vectors are in
[`../docs/design/simulation_spec.md`](../docs/design/simulation_spec.md).

## Dataset builders (`src/cpl/data/`)

| Module | Builds |
|---|---|
| `sim_stream_dataset` | simulated streams with full ground truth (victims, contents, policy state) |
| `sim_multiset_dataset`, `sim_adaptive_probe` | simulated multi-set and adaptive (set-dueling) DRRIP data |
| `hw_stream_dataset`, `tier_split` | Celeron hit/miss streams, split into L1 and L2 levels |
| `probe_victims` | **measured victims** on the Celeron L2: replay to a miss, then probe which line is gone |
| `tl_probe_victims` | the same for a Tiger Lake L3 leader set |
| `tl_l3_stream_dataset` | Tiger Lake L3 hit/miss streams |
| `generate*`, `histories` | the simulation-phase victim-classifier datasets |

Every builder writes `samples.parquet` plus `meta.json`, which records the parameters used.

## Hardware (`measure/`)

C measurement engines: `cacheprobe.c` (Celeron L2) and `l3probe.c` (Tiger Lake L3), with their Python
drivers `cpl.data.hw_measure` and `cpl.data.l3_engine`. Machine setup and tuning:
[`measure/README.md`](measure/README.md). The one-off hardware experiments behind the lab notebook are in
`measure/experiments/`, each listed in [`measure/experiments/README.md`](measure/experiments/README.md).

## Other folders

- `configs/`: generation and measurement configs.
- `data/processed/`: a subset is committed, including all data behind the final Celeron result (see
  [`../docs/REPRODUCING.md`](../docs/REPRODUCING.md)).
- `runs/`: early measurement smoke tests and the first hit/miss discrimination check.

## Tests

```bash
PYTHONPATH=src python -m pytest -q tests
```
