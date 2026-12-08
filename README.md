# GNNHeterophilyProject

**Do specialised graph models really beat standard ones?** A re-evaluation of heterophily-specific GNNs
(FAGCN, GPR-GNN) against standard GNNs (GCN, GraphSAGE, GAT, GAT-sep) and a graph-free MLP, under equal
tuning budgets and leakage-checked splits. Computational Intelligence 2026/27, AGH.

The full experimental protocol, fixed before any results were seen, is in [PROTOCOL.md](PROTOCOL.md).

## Setup
Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (developed on an RTX 4060 Laptop, 8 GB, driver CUDA 13.0).

```bash
uv sync
```

Pinned versions: Python 3.10, torch 2.11.0+cu130, torch-geometric 2.8.1 (exact versions in `uv.lock`).
Datasets download automatically into `data/` on first use:
- heterophilous graphs from `yandex-research/heterophilous-graphs` (Platonov et al. 2023), via PyG `HeterophilousGraphDataset`
- Cora and CiteSeer via PyG `Planetoid`

## Running
Tuning (20 trials × splits 0–2 × seed 0), then final evaluation (best config × 10 splits × 3 seeds), for all 7 models:

```bash
uv run python -m gnnh.sweep --dataset minesweeper --workers 3
```

Dataset names: `roman-empire`, `amazon-ratings`, `minesweeper`, `cora`, `citeseer`.

**Resuming:** every run is saved to its own JSON file as soon as it finishes. If the process is stopped or crashes,
rerunning the same command skips finished runs and continues. At most the runs in progress are lost.

Profiling a single trial (these runs count toward the sweep):

```bash
uv run python -m gnnh.sweep --dataset roman-empire --stage tune --only-trial 0
```

Analysis (tables, paired bootstrap CIs, hypothesis verdicts, plot):

```bash
uv run python -m gnnh.analyze
```

## Layout
| Path | Contents |
|---|---|
| `src/gnnh/data.py` | loading, undirected/no-self-loop graphs, splits, train-only scaling, twin mask |
| `src/gnnh/models.py` | shared skeleton (MLP, GCN, SAGE, GAT, GAT-sep), original-design FAGCN and GPR-GNN |
| `src/gnnh/search.py` | the 20 random-search configurations (shared parameters from one fixed seed) |
| `src/gnnh/train.py` | one run: training, early stopping, metrics, logging |
| `src/gnnh/sweep.py` | resumable, parallel tuning + evaluation |
| `src/gnnh/analyze.py` | summaries, bootstrap, verdict rules |
| `results/runs/<dataset>/{tune,eval}/<model>/*.json` | one raw result per run (config, seed, scores, runtime, versions) |
| `results/runs/<dataset>/best/<model>.json` | selected configuration and all trial validation means |
| `results/summary/` | `models.csv`, `comparisons.csv`, `report.md`, `scores.png` |

## Measured cost (RTX 4060 Laptop, 3 workers)
One tuning trial of all 7 models on roman-empire (3 splits) takes ~3.4 min of wall time. FAGCN uses about half of it.
