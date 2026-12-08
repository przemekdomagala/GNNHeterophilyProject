# Experimental protocol (locked before Class 5 runs)

Research question: with equal data splits and tuning budgets, do heterophily-specific GNNs
outperform standard GNNs and a graph-free MLP?

Everything below was fixed **before** any result of the new pipeline was seen.

## Data
| Dataset | Role | Splits | Metric |
|---|---|---|---|
| roman-empire | heterophilous (main) | 10 official (Platonov et al.), 50/25/25 | accuracy |
| amazon-ratings | heterophilous (main) | 10 official, 50/25/25 | accuracy (+ feature-unseen subset) |
| minesweeper | heterophilous (main) | 10 official, 50/25/25 | ROC-AUC |
| Cora | homophilous control | 10 stratified random 50/25/25 (split seed = split index) | accuracy |
| CiteSeer | homophilous control | 10 stratified random 50/25/25 (split seed = split index) | accuracy |

- Graphs are made undirected, self-loops removed, duplicate edges merged.
- Features are standardised per split, with mean and std fitted **on training nodes only**.
- **Twin mask (amazon-ratings):** computed post hoc at evaluation time. A test node is a "twin" if its
  raw feature vector appears exactly in that split's training set. The mask is never used in training
  or tuning. Every model reports the full-test score and the feature-unseen (non-twin) score.

## Models
Shared skeleton for MLP, GCN, SAGE, GAT and GAT-sep (residual + LayerNorm always on, not tuned):

```
Linear(in, h) → L × [ LayerNorm → layer → GELU → Dropout → + residual ] → LayerNorm → Linear(h, C)
```

| Model | layer |
|---|---|
| MLP | Linear(h, h), no graph |
| GCN | GCNConv (symmetric normalisation, self-loops) |
| SAGE | SAGEConv (mean aggregation + separate root weight) |
| GAT | GATConv with self-loops (ego and neighbours mixed in one attention) |
| GAT-sep | GATConv over neighbours only (no self-loops), then Linear([ego ‖ neighbours]) |

The specialised models keep their **original designs** and share the training loop, scaling,
early stopping and budget:
- **GPR-GNN:** 2-layer MLP (hidden h), then K-step propagation with learnable weights initialised as PPR(α).
- **FAGCN:** input Linear + ReLU, L_fa FAConv layers with ε-connection to the initial representation, output Linear.

Exact parameter counts are logged per run. For example, GAT-sep has extra projection parameters compared with
GAT, which is a caveat for H3.

## Hyperparameter search (20 random trials per model and dataset)
Shared parameters are drawn from **one fixed seed**, so all models see the same 20 shared settings:

| Parameter | Range |
|---|---|
| learning rate | log-uniform [1e-4, 1e-2] |
| hidden size h | {64, 128, 256, 512} |
| dropout | uniform [0, 0.6] |
| layers L | {1, 2, 3, 4, 5} (not used by GPR-GNN, replaced by L_fa for FAGCN; unused values are not logged) |
| weight decay | {0, 1e-4, 1e-3, 1e-2} |

Model-specific parameters:

| Model | Parameter | Range |
|---|---|---|
| GAT, GAT-sep | heads | {4, 8}, so a head gets h / heads |
| GPR-GNN | K | {5, 10, 20} |
| GPR-GNN | α | {0.1, 0.2, 0.5, 0.9} |
| GPR-GNN | propagation dropout | uniform [0, 0.6] |
| FAGCN | ε | uniform [0.1, 0.5] |
| FAGCN | L_fa | {2, 4, 6, 8} |

## Training
- Full batch, AdamW, cross-entropy (no class weighting), at most 1000 epochs.
- Validation is evaluated every epoch, with early-stopping patience of 100 epochs.
- A run reports the test score **at the epoch with the best validation score**.
- Selection metric = reported metric (accuracy, or ROC-AUC for minesweeper).
- **Tuning stage:** splits 0, 1, 2 × seed 0. The best trial has the highest mean validation score.
- **Final stage:** the best configuration × 10 splits × seeds {0, 1, 2} = 30 runs.
  MLP is re-tuned under this protocol (the untuned Class 4 MLP is not reused).
- Logged per run: config, split, seed, best epoch, train/val/test scores, feature-unseen test score,
  parameter count, runtime, GPU, library versions.

## Statistics
- For a comparison A vs B on one dataset: average the 3 seeds per split, which gives
  10 paired differences d = A − B.
- Paired bootstrap: 10,000 resamples of the 10 differences (fixed seed), 95% percentile CI.
- Tolerance: tol = 0.01 (1 pp accuracy or 0.01 ROC-AUC).
- Outcomes are mutually exclusive and checked in this order:
  1. **Equal:** CI entirely inside [−tol, +tol]
  2. **A better:** CI_low > 0 (so CI_high > +tol)
  3. **B better:** CI_high < 0 (so CI_low < −tol)
  4. **Inconclusive:** anything else
- Mean ± std over the 30 runs is reported as a description, not as a test.

## Model selection for verdicts
"Best standard" (among GCN, SAGE, GAT, GAT-sep), "best specialised" (among FAGCN, GPR-GNN),
"best GNN" (among all 6 GNNs) and "best model" (among all 7) are picked **per dataset by
final-stage mean validation score** (10 splits × 3 seeds). Test scores are never used for selection.

## Verdict rules (main evidence = the 3 heterophilous datasets; Cora and CiteSeer reported as controls)
- **H1, standard parity.** Comparison: best specialised vs best standard.
  - Supported if specialised is Equal or Worse on ≥ 2 of 3 datasets.
  - Rejected if specialised is Better on ≥ 2 of 3.
  - Otherwise Inconclusive. In particular, if ≥ 2 are Inconclusive, H1 is Inconclusive.
- **H2, graph necessity.** Comparison: MLP vs best GNN. MLP is "competitive" on a dataset if it is Equal or Better.
  - On amazon-ratings, only the feature-unseen subset counts.
  - Supported if MLP is competitive on ≥ 1 dataset.
  - Rejected if the best GNN is Better on all 3.
  - Otherwise Inconclusive.
- **H3, architecture source.** Let G = GAT, S = GAT-sep, M = best model (among all 7, chosen on validation),
  using 10-split mean test scores. Per dataset:
  - **N/A** if M − G < tol (there is no gain to explain).
  - **Meets** if GAT-sep vs GAT is "A better" **and** (S − G) ≥ ½ (M − G).
  - **Fails** if GAT-sep vs GAT is Equal or GAT better, or GAT-sep is better but (S − G) < ½ (M − G).
  - **Inconclusive** if GAT-sep vs GAT is Inconclusive.

  H3 is supported if Meets on ≥ 2 datasets, rejected if Fails on ≥ 2, otherwise Inconclusive.
  SAGE vs GCN is reported as corroborating evidence only.
- With fewer than 3 heterophilous datasets finished (Class 5), verdicts are marked **partial**.

## Known limitations (to state on the slides)
- The standard models get a modern skeleton (pre-LayerNorm, residual connections, GELU) and fewer search
  dimensions than GPR-GNN or FAGCN. This can favour H1. It is a limitation, not a conservative choice.
- The 10 splits are 10 resamplings of the **same graph**. CIs reflect split-to-split variance, not
  variance across independent graphs.
- Hyperparameters are tuned on splits 0–2. Final test means on splits 0–2 are compared with splits 3–9
  as a descriptive check that tuning did not overfit those splits.
- GAT-sep has more parameters than GAT (logged), which is a caveat for H3.
- Some GPU scatter operations are not bit-deterministic, so reruns can differ slightly.

## Deferred to Class 6
- Edge-removal and degree-preserving random-rewiring ablations.
