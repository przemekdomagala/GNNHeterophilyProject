"""Dataset loading, graph cleaning, splits, train-only scaling and the twin mask."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid
from torch_geometric.utils import remove_self_loops, to_undirected

ROOT = Path(__file__).resolve().parents[2] / "data"

DATASETS = {
    # name: (loader key, metric, role)
    "roman-empire": ("Roman-empire", "acc", "heterophilous"),
    "amazon-ratings": ("Amazon-ratings", "acc", "heterophilous"),
    "minesweeper": ("Minesweeper", "auc", "heterophilous"),
    "cora": ("Cora", "acc", "homophilous"),
    "citeseer": ("CiteSeer", "acc", "homophilous"),
}
N_SPLITS = 10


@dataclass
class Graph:
    name: str
    x: torch.Tensor  # raw features [N, F] (float32)
    y: torch.Tensor  # labels [N]
    edge_index: torch.Tensor  # undirected, no self-loops
    splits: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]  # (train, val, test) index tensors
    metric: str
    num_classes: int


def _stratified_splits(y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """10 stratified 50/25/25 splits; split i uses random seed i."""
    idx = np.arange(len(y))
    out = []
    for i in range(N_SPLITS):
        tr, rest = train_test_split(idx, train_size=0.5, stratify=y, random_state=i)
        va, te = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=i)
        out.append((np.sort(tr), np.sort(va), np.sort(te)))
    return out


def load(name: str) -> Graph:
    key, metric, _ = DATASETS[name]
    if name in ("cora", "citeseer"):
        data = Planetoid(str(ROOT / "planetoid"), key)[0]
        np_splits = _stratified_splits(data.y.numpy())
    else:
        data = HeterophilousGraphDataset(str(ROOT / "heterophilous"), key)[0]
        np_splits = []
        for i in range(N_SPLITS):
            np_splits.append(tuple(
                data[m][:, i].nonzero().view(-1).numpy() for m in ("train_mask", "val_mask", "test_mask")
            ))

    ei, _ = remove_self_loops(data.edge_index)
    ei = to_undirected(ei, num_nodes=data.num_nodes)  # also coalesces duplicates

    splits = []
    for tr, va, te in np_splits:
        # leakage guard: splits must be disjoint
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), f"{name}: overlapping split"
        splits.append(tuple(torch.as_tensor(a, dtype=torch.long) for a in (tr, va, te)))

    return Graph(
        name=name,
        x=data.x.float(),
        y=data.y.long(),
        edge_index=ei,
        splits=splits,
        metric=metric,
        num_classes=int(data.y.max()) + 1,
    )


def scale_train_only(x: torch.Tensor, train_idx: torch.Tensor) -> torch.Tensor:
    """Standardise features with mean/std fitted on training nodes only."""
    mu = x[train_idx].mean(0, keepdim=True)
    sd = x[train_idx].std(0, keepdim=True)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    return (x - mu) / sd


def twin_mask(x: torch.Tensor, train_idx: torch.Tensor, test_idx: torch.Tensor) -> torch.Tensor:
    """Boolean mask over test_idx: True if the test node's raw feature vector appears in the train set.

    Computed post hoc for evaluation only; never used in training or tuning.
    """
    _, inv = torch.unique(x, dim=0, return_inverse=True)
    train_groups = torch.zeros(int(inv.max()) + 1, dtype=torch.bool, device=x.device)
    train_groups[inv[train_idx]] = True
    return train_groups[inv[test_idx]]
