"""Seven models: MLP, GCN, SAGE, GAT, GAT-sep (shared skeleton) and the original-design FAGCN, GPR-GNN."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import FAConv, GATConv, GCNConv, SAGEConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm

STANDARD = ["gcn", "sage", "gat", "gatsep"]
SPECIALISED = ["fagcn", "gprgnn"]
ALL_MODELS = ["mlp", *STANDARD, *SPECIALISED]


# ---------------------------------------------------------------- shared skeleton layers
class LinearLayer(nn.Module):
    def __init__(self, h, **_):
        super().__init__()
        self.lin = nn.Linear(h, h)

    def forward(self, x, edge_index):
        return self.lin(x)


class GCNLayer(nn.Module):
    def __init__(self, h, **_):
        super().__init__()
        self.conv = GCNConv(h, h, cached=True)  # full-batch, single fixed graph

    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class SAGELayer(nn.Module):
    def __init__(self, h, **_):
        super().__init__()
        self.conv = SAGEConv(h, h, aggr="mean", root_weight=True)

    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class GATLayer(nn.Module):
    def __init__(self, h, heads, **_):
        super().__init__()
        self.conv = GATConv(h, h // heads, heads=heads, concat=True, add_self_loops=True)

    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class GATSepLayer(nn.Module):
    """Attention over neighbours only; ego and neighbour representations kept separate, then combined."""

    def __init__(self, h, heads, **_):
        super().__init__()
        self.conv = GATConv(h, h // heads, heads=heads, concat=True, add_self_loops=False)
        self.combine = nn.Linear(2 * h, h)

    def forward(self, x, edge_index):
        return self.combine(torch.cat([x, self.conv(x, edge_index)], dim=-1))


LAYERS = {"mlp": LinearLayer, "gcn": GCNLayer, "sage": SAGELayer, "gat": GATLayer, "gatsep": GATSepLayer}


class Skeleton(nn.Module):
    """Linear -> L x [LN -> layer -> GELU -> Dropout -> +residual] -> LN -> Linear."""

    def __init__(self, kind, in_dim, n_cls, hidden, layers, dropout, heads=None):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.layers = nn.ModuleList(LAYERS[kind](hidden, heads=heads) for _ in range(layers))
        self.out_norm = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, n_cls)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.inp(x)
        for norm, layer in zip(self.norms, self.layers):
            h = layer(norm(x), edge_index)
            x = x + F.dropout(F.gelu(h), self.dropout, self.training)
        return self.out(self.out_norm(x))


# ---------------------------------------------------------------- specialised, original designs
class FAGCN(nn.Module):
    """Bo et al. 2021: input projection, L FAConv layers with eps-connection to the initial representation."""

    def __init__(self, in_dim, n_cls, hidden, layers_fa, dropout, eps):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList(FAConv(hidden, eps=eps, dropout=dropout) for _ in range(layers_fa))
        self.out = nn.Linear(hidden, n_cls)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.inp(x))
        x = F.dropout(x, self.dropout, self.training)
        raw = x
        for conv in self.convs:
            x = conv(x, raw, edge_index)
        x = F.dropout(x, self.dropout, self.training)
        return self.out(x)


class GPRGNN(nn.Module):
    """Chien et al. 2021: 2-layer MLP, then K-step propagation with learnable weights initialised as PPR(alpha)."""

    def __init__(self, in_dim, n_cls, hidden, dropout, K, alpha, dprate):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, n_cls)
        gamma = alpha * (1 - alpha) ** torch.arange(K + 1, dtype=torch.float)
        gamma[-1] = (1 - alpha) ** K
        self.gamma = nn.Parameter(gamma)
        self.K, self.dropout, self.dprate = K, dropout, dprate
        self._norm = None

    def forward(self, x, edge_index):
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, self.dropout, self.training)
        x = self.lin2(x)
        x = F.dropout(x, self.dprate, self.training)
        if self._norm is None:
            self._norm = gcn_norm(edge_index, num_nodes=x.size(0), add_self_loops=True)
        ei, w = self._norm
        out = self.gamma[0] * x
        for k in range(1, self.K + 1):
            x = torch.zeros_like(x).index_add_(0, ei[1], x[ei[0]] * w.unsqueeze(-1))
            out = out + self.gamma[k] * x
        return out


def build(model: str, in_dim: int, n_cls: int, cfg: dict) -> nn.Module:
    if model in LAYERS:
        return Skeleton(model, in_dim, n_cls, cfg["hidden"], cfg["layers"], cfg["dropout"], cfg.get("heads"))
    if model == "fagcn":
        return FAGCN(in_dim, n_cls, cfg["hidden"], cfg["layers_fa"], cfg["dropout"], cfg["eps"])
    if model == "gprgnn":
        return GPRGNN(in_dim, n_cls, cfg["hidden"], cfg["dropout"], cfg["K"], cfg["alpha"], cfg["dprate"])
    raise ValueError(model)


def no_decay_params(model: nn.Module) -> set[str]:
    """GPR-GNN's propagation weights are not weight-decayed (as in the original implementation)."""
    return {"gamma"} if isinstance(model, GPRGNN) else set()
