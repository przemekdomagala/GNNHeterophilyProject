"""One training run: (dataset, model, config, split, seed) -> metrics dict."""
from __future__ import annotations

import platform
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric
from sklearn.metrics import roc_auc_score

from .data import Graph, scale_train_only, twin_mask
from .models import build, no_decay_params

MAX_EPOCHS = 1000
PATIENCE = 100


def _score(metric: str, logits: torch.Tensor, y: torch.Tensor) -> float:
    if len(y) == 0:
        return float("nan")
    if metric == "acc":
        return (logits.argmax(-1) == y).float().mean().item()
    prob = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    yy = y.cpu().numpy()
    if len(np.unique(yy)) < 2:
        return float("nan")
    return float(roc_auc_score(yy, prob))


def run(g: Graph, model_name: str, cfg: dict, split: int, seed: int, device: str = "cuda") -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va, te = (t.to(device) for t in g.splits[split])
    x_raw = g.x.to(device)
    x = scale_train_only(x_raw, tr)
    y = g.y.to(device)
    ei = g.edge_index.to(device)
    unseen = ~twin_mask(x_raw, tr, te)  # evaluation only
    te_unseen = te[unseen]

    model = build(model_name, x.size(1), g.num_classes, cfg).to(device)
    nd = no_decay_params(model)
    params = [
        {"params": [p for n, p in model.named_parameters() if n not in nd], "weight_decay": cfg["wd"]},
        {"params": [p for n, p in model.named_parameters() if n in nd], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=cfg["lr"])

    best = {"val": -float("inf")}
    bad = 0
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad()
        out = model(x, ei)
        loss = F.cross_entropy(out[tr], y[tr])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(x, ei)
        val = _score(g.metric, out[va], y[va])
        if val > best["val"]:
            best = {
                "val": val,
                "epoch": epoch,
                "train": _score(g.metric, out[tr], y[tr]),
                "test": _score(g.metric, out[te], y[te]),
                "test_unseen": _score(g.metric, out[te_unseen], y[te_unseen]),
            }
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if device == "cuda":
        torch.cuda.synchronize()

    return {
        "dataset": g.name,
        "model": model_name,
        "split": split,
        "seed": seed,
        "config": cfg,
        "metric": g.metric,
        "best_epoch": best["epoch"],
        "epochs_run": epoch,
        "train": best["train"],
        "val": best["val"],
        "test": best["test"],
        "test_unseen": best["test_unseen"],
        "n_test_unseen": int(unseen.sum()),
        "n_test": int(len(te)),
        "n_params": sum(p.numel() for p in model.parameters()),
        "runtime_s": round(time.time() - t0, 3),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "versions": {
            "torch": torch.__version__,
            "pyg": torch_geometric.__version__,
            "python": platform.python_version(),
        },
    }
