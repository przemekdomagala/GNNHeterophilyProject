"""The 20 random-search configurations per model. Shared parameters come from one fixed seed."""
from __future__ import annotations

import zlib

import numpy as np

N_TRIALS = 20
SEARCH_SEED = 0


def _shared(rng: np.random.Generator) -> dict:
    return {
        "lr": float(10 ** rng.uniform(-4, -2)),
        "hidden": int(rng.choice([64, 128, 256, 512])),
        "dropout": float(rng.uniform(0.0, 0.6)),
        "layers": int(rng.choice([1, 2, 3, 4, 5])),
        "wd": float(rng.choice([0.0, 1e-4, 1e-3, 1e-2])),
    }


def configs(model: str) -> list[dict]:
    shared_rng = np.random.default_rng(SEARCH_SEED)  # identical shared stream for every model
    own_rng = np.random.default_rng([SEARCH_SEED, zlib.crc32(model.encode())])  # model-specific stream
    out = []
    for _ in range(N_TRIALS):
        cfg = _shared(shared_rng)
        if model in ("gat", "gatsep"):
            cfg["heads"] = int(own_rng.choice([4, 8]))
        elif model == "gprgnn":
            del cfg["layers"]  # fixed 2-layer MLP; L unused, so it is not logged
            cfg["K"] = int(own_rng.choice([5, 10, 20]))
            cfg["alpha"] = float(own_rng.choice([0.1, 0.2, 0.5, 0.9]))
            cfg["dprate"] = float(own_rng.uniform(0.0, 0.6))
        elif model == "fagcn":
            del cfg["layers"]  # replaced by layers_fa
            cfg["eps"] = float(own_rng.uniform(0.1, 0.5))
            cfg["layers_fa"] = int(own_rng.choice([2, 4, 6, 8]))
        out.append(cfg)
    return out
