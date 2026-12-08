"""Resumable, parallel tuning + final evaluation.

Every run is saved as its own JSON file the moment it finishes (atomic write). Re-running the same
command skips finished runs, so a crash or a manual stop loses at most the runs in progress.

    python -m gnnh.sweep --dataset roman-empire --workers 3
    python -m gnnh.sweep --dataset minesweeper --models gat gatsep --stage tune --only-trial 0   # profiling
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .data import DATASETS, N_SPLITS
from .models import ALL_MODELS
from .search import N_TRIALS, configs

RESULTS = Path(__file__).resolve().parents[2] / "results" / "runs"
TUNE_SPLITS = [0, 1, 2]
TUNE_SEED = 0
EVAL_SEEDS = [0, 1, 2]

_GRAPH_CACHE = {}


def _path(dataset, stage, model, name) -> Path:
    return RESULTS / dataset / stage / model / f"{name}.json"


def _write_atomic(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def _job(dataset, model, cfg, split, seed, out_path, extra):
    from .data import load
    from .train import run

    if dataset not in _GRAPH_CACHE:
        _GRAPH_CACHE[dataset] = load(dataset)
    res = run(_GRAPH_CACHE[dataset], model, cfg, split, seed)
    res.update(extra)
    _write_atomic(Path(out_path), res)
    return out_path, res["runtime_s"]


def _execute(jobs, workers):
    jobs = [j for j in jobs if not Path(j[5]).exists()]
    if not jobs:
        return 0
    print(f"  {len(jobs)} runs to do with {workers} worker(s)", flush=True)
    failed = 0
    t0 = time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(_job, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                _, rt = f.result()
                if i % 10 == 0 or i == len(jobs):
                    el = time.time() - t0
                    print(f"  [{i}/{len(jobs)}] elapsed {el/60:.1f} min, eta {el/i*(len(jobs)-i)/60:.1f} min", flush=True)
            except Exception:
                failed += 1
                print(f"  FAILED {j[1]} split={j[3]} seed={j[4]}:\n{traceback.format_exc()}", flush=True)
    return failed


def select_best(dataset, model) -> dict | None:
    """Best trial = highest mean validation score over the tuning splits (seed 0). None if tuning incomplete."""
    scores = []
    for t in range(N_TRIALS):
        vals = []
        for s in TUNE_SPLITS:
            p = _path(dataset, "tune", model, f"t{t:02d}_s{s}_r{TUNE_SEED}")
            if not p.exists():
                return None
            vals.append(json.loads(p.read_text())["val"])
        scores.append(np.mean(vals))
    t_best = int(np.argmax(scores))
    best = {"model": model, "trial": t_best, "mean_val": float(scores[t_best]),
            "config": configs(model)[t_best], "all_trial_mean_val": [float(v) for v in scores]}
    _write_atomic(RESULTS / dataset / "best" / f"{model}.json", best)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--stage", choices=["tune", "eval", "all"], default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only-trial", type=int, default=None, help="run a single trial (for profiling)")
    a = ap.parse_args(argv)

    failed = 0
    if a.stage in ("tune", "all"):
        print(f"[{a.dataset}] tuning", flush=True)
        jobs = []
        trials = [a.only_trial] if a.only_trial is not None else range(N_TRIALS)
        for t in trials:  # trial-major order: every model progresses evenly
            for m in a.models:
                cfg = configs(m)[t]
                for s in TUNE_SPLITS:
                    jobs.append((a.dataset, m, cfg, s, TUNE_SEED,
                                 str(_path(a.dataset, "tune", m, f"t{t:02d}_s{s}_r{TUNE_SEED}")),
                                 {"stage": "tune", "trial": t}))
        failed += _execute(jobs, a.workers)

    if a.stage in ("eval", "all") and a.only_trial is None:
        print(f"[{a.dataset}] final evaluation", flush=True)
        jobs = []
        for m in a.models:
            best = select_best(a.dataset, m)
            if best is None:
                print(f"  {m}: tuning incomplete, skipping evaluation")
                continue
            for s in range(N_SPLITS):
                for r in EVAL_SEEDS:
                    jobs.append((a.dataset, m, best["config"], s, r,
                                 str(_path(a.dataset, "eval", m, f"s{s}_r{r}")),
                                 {"stage": "eval", "trial": best["trial"]}))
        failed += _execute(jobs, a.workers)

    print(f"[{a.dataset}] done, {failed} failed run(s)" + (" -- rerun the same command to retry" if failed else ""))


if __name__ == "__main__":
    main()
