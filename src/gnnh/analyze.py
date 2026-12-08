"""Tables, paired bootstrap comparisons and hypothesis verdicts, exactly as fixed in PROTOCOL.md.

    python -m gnnh.analyze            # writes results/summary/{models.csv, comparisons.csv, report.md, scores.png}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATASETS, N_SPLITS
from .models import ALL_MODELS, SPECIALISED, STANDARD
from .sweep import EVAL_SEEDS, RESULTS

SUMMARY = RESULTS.parent / "summary"
TOL = 0.01
N_BOOT = 10_000
BOOT_SEED = 0
GNNS = STANDARD + SPECIALISED
HETERO = [d for d, v in DATASETS.items() if v[2] == "heterophilous"]
N_FULL = N_SPLITS * len(EVAL_SEEDS)


def load_eval(dataset: str) -> pd.DataFrame:
    rows = [json.loads(p.read_text()) for p in (RESULTS / dataset / "eval").glob("*/*.json")]
    return pd.DataFrame(rows)


def complete_models(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    counts = df.groupby("model").size()
    return [m for m in ALL_MODELS if counts.get(m, 0) == N_FULL]


def split_means(df: pd.DataFrame, model: str, col: str) -> np.ndarray:
    """Per-split mean over seeds, ordered by split index."""
    return df[df.model == model].groupby("split")[col].mean().sort_index().to_numpy()


def bootstrap(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    if lo >= -TOL and hi <= TOL:
        outcome = "Equal"
    elif lo > 0:
        outcome = "A better"
    elif hi < 0:
        outcome = "B better"
    else:
        outcome = "Inconclusive"
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "outcome": outcome}


def best_by_val(df: pd.DataFrame, models: list[str]) -> str | None:
    models = [m for m in models if m in complete_models(df)]
    if not models:
        return None
    return max(models, key=lambda m: df[df.model == m].val.mean())


def analyse_dataset(name: str, df: pd.DataFrame):
    done = complete_models(df)
    model_rows, comps = [], []
    for m in done:
        sub = df[df.model == m]
        sm = split_means(df, m, "test")
        model_rows.append({
            "dataset": name, "model": m, "metric": sub.metric.iloc[0], "runs": len(sub),
            "test_mean": sub.test.mean(), "test_std": sub.test.std(),
            "val_mean": sub.val.mean(),
            "test_unseen_mean": sub.test_unseen.mean(),
            "test_splits_0_2": sm[:3].mean(), "test_splits_3_9": sm[3:].mean(),
            "n_params": int(sub.n_params.iloc[0]), "runtime_s_mean": sub.runtime_s.mean(),
            "best_epoch_mean": sub.best_epoch.mean(), "trial": int(sub.trial.iloc[0]),
        })

    def compare(label, a, b, col="test"):
        if a is None or b is None or a not in done or b not in done:
            return None
        r = {"dataset": name, "comparison": label, "A": a, "B": b, "score": col,
             **bootstrap(split_means(df, a, col), split_means(df, b, col))}
        comps.append(r)
        return r

    ver = {}
    if set(GNNS + ["mlp"]) <= set(done):
        best_std, best_spec = best_by_val(df, STANDARD), best_by_val(df, SPECIALISED)
        best_gnn, best_all = best_by_val(df, GNNS), best_by_val(df, ALL_MODELS)
        ver["H1"] = compare("H1: best specialised vs best standard", best_spec, best_std)
        ver["H2"] = compare("H2: MLP vs best GNN", "mlp", best_gnn)
        if name == "amazon-ratings":
            ver["H2"] = compare("H2: MLP vs best GNN (feature-unseen subset)", "mlp", best_gnn, "test_unseen")
        h3 = compare("H3: GAT-sep vs GAT", "gatsep", "gat")
        compare("H3 support: SAGE vs GCN", "sage", "gcn")
        G = df[df.model == "gat"].test.mean()
        S = df[df.model == "gatsep"].test.mean()
        M = df[df.model == best_all].test.mean()
        if M - G < TOL:
            h3_status = "N/A"
        elif h3["outcome"] == "Inconclusive":
            h3_status = "Inconclusive"
        elif h3["outcome"] == "A better" and (S - G) >= 0.5 * (M - G):
            h3_status = "Meets"
        else:
            h3_status = "Fails"
        ver["H3"] = {"status": h3_status, "S_minus_G": S - G, "M_minus_G": M - G, "best_model": best_all}
        ver["selected"] = {"best standard": best_std, "best specialised": best_spec,
                           "best GNN": best_gnn, "best model": best_all}
    return model_rows, comps, ver


def overall(per_ds: dict) -> dict:
    ds = [d for d in HETERO if per_ds.get(d)]
    n = len(ds)
    h1 = [per_ds[d]["H1"]["outcome"] for d in ds]
    h2 = [per_ds[d]["H2"]["outcome"] for d in ds]
    h3 = [per_ds[d]["H3"]["status"] for d in ds]
    # H1: A = specialised. "Equal or worse" = Equal or B better.
    if sum(o in ("Equal", "B better") for o in h1) >= 2:
        v1 = "Supported"
    elif sum(o == "A better" for o in h1) >= 2:
        v1 = "Rejected"
    else:
        v1 = "Inconclusive"
    # H2: A = MLP. Competitive = Equal or A better.
    if any(o in ("Equal", "A better") for o in h2):
        v2 = "Supported"
    elif n == 3 and all(o == "B better" for o in h2):
        v2 = "Rejected"
    else:
        v2 = "Inconclusive"
    if h3.count("Meets") >= 2:
        v3 = "Supported"
    elif h3.count("Fails") >= 2:
        v3 = "Rejected"
    else:
        v3 = "Inconclusive"
    tag = "" if n == 3 else f" (partial: {n}/3 heterophilous datasets)"
    return {"datasets": ds, "H1": v1 + tag, "H2": v2 + tag, "H3": v3 + tag,
            "per_dataset": {"H1": h1, "H2": h2, "H3": h3}}


def plot(models: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = list(dict.fromkeys(models.dataset))
    fig, axes = plt.subplots(1, len(ds), figsize=(4 * len(ds), 3.6), squeeze=False)
    for ax, d in zip(axes[0], ds):
        sub = models[models.dataset == d].set_index("model").reindex([m for m in ALL_MODELS if m in set(models[models.dataset == d].model)])
        colors = ["#888888" if m == "mlp" else "#2a6fdb" if m in STANDARD else "#e07b00" for m in sub.index]
        ax.bar(sub.index, sub.test_mean, yerr=sub.test_std, color=colors, capsize=3)
        lo = (sub.test_mean - sub.test_std).min()
        ax.set_ylim(max(0, lo - 0.05), min(1, (sub.test_mean + sub.test_std).max() + 0.02))
        ax.set_title(f"{d} ({sub.metric.iloc[0]})")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Test score, mean ± std over 10 splits × 3 seeds (grey MLP, blue standard, orange specialised)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def fmt(x):
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    all_models, all_comps, per_ds = [], [], {}
    for d in DATASETS:
        df = load_eval(d)
        if df.empty:
            continue
        mr, cr, ver = analyse_dataset(d, df)
        all_models += mr
        all_comps += cr
        per_ds[d] = ver
    if not all_models:
        print("no complete evaluations yet")
        return
    models = pd.DataFrame(all_models)
    comps = pd.DataFrame(all_comps)
    models.to_csv(SUMMARY / "models.csv", index=False)
    comps.to_csv(SUMMARY / "comparisons.csv", index=False)
    ov = overall(per_ds)
    plot(models, SUMMARY / "scores.png")

    lines = ["# Results summary (generated by `python -m gnnh.analyze`)", "",
             f"Bootstrap: {N_BOOT} resamples of 10 per-split paired differences, 95% percentile CI, tol = {TOL}.", "",
             "## Hypothesis verdicts", "",
             f"- **H1** (standard parity): {ov['H1']}  per dataset: {ov['per_dataset']['H1']}",
             f"- **H2** (graph necessity): {ov['H2']}  per dataset: {ov['per_dataset']['H2']}",
             f"- **H3** (ego/neighbour separation): {ov['H3']}  per dataset: {ov['per_dataset']['H3']}",
             f"- heterophilous datasets included: {ov['datasets']}", "",
             "## Models (test mean ± std over 30 runs)", "", models.to_markdown(index=False, floatfmt=".4f"), "",
             "## Paired comparisons (A − B)", ""]
    if not comps.empty:
        lines.append(comps.to_markdown(index=False, floatfmt=".4f"))
    lines += ["", "## Selection and H3 details per dataset", ""]
    for d, v in per_ds.items():
        if v:
            lines.append(f"- **{d}**: selected {v['selected']}; H3 {{" +
                         ", ".join(f"{k}: {fmt(x)}" for k, x in v['H3'].items()) + "}")
    (SUMMARY / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))
    print(f"\nwritten to {SUMMARY}")


if __name__ == "__main__":
    main()
