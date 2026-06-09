from typing import Callable, Mapping
import logging

import numpy as np
from sklearn.metrics import roc_auc_score
import polars as pl
from tqdm import tqdm

from tree_based_learning.eval import EVAL_METRICS


def bootstrap_auc_diff(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """
    Args
    ----
    y: true labels
    p_a: probability from first model
    p_b: probability from second model
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    for i in tqdm(range(n_bootstrap), total=n_bootstrap):
        idx = rng.integers(0, n, size=n)
        diffs[i] = roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx])
    return diffs


def bootstrap_metrics(
    y: np.ndarray,
    predictions: dict[str, np.ndarray],
    metrics: Mapping[str, Callable] = EVAL_METRICS,
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """Bootstrap each (model, metric) using shared resamples.

    Returns: {model_name: {metric_name: array of length n_bootstrap}}
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = {m: {k: np.empty(n_bootstrap) for k in metrics} for m in predictions}

    for i in tqdm(range(n_bootstrap), total=n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_boot = y[idx]
        for model_name, preds in predictions.items():
            p_boot = preds[idx]
            for metric_name, metric_fn in metrics.items():
                samples[model_name][metric_name][i] = metric_fn(y_boot, p_boot)

    return samples


def summarize_bootstrap(
    samples: dict[str, dict[str, np.ndarray]],
    ci: float = 0.95,
) -> pl.DataFrame:
    alpha = (1 - ci) / 2
    rows = []
    for model_name, by_metric in samples.items():
        for metric_name, arr in by_metric.items():
            rows.append(
                {
                    "model": model_name,
                    "metric": metric_name,
                    "mean": arr.mean().item(),
                    "ci_low": np.quantile(arr, alpha).item(),
                    "ci_high": np.quantile(arr, 1 - alpha).item(),
                }
            )
    return pl.DataFrame(rows)


if __name__ == "__main__":
    from pathlib import Path
    import logging
    from datetime import date

    import mlflow
    import matplotlib.pyplot as plt

    from tree_based_learning.persistence import load_artifact
    from tree_based_learning.data import load_modeling_frame, split_by_time, Inventory
    from tree_based_learning.features import add_v3_features
    from tree_based_learning.eval import baseline_metrics

    rc = Path().home() / ".config/matplotlib/matplotlibrc_6color"
    if rc.exists():
        plt.style.use(rc)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    ################### Load data ########################
    inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
    df = load_modeling_frame(
        Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
    )
    df = add_v3_features(df)
    train_df, val_df, _ = split_by_time(df, date(2016, 1, 1), date(2017, 1, 1))

    ################### Load models ########################
    run_id_lr_v1 = "a23cb6ba9c3540ddabc5e0643eb69e32"
    run_id_lr_v2 = "4b27904bcc544459ab23d8d41d7b59d4"
    run_id_lr_v3 = "ec4b0e2e42ec436d9f692e2523fd6838"

    run_id_lgbm_v1 = "2a2c3f3c234f4e7fad63b1bcf8dac81d"
    run_id_lgbm_v2 = "65dde2b133d6407eb55c1d41d09ee597"
    run_id_lgbm_v3 = "5cd34e08654645dfaaf83ca4c9898d9d"

    run_ids = {
        "lr_v1": "a23cb6ba9c3540ddabc5e0643eb69e32",
        "lr_v2": "4b27904bcc544459ab23d8d41d7b59d4",
        "lr_v3": "ec4b0e2e42ec436d9f692e2523fd6838",
        "lgbm_v1": "2a2c3f3c234f4e7fad63b1bcf8dac81d",
        "lgbm_v2": "65dde2b133d6407eb55c1d41d09ee597",
        "lgbm_v3": "5cd34e08654645dfaaf83ca4c9898d9d",
    }

    model_artifacts = {}
    for model_name, run_id in run_ids.items():
        local_path = mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="model"
        )
        model_artifacts[model_name] = load_artifact(Path(local_path))

    ######################## Bootstrap ###############################
    predictions = {
        model_name: artifact.predict_proba(val_df)
        for model_name, artifact in model_artifacts.items()
    }

    y = val_df["default"].to_numpy()
    baselines = baseline_metrics(y)
    samples = bootstrap_metrics(y, predictions)

    pl.Config.set_tbl_rows(25)
    df = summarize_bootstrap(samples)
    print(df)

    diffs1 = samples["lr_v1"]["roc_auc"] - samples["lr_v2"]["roc_auc"]
    diffs2 = samples["lr_v3"]["roc_auc"] - samples["lr_v2"]["roc_auc"]

    ############################# Plots ################################
    counts_blue, bins_blue = np.histogram(diffs1, bins=50)
    counts_orange, bins_orange = np.histogram(diffs2, bins=50)

    fig, ax = plt.subplots(1, 1)

    ax.bar(
        bins_blue[:-1],
        counts_blue / counts_blue.max(),
        width=np.diff(bins_blue),
        align="edge",
        alpha=0.7,
        label="v1 − v2 (LC grade)",
    )
    ax.bar(
        bins_orange[:-1],
        counts_orange / counts_orange.max(),
        width=np.diff(bins_orange),
        align="edge",
        alpha=0.7,
        label="v3 − v2 (engineered)",
    )
    ax.axvline(0, color="black", linewidth=1)
    ax.set_yticks([])
    ax.set_xlabel("Δ ROC AUC (1000 bootstrap samples)")
    ax.legend()

    metrics_to_plot = ["roc_auc", "pr_auc", "brier_score", "log_loss"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 6), sharey=True)

    for ax, metric in zip(axes, metrics_to_plot):
        sub = df.filter(pl.col("metric") == metric)
        y_pos = list(range(len(sub)))

        ax.errorbar(
            x=sub["mean"],
            y=y_pos,
            xerr=[sub["mean"] - sub["ci_low"], sub["ci_high"] - sub["mean"]],
            fmt="o",
            color="black",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["model"])
        ax.set_title(metric)
        ax.axvline(baselines[metric], color="red")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=True)

    for col, metric in enumerate(metrics_to_plot):
        sub = df.filter(pl.col("metric") == metric)
        y_pos = list(range(len(sub)))
        baseline = baselines[metric]

        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        # Bottom panel first — establishes the xlim we'll shade in the top panel
        ax_bot.errorbar(
            x=sub["mean"],
            y=y_pos,
            xerr=[sub["mean"] - sub["ci_low"], sub["ci_high"] - sub["mean"]],
            fmt="o",
            color="black",
        )
        ax_bot.set_yticks(y_pos)
        ax_bot.set_yticklabels(sub["model"])

        # Top panel: shaded zoom region + baseline + model points
        bot_xlo, bot_xhi = ax_bot.get_xlim()
        ax_top.axvspan(bot_xlo, bot_xhi, alpha=0.15, color="gray", zorder=0)
        ax_top.errorbar(
            x=sub["mean"],
            y=y_pos,
            xerr=[sub["mean"] - sub["ci_low"], sub["ci_high"] - sub["mean"]],
            fmt="o",
            color="black",
        )
        ax_top.axvline(baseline, color="red", linewidth=1)
        ax_top.set_yticks(y_pos)
        ax_top.set_yticklabels(sub["model"])
        ax_top.set_title(metric)

        ax_top.axvspan(bot_xlo, bot_xhi, alpha=0.15, color="gray", zorder=0)
        ax_top.axvline(bot_xlo, color="gray", linewidth=0.5, zorder=0)
        ax_top.axvline(bot_xhi, color="gray", linewidth=0.5, zorder=0)

    plt.tight_layout()

    plt.show()
