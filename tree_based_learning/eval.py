from typing import Callable
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import polars as pl
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    average_precision_score,
    log_loss,
)

from tree_based_learning.models import ModelArtifact


EVAL_METRICS: Mapping[str, Callable[[np.ndarray, np.ndarray], float]] = (
    MappingProxyType(
        {
            "roc_auc": roc_auc_score,
            "pr_auc": average_precision_score,
            "brier_score": brier_score_loss,
            "log_loss": log_loss,
        }
    )
)


def evaluate(
    artifact: ModelArtifact,
    eval_df: pl.DataFrame,
    target_col: str = "default",
    metrics: Mapping[str, Callable[[np.ndarray, np.ndarray], float]] = EVAL_METRICS,
) -> dict[str, float]:

    preds = artifact.predict_proba(eval_df)
    y = eval_df[target_col].to_numpy()

    report = {}
    for metric_name, metric_fun in metrics.items():
        report[metric_name] = float(metric_fun(y, preds))

    return report


def baseline_metrics(y: np.ndarray) -> dict[str, float]:
    """
    Metrics for the trivial 'predict the positive rate' model.

    arg y is binary array of target labels
    """
    p = float(y.mean())
    return {
        "positive_rate": p,
        "roc_auc": 0.5,
        "pr_auc": p,
        "brier_score": p * (1 - p),
        "log_loss": float(-(p * np.log(p) + (1 - p) * np.log(1 - p))),
    }


def compare(
    artifacts: list[ModelArtifact],
    eval_df: pl.DataFrame,
    target_col: str = "default",
    metrics: Mapping[str, Callable[[np.ndarray, np.ndarray], float]] = EVAL_METRICS,
) -> pl.DataFrame:
    data = []
    for artifact in artifacts:
        report = evaluate(artifact, eval_df, target_col, metrics)
        data.append({"name": artifact.name, "n_eval": len(eval_df), **report})
    return pl.DataFrame(data, orient="row").select("name", "n_eval", *metrics.keys())


if __name__ == "__main__":
    import logging
    from pathlib import Path
    from datetime import date

    from tree_based_learning.data import load_modeling_frame, split_by_time, Inventory
    from tree_based_learning.models import train_lr, train_lgbm

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
    df = load_modeling_frame(
        Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
    )
    train_end = date(2016, 1, 1)
    val_end = date(2017, 1, 1)
    train_df, eval_df, test_df = split_by_time(df, train_end, val_end)

    features = inv.features_for("v1")

    lr = train_lr("lr_v1", train_df, "default", features, inv)
    lgbm = train_lgbm("lgbm_v1", train_df, "default", features, inv, eval_df=eval_df)

    features = inv.features_for("v2")

    lr2 = train_lr("lr_v2", train_df, "default", features, inv)
    lgbm2 = train_lgbm("lgbm_v2", train_df, "default", features, inv, eval_df=eval_df)

    print("Train baseline:", baseline_metrics(train_df["default"].to_numpy()))
    print("Eval baseline: ", baseline_metrics(eval_df["default"].to_numpy()))

    comp_df = compare([lr, lr2, lgbm, lgbm2], eval_df)

    print(comp_df)
