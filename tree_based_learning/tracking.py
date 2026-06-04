from typing import Callable
import mlflow
import subprocess

import polars as pl

from tree_based_learning.data import Inventory
from tree_based_learning.models import ModelArtifact
from tree_based_learning.eval import evaluate


def git_state() -> dict:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]).strip())
    return {"git_sha": sha[:8], "git_dirty": str(dirty).lower()}


def run_experiment(
    name: str,
    feature_set: str,
    train_fn: Callable,
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    inventory: Inventory,
    target_col: str = "default",
    model_kwargs: dict | None = None,
) -> tuple[ModelArtifact, dict[str, float]]:
    with mlflow.start_run(run_name=name):
        mlflow.set_tags(git_state())
        mlflow.log_params({"feature_set": feature_set, **(model_kwargs or {})})
        artifact = train_fn(
            name=name,
            train_df=train_df,
            target_col=target_col,
            features=inventory.features_for(feature_set),
            inventory=inventory,
            eval_df=val_df,
        )
        metrics = evaluate(artifact, val_df, target_col)
        mlflow.log_metrics(metrics)
        return artifact, metrics
