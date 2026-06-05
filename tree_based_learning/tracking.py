from pathlib import Path
import logging
from typing import Callable
import mlflow
import subprocess
import tempfile

import polars as pl

from tree_based_learning.data import Inventory
from tree_based_learning.models import ModelArtifact
from tree_based_learning.eval import evaluate
from tree_based_learning.persistence import save_artifact


logger = logging.getLogger(__name__)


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
    logger.info(f"Starting experiment {name}")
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

        train_metrics = evaluate(artifact, train_df, target_col)
        val_metrics = evaluate(artifact, val_df, target_col)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})

        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "model"
            save_artifact(artifact, save_path)
            mlflow.log_artifacts(str(save_path), artifact_path="model")

        return artifact, train_metrics, val_metrics
