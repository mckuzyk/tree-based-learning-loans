import logging
from datetime import date
from pathlib import Path

import mlflow
import polars as pl

from tree_based_learning.data import load_modeling_frame, split_by_time, Inventory
from tree_based_learning.models import train_lr
from tree_based_learning.tracking import run_experiment
from tree_based_learning.eval import compare, baseline_metrics


logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)

TRAIN_START = date(2014, 1, 1)
TRAIN_END = date(2016, 1, 1)
VAL_END = date(2017, 1, 1)


mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tree_based_learning")


inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
df = load_modeling_frame(
    Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
)


train_df, val_df, _ = split_by_time(df, TRAIN_END, VAL_END)
train_df = train_df.filter(pl.col("issue_d") >= TRAIN_START)

artifacts = []
for name, fset, train_fn in [
    ("lr_v1_restricted", "v1_restricted", train_lr),
    ("lr_v2_restricted", "v2_restricted", train_lr),
]:
    artifact, _, _ = run_experiment(name, fset, train_fn, train_df, val_df, inv)
    artifacts.append(artifact)

print("\n--- Val comparison ---")
print(compare(artifacts, val_df))
print("\n--- Val baseline ---")
print(baseline_metrics(val_df["default"].to_numpy()))
