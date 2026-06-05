import logging
from pathlib import Path
from datetime import date

import mlflow

from tree_based_learning.data import load_modeling_frame, split_by_time, Inventory
from tree_based_learning.features import add_v3_features
from tree_based_learning.models import train_lr, train_lgbm
from tree_based_learning.tracking import run_experiment
from tree_based_learning.eval import compare, baseline_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tree_based_learning")

inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
df = load_modeling_frame(
    Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
)
df = add_v3_features(df)
train_df, val_df, _ = split_by_time(df, date(2016, 1, 1), date(2017, 1, 1))

artifacts = []
for name, fset, train_fn in [
    ("lr_v1", "v1", train_lr),
    ("lgbm_v1", "v1", train_lgbm),
    ("lr_v2", "v2", train_lr),
    ("lgbm_v2", "v2", train_lgbm),
    ("lr_v3", "v3", train_lr),
    ("lgbm_v3", "v3", train_lgbm),
]:
    artifact, _, _ = run_experiment(name, fset, train_fn, train_df, val_df, inv)
    artifacts.append(artifact)

print("\n--- Val comparison ---")
print(compare(artifacts, val_df))
print("\n--- Val baseline ---")
print(baseline_metrics(val_df["default"].to_numpy()))
