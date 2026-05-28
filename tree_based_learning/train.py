from pathlib import Path
import logging

import polars as pl

from tree_based_learning.models import train_lr, train_lgbm
from tree_based_learning.data import Inventory, load_modeling_frame


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
    df = load_modeling_frame(
        Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
    )

    df = df.filter(pl.col("issue_d").dt.year().is_in((2014, 2015)))

    features = inv.features_for("v1")
    target = "default"
    #    target = inv.target_for("v1")
    #    print(df.select(target))

    ma = train_lr(df, target, features, inv)
    ma2 = train_lgbm(df, target, features, inv)
