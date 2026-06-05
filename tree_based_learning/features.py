import polars as pl


def add_v3_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        emp_title_present=pl.col("emp_title").is_not_null().cast(pl.Int8),
        credit_history_length=(
            pl.col("issue_d") - pl.col("earliest_cr_line")
        ).dt.total_days()
        / 30.0,
    )


if __name__ == "__main__":
    import logging
    from pathlib import Path

    from tree_based_learning.data import load_modeling_frame, Inventory

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
    df = load_modeling_frame(
        Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
    )
    df = add_v3_features(df)
    print(df.columns)
