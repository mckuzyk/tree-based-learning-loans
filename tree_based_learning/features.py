import polars as pl


def add_v3_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        emp_title_present=pl.col("emp_title").is_not_null().cast(pl.Int8),
        credit_history_length=(
            pl.col("issue_d") - pl.col("earliest_cr_line")
        ).dt.total_days()
        / 30.0,
    )
