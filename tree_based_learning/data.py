from dataclasses import dataclass
from datetime import date
import logging
from pathlib import Path
import polars as pl


logger = logging.getLogger(__name__)

DATE_COLUMNS = [
    "issue_d",
    "earliest_cr_line",
    "sec_app_earliest_cr_line",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "debt_settlement_flag_date",
    "settlement_date",
]
TERMINAL_STATUSES = {"Fully Paid", "Charged Off"}


@dataclass(frozen=True)
class Inventory:
    """
    Maintained inventory of data columns, their roles, and which model versions
    are using which features and targets.
    """

    df: pl.DataFrame

    @classmethod
    def from_csv(cls, path: Path) -> "Inventory":
        inv = pl.read_csv(path)
        required = {"name", "source", "role", "keep_v1", "keep_v2", "keep_v3"}
        missing = required - set(inv.columns)
        if missing:
            raise ValueError(f"Inventory missing columns: {missing}")
        return cls(df=inv)

    def columns_to_load(self) -> list[str]:
        return self.df.filter((pl.col("role") != "drop") & (pl.col("source") == "raw"))[
            "name"
        ].to_list()

    def features_for(self, version: str) -> list[str]:
        col = f"keep_{version}"
        if col not in self.df.columns:
            raise ValueError(f"No {col} column in inventory")
        return self.df.filter((pl.col("role") == "feature") & (pl.col(col) == "y"))[
            "name"
        ].to_list()

    def target_for(self, version: str) -> str:
        col = f"keep_{version}"
        if col not in self.df.columns:
            raise ValueError(f"No {col} column in inventory")
        return self.df.filter(pl.col(col) == "target")["name"][0]

    def features_of_kind(self, feature_names: list[str], kind: str) -> list[str]:
        return self.df.filter(
            (pl.col("name").is_in(feature_names)) & (pl.col("category") == kind)
        )["name"].to_list()


def parse_date_columns(date_cols) -> pl.Expr:
    return (
        pl.col(c).str.strptime(pl.Date, format="%b-%Y") for c in date_cols
    )  # empty list date_cols is no-op


def parse_emp_length(s: pl.Expr) -> pl.Expr:
    return (
        pl.when(s == "< 1 year")
        .then(0)
        .when(s == "10+ years")
        .then(10)
        .otherwise(s.str.extract(r"(\d+)").cast(pl.Int8))
    )


def load_raw(raw_data_path: Path, inventory: Inventory) -> pl.DataFrame:
    """
    Handles poorly formatted and correct data types. This is the shared baseline
    data for everything, no model-specific transformations.
    """
    columns_to_load = inventory.columns_to_load()
    date_cols = [c for c in DATE_COLUMNS if c in columns_to_load]

    df = (
        pl.scan_csv(raw_data_path, schema_overrides={"id": pl.String})
        .with_columns(pl.col("id").cast(pl.Int64, strict=False))
        .select(columns_to_load)
        .collect()
    )

    n_bad = int(df["id"].is_null().sum())
    if n_bad:
        logger.info(
            f"Dropped {n_bad:,} of {len(df):,} rows with non-integer id at load"
        )
    df = (
        df.filter(pl.col("id").is_not_null())
        .with_columns(
            parse_emp_length(pl.col("emp_length")).alias("emp_length"),
            *parse_date_columns(date_cols),
        )
        .with_columns(pl.col(pl.String).str.strip_chars())
    )  # Normalize all string columns

    logger.info(f"Rows loaded: {len(df)}")
    logger.info(f"Date range loaded: {df['issue_d'].min()} - {df['issue_d'].max()}")

    return df


def prepare_modeling_frame(df: pl.DataFrame) -> pl.DataFrame:
    """
    Reduce to loans with status "Fully Paid" or "Charged Off", and creates
    a binary target column "default" which is 1 for charged off loans,
    0 for fully paid.
    """
    n_before = len(df)
    df = df.filter(pl.col("loan_status").is_in(TERMINAL_STATUSES))
    n_after = len(df)
    logger.info(
        f"Filtered to terminal statuses: {n_after:,} of {n_before:,} loans "
        f"({100 * n_after / n_before:.1f}%) — {n_before - n_after:,} dropped"
    )

    df = df.with_columns(
        (pl.col("loan_status") == "Charged Off").cast(pl.Int8).alias("default")
    )

    rate = df["default"].mean()
    logger.info(f"Default rate: {rate:.3f} ({df['default'].sum():,} of {len(df):,})")
    return df


def load_modeling_frame(
    raw_data_path: Path,
    inventory: Inventory,
    terms: list[str] | None = None,
) -> pl.DataFrame:
    """
    Load a frame ready for modeling. By default, 36 and 60 month loans are included.
    Subset of terms can be specified with the `terms` argument.
    """
    df = load_raw(raw_data_path, inventory)
    df = prepare_modeling_frame(df)
    if terms:
        n_before = len(df)
        df = df.filter(pl.col("term").is_in(terms))
        logger.info(f"Filtered to terms {terms}: {len(df):,} of {n_before:,} loans")
    return df


def split_by_time(
    df: pl.DataFrame, train_end: date, val_end: date, date_col: str = "issue_d"
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Time based splits."""

    assert train_end < val_end, (
        f"train_end ({train_end}) must precede val_end ({val_end})"
    )

    train = df.filter(pl.col(date_col) < train_end)
    val = df.filter((pl.col(date_col) >= train_end) & (pl.col(date_col) < val_end))
    test = df.filter(pl.col(date_col) >= val_end)

    logger.info(
        f"Time split on {date_col}: "
        f"train={len(train):,} (<{train_end}), "
        f"val={len(val):,} ([{train_end}, {val_end})), "
        f"test={len(test):,} (>={val_end})"
    )
    return train, val, test


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
#    df = load_modeling_frame(Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv)
#
#    print(df)
