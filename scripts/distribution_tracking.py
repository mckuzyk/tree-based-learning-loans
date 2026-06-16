"""Distribution tracking utilities for monitoring feature drift.

Used for two purposes:
1. EDA on within-training heterogeneity (when features come online,
   how distributions shift across years within the training period)
2. Production-style monitoring of train -> val/test distributional drift

PSI is computed as Jeffreys divergence (symmetrized KL) between binned
feature distributions. The baseline (training) distribution is fit once
and reused for all subsequent monitoring batches.
"""

from dataclasses import dataclass
import logging

import numpy as np
import polars as pl
from scipy.stats import entropy


logger = logging.getLogger(__name__)


def first_available_year(
    df: pl.DataFrame,
    columns: list[str],
    date_col: str = "issue_d",
    threshold: float = 0.1,
) -> pl.DataFrame:
    """For each column, find the first year where null rate drops below threshold.

    Returns DataFrame with columns [feature, first_year], sorted ascending.
    Features that never cross the threshold are omitted entirely — those are
    candidates to drop from the feature set.
    """
    null_rates = (
        df.group_by(pl.col(date_col).dt.year().alias("year"))
        .agg([pl.col(c).is_null().mean().alias(c) for c in columns])
        .sort("year")
    )
    return (
        null_rates.unpivot(
            index="year", variable_name="feature", value_name="null_rate"
        )
        .filter(pl.col("null_rate") < threshold)
        .group_by("feature")
        .agg(pl.col("year").min().alias("first_year"))
        .sort("first_year")
    )


@dataclass(frozen=True)
class BaselineReference:
    """Reference distribution we measure drift against. Fit once on training data."""

    numeric_features: list[str]
    categorical_features: list[str]
    edges: dict[str, np.ndarray]  # feature -> quantile boundaries (n_bins-1,)
    categories: dict[str, list]  # feature -> ordered list of baseline categories


def fit_baseline(
    df: pl.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    n_bins: int = 10,
) -> BaselineReference:
    """Fit quantile edges (numeric) and category lists (categorical) on baseline data."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    edges = {
        col: np.quantile(df[col].drop_nulls().to_numpy(), qs)
        for col in numeric_features
    }
    categories = {
        col: df[col].value_counts(sort=True).to_series(0).to_list()
        for col in categorical_features
    }
    return BaselineReference(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        edges=edges,
        categories=categories,
    )


def numeric_bin_counts(values: pl.Series, edges: np.ndarray) -> np.ndarray:
    """Bin a numeric Series using edges. Returns (n_bins + 1,) counts with null as last bin."""
    n_null = values.is_null().sum()
    non_null = values.drop_nulls().to_numpy()
    idx = np.digitize(non_null, edges)
    n_value_bins = len(edges) + 1
    counts = np.zeros(n_value_bins + 1, dtype=int)
    counts[:n_value_bins] = np.bincount(idx, minlength=n_value_bins)
    counts[n_value_bins] = n_null
    return counts


def categorical_bin_counts(values: pl.Series, baseline_categories: list) -> np.ndarray:
    """Count categories aligned to baseline_categories. Novel values lumped into 'other' bin."""
    counts_df = values.value_counts()
    monitoring_values = counts_df.to_series(0).to_list()
    monitoring_counts = counts_df.to_series(1).to_list()
    counts_dict = dict(zip(monitoring_values, monitoring_counts))
    baseline_set = set(baseline_categories)
    aligned = np.array([counts_dict.get(c, 0) for c in baseline_categories])
    novel = sum(v for k, v in counts_dict.items() if k not in baseline_set)
    return np.concatenate([aligned, [novel]])


def psi(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    """Jeffreys divergence (symmetrized KL) between two binned distributions."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = np.clip(p, eps, None)
    p /= p.sum()
    q = np.clip(q, eps, None)
    q /= q.sum()
    return float(entropy(p, q) + entropy(q, p))


def compute_psi(
    baseline_df: pl.DataFrame,
    monitoring_df: pl.DataFrame,
    reference: BaselineReference,
) -> pl.DataFrame:
    """Compute PSI per feature between two DataFrames, using the fitted reference."""
    rows = []
    for col in reference.numeric_features:
        b = numeric_bin_counts(baseline_df[col], reference.edges[col])
        m = numeric_bin_counts(monitoring_df[col], reference.edges[col])
        rows.append({"feature": col, "kind": "numeric", "psi": psi(b, m)})
    for col in reference.categorical_features:
        b = categorical_bin_counts(baseline_df[col], reference.categories[col])
        m = categorical_bin_counts(monitoring_df[col], reference.categories[col])
        rows.append({"feature": col, "kind": "categorical", "psi": psi(b, m)})
    return pl.DataFrame(rows).sort("psi", descending=True)


if __name__ == "__main__":
    from pathlib import Path
    from datetime import date
    from tree_based_learning.data import load_modeling_frame, split_by_time, Inventory
    from tree_based_learning.features import add_v3_features

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
    df = load_modeling_frame(
        Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
    )
    df = add_v3_features(df)

    # --- 1. Feature availability analysis ---
    candidate_features = inv.features_for("v2")
    avail = first_available_year(df, candidate_features, threshold=0.1)

    # Features in `avail` crossed the threshold at some point;
    # features missing from `avail` never did.
    crossed_set = set(avail["feature"].to_list())
    never_crossed = [f for f in candidate_features if f not in crossed_set]

    # Features that crossed but only in 2016+ are too late for our training window
    late_cohort = avail.filter(pl.col("first_year") >= 2016)["feature"].to_list()

    drop_features = sorted(set(never_crossed) | set(late_cohort))
    print(f"\nDropping {len(drop_features)} features:")
    print(f"  - {len(never_crossed)} never reached 10% null rate")
    print(f"  - {len(late_cohort)} first reached threshold in 2016 or later")
    for f in drop_features:
        print(f"  - {f}")

    keep_features = [f for f in candidate_features if f not in set(drop_features)]
    print(f"\nDropping {len(drop_features)} features (first_year >= 2016):")
    for f in drop_features:
        print(f"  - {f}")

    keep_features = [f for f in candidate_features if f not in set(drop_features)]
    logger.info(f"Kept {len(keep_features)} of {len(candidate_features)} v2 features")

    # --- 2. Splits and training restriction ---
    train_start = date(2014, 1, 1)
    train_end = date(2016, 1, 1)
    val_end = date(2017, 1, 1)

    train_df, val_df, test_df = split_by_time(df, train_end, val_end)
    train_df = train_df.filter(pl.col("issue_d") >= train_start)
    logger.info(
        f"Restricted training set: {len(train_df):,} rows "
        f"({train_start} to {train_end})"
    )

    # --- 3. Fit baseline reference on (restricted) training data ---
    numeric_features = inv.features_of_kind(keep_features, "numeric")
    categorical_features = (
        inv.features_of_kind(keep_features, "categorical_low")
        + inv.features_of_kind(keep_features, "categorical_high")
        + inv.features_of_kind(keep_features, "ordinal")
    )
    logger.info(
        f"Baseline reference: {len(numeric_features)} numeric, "
        f"{len(categorical_features)} categorical features"
    )
    reference = fit_baseline(train_df, numeric_features, categorical_features)

    # --- 4. PSI: training vs validation (production-monitoring analog) ---
    print("\nPSI: training (2014-2015) vs validation (2016):")
    psi_train_val = compute_psi(train_df, val_df, reference)
    print(psi_train_val.head(20))

    # --- 5. Within-training PSI: 2014 vs 2015 ---
    train_2014 = train_df.filter(pl.col("issue_d") < date(2015, 1, 1))
    train_2015 = train_df.filter(pl.col("issue_d") >= date(2015, 1, 1))
    print("\nWithin-training PSI (2014 vs 2015):")
    psi_within = compute_psi(train_2014, train_2015, reference)
    print(psi_within.head(20))
