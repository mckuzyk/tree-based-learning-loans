"""
Business outcome simulation for the Lending Club tree-based learning project.

Sweeps approval rate across five ranking strategies:
  - lc_grade: rank by LC's int_rate ascending (proxies LC's grade pricing)
  - lr_v1, lr_v2, lgbm_v1, lgbm_v2: rank by predicted P(default) ascending

For each (strategy, approval rate), approve the top fraction of loans and
report realized net per $1M originated, where net = total_pymnt - funded_amnt.
Approve-all is shown as a horizontal reference line.

Restricted to val (2016 vintage, 36-month term, terminal loan_status). Coverage
of terminal vs all 2016 36-month loans is logged so the selection-bias caveat
is quantified.
"""

from pathlib import Path
from datetime import date
import logging

import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import mlflow

from tree_based_learning.data import (
    Inventory,
    load_raw,
    prepare_modeling_frame,
    split_by_time,
)
from tree_based_learning.persistence import load_artifact

rc = Path.home() / ".config/matplotlib/matplotlibrc_6color"
if rc.exists():
    plt.style.use(rc)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

RAW_PATH = Path("data/raw/accepted_2007_to_2018Q4.csv.gz")
INVENTORY_PATH = Path("data/feature_inventory.csv")


def load_outcomes(raw_data_path: Path) -> pl.DataFrame:
    """
    Load loan-outcome columns (total_pymnt, funded_amnt) bypassing the modeling
    inventory. The inventory deliberately excludes these because they leak the
    target; the simulation deliberately wants them for realized P&L.
    """
    return (
        pl.scan_csv(raw_data_path, schema_overrides={"id": pl.String})
        .with_columns(pl.col("id").cast(pl.Int64, strict=False))
        .filter(pl.col("id").is_not_null())
        .select(["id", "total_pymnt", "funded_amnt"])
        .collect()
    )


def simulate_strategy(
    rank_score: np.ndarray,
    net: np.ndarray,
    funded: np.ndarray,
    approval_rates: np.ndarray,
) -> pl.DataFrame:
    """
    For each approval rate, approve the top fraction of loans by lowest
    rank_score (ascending = approve safest first) and compute realized net
    per $1M originated on the approved subset.
    """
    n = len(rank_score)
    order = np.argsort(rank_score, kind="stable")
    cum_net = np.cumsum(net[order])
    cum_funded = np.cumsum(funded[order])

    rows = []
    for ar in approval_rates:
        k = int(np.floor(n * ar))
        if k == 0:
            continue
        total_net = float(cum_net[k - 1])
        total_funded = float(cum_funded[k - 1])
        rows.append(
            {
                "approval_rate": float(ar),
                "n_loans": k,
                "total_funded": total_funded,
                "total_net": total_net,
                "net_per_million": total_net / total_funded * 1_000_000,
            }
        )
    return pl.DataFrame(rows)


# --------------- Load data ---------------
inv = Inventory.from_csv(INVENTORY_PATH)
raw = load_raw(RAW_PATH, inv)

# Coverage: terminal fraction of 2016 36-month loans
val_slice = raw.filter(
    (pl.col("issue_d") >= date(2016, 1, 1))
    & (pl.col("issue_d") < date(2017, 1, 1))
    & (pl.col("term") == "36 months")
)
val_terminal_slice = val_slice.filter(
    pl.col("loan_status").is_in({"Fully Paid", "Charged Off"})
)
logger.info(
    f"Val coverage: {len(val_terminal_slice):,} terminal of {len(val_slice):,} "
    f"2016 36-month loans ({100 * len(val_terminal_slice) / len(val_slice):.1f}%)"
)

df = prepare_modeling_frame(raw).filter(pl.col("term") == "36 months")
_, val_df, _ = split_by_time(df, date(2016, 1, 1), date(2017, 1, 1))

# Join outcomes
outcomes = load_outcomes(RAW_PATH)
val_df = val_df.join(outcomes, on="id", how="left")

n_missing = int(val_df["total_pymnt"].is_null().sum())
if n_missing:
    logger.warning(f"Missing total_pymnt for {n_missing} val rows; dropping")
    val_df = val_df.filter(pl.col("total_pymnt").is_not_null())

# --------------- Load models ---------------
run_ids = {
    "lr_v1": "a23cb6ba9c3540ddabc5e0643eb69e32",
    "lr_v2": "4b27904bcc544459ab23d8d41d7b59d4",
    "lgbm_v1": "2a2c3f3c234f4e7fad63b1bcf8dac81d",
    "lgbm_v2": "65dde2b133d6407eb55c1d41d09ee597",
}

model_artifacts = {}
for name, rid in run_ids.items():
    local = mlflow.artifacts.download_artifacts(run_id=rid, artifact_path="model")
    model_artifacts[name] = load_artifact(Path(local))

predictions = {
    name: artifact.predict_proba(val_df) for name, artifact in model_artifacts.items()
}

# --------------- Simulate ---------------
net = (val_df["total_pymnt"] - val_df["funded_amnt"]).to_numpy()
funded = val_df["funded_amnt"].to_numpy()
int_rate = val_df["int_rate"].to_numpy()

approval_rates = np.arange(0.01, 1.0001, 0.01)

strategies = {"lc_grade": simulate_strategy(int_rate, net, funded, approval_rates)}
for name, scores in predictions.items():
    strategies[name] = simulate_strategy(scores, net, funded, approval_rates)

approve_all_npm = net.sum() / funded.sum() * 1_000_000
logger.info(f"Approve-all baseline: ${approve_all_npm:,.0f} net per $1M originated")

# --------------- Plot ---------------
fig, ax = plt.subplots(figsize=(8, 6))
for name, sim in strategies.items():
    ax.plot(
        sim["approval_rate"].to_numpy() * 100,
        sim["net_per_million"].to_numpy(),
        marker="o",
        markersize=3,
        label=name,
    )
ax.axhline(approve_all_npm, color="k", linestyle="--", linewidth=1, label="approve-all")
ax.axhline(0, color="grey", linewidth=0.5)
ax.set_xlabel("Approval rate (%)")
ax.set_ylabel("Realized net per \$1M originated (\$)")
ax.set_title("Realized P&L by strategy — val (2016, 36-month, terminal status)")
ax.legend(loc="best")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
