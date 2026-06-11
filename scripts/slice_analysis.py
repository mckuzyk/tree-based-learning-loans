"""
Slice analysis by LC grade.

Three questions:
  1. Where does v1's AUC lift over v2 concentrate across grades?
     -> Plot 1: forest plot of ΔAUC (v1 − v2) per grade, paired bootstrap CI,
        for LR and LGBM.
  2. What's the realized return per dollar within each grade?
     -> Plot 2: approve-all net per $1M per grade, annotated with default rate.
  3. Where does each strategy pick loans from at a low approval rate?
     -> Plot 3: stacked-bar grade composition of approved loans at a fixed
        global approval rate.

(2) and (3) together substitute for "net per $1M by grade per strategy":
composition × per-grade-net is each strategy's per-grade P&L contribution.
"""

from pathlib import Path
from datetime import date
import logging

import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import roc_auc_score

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
N_BOOTSTRAP = 1000
SEED = 42
COMPOSITION_AR = 0.20  # global approval rate for the composition plot
GRADES = ["A", "B", "C", "D", "E", "F", "G"]


def load_outcomes(raw_data_path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(raw_data_path, schema_overrides={"id": pl.String})
        .with_columns(pl.col("id").cast(pl.Int64, strict=False))
        .filter(pl.col("id").is_not_null())
        .select(["id", "total_pymnt", "funded_amnt"])
        .collect()
    )


def paired_bootstrap_auc_delta(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> np.ndarray:
    """
    Paired bootstrap of AUC(a) − AUC(b). Same indices resampled for both
    models, preserving correlation in the delta distribution.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_boot = y[idx]
        if y_boot.sum() == 0 or y_boot.sum() == n:
            continue  # AUC undefined when one class is absent
        deltas.append(
            roc_auc_score(y_boot, scores_a[idx]) - roc_auc_score(y_boot, scores_b[idx])
        )
    return np.array(deltas)


# ---------- Load data ----------
inv = Inventory.from_csv(INVENTORY_PATH)
raw = load_raw(RAW_PATH, inv)
df = prepare_modeling_frame(raw).filter(pl.col("term") == "36 months")
_, val_df, _ = split_by_time(df, date(2016, 1, 1), date(2017, 1, 1))

outcomes = load_outcomes(RAW_PATH)
val_df = val_df.join(outcomes, on="id", how="left").filter(
    pl.col("total_pymnt").is_not_null()
)

# ---------- Load models ----------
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

y_val = val_df["default"].to_numpy()
grade_col = val_df["grade"].to_numpy()

# ---------- (1) Per-grade AUC delta ----------
auc_rows = []
for grade in GRADES:
    mask = grade_col == grade
    n = int(mask.sum())
    if n == 0:
        logger.warning(f"Grade {grade}: no loans, skipping")
        continue
    y_g = y_val[mask]
    if y_g.sum() == 0 or y_g.sum() == n:
        logger.warning(f"Grade {grade}: one class only, skipping AUC")
        continue
    default_rate = float(y_g.mean())
    logger.info(f"Grade {grade}: n={n:,}, default_rate={default_rate:.3f}")
    for family in ["lr", "lgbm"]:
        deltas = paired_bootstrap_auc_delta(
            y_g,
            predictions[f"{family}_v1"][mask],
            predictions[f"{family}_v2"][mask],
        )
        auc_rows.append(
            {
                "grade": grade,
                "family": family,
                "n": n,
                "delta_mean": float(deltas.mean()),
                "delta_lo": float(np.percentile(deltas, 2.5)),
                "delta_hi": float(np.percentile(deltas, 97.5)),
            }
        )

auc_delta_df = pl.DataFrame(auc_rows)
logger.info(f"AUC delta per grade:\n{auc_delta_df}")

# ---------- (2) Per-grade approve-all net per $1M ----------
net_rows = []
for grade in GRADES:
    sub = val_df.filter(pl.col("grade") == grade)
    if len(sub) == 0:
        continue
    total_net = float((sub["total_pymnt"] - sub["funded_amnt"]).sum())
    total_funded = float(sub["funded_amnt"].sum())
    net_rows.append(
        {
            "grade": grade,
            "n": len(sub),
            "default_rate": float(sub["default"].mean()),
            "net_per_million": total_net / total_funded * 1_000_000,
        }
    )
net_df = pl.DataFrame(net_rows)
logger.info(f"Net per $1M by grade:\n{net_df}")

# ---------- (3) Strategy composition at COMPOSITION_AR ----------
n_val = len(val_df)
k = int(np.floor(n_val * COMPOSITION_AR))
logger.info(f"Composition at AR={COMPOSITION_AR:.0%}: top {k:,} of {n_val:,} loans")

strategy_scores = {
    "lc_grade": val_df["int_rate"].to_numpy(),
    **predictions,
}

comp_rows = []
for strat, scores in strategy_scores.items():
    order = np.argsort(scores, kind="stable")
    approved_grades = grade_col[order[:k]]
    for grade in GRADES:
        n_in = int((approved_grades == grade).sum())
        comp_rows.append(
            {"strategy": strat, "grade": grade, "n": n_in, "fraction": n_in / k}
        )
comp_df = pl.DataFrame(comp_rows)

# ---------- Plot 1: AUC delta forest ----------
fig, ax = plt.subplots(figsize=(8, 5))
offsets = {"lr": -0.18, "lgbm": 0.18}
grade_to_y = {g: i for i, g in enumerate(GRADES)}

for family in ["lr", "lgbm"]:
    sub = auc_delta_df.filter(pl.col("family") == family)
    y = np.array([grade_to_y[g] for g in sub["grade"].to_list()]) + offsets[family]
    dm = sub["delta_mean"].to_numpy()
    xerr = np.array([dm - sub["delta_lo"].to_numpy(), sub["delta_hi"].to_numpy() - dm])
    ax.errorbar(dm, y, xerr=xerr, fmt="o", capsize=3, label=family.upper())

ax.axvline(0, color="k", linewidth=0.5, linestyle="--")
ax.set_yticks(range(len(GRADES)))
ax.set_yticklabels(GRADES)
ax.invert_yaxis()
ax.set_xlabel("ΔAUC (v1 − v2)")
ax.set_ylabel("LC grade")
ax.set_title("Per-grade ΔAUC (v1 − v2) — paired bootstrap 95% CI")
ax.legend()
ax.grid(alpha=0.3, axis="x")
plt.tight_layout()

# ---------- Plot 2: per-grade net per $1M ----------
fig2, ax2 = plt.subplots(figsize=(8, 5))
ax2.bar(net_df["grade"].to_list(), net_df["net_per_million"].to_numpy())
ax2.axhline(0, color="k", linewidth=0.5)
for g, npm, dr in zip(
    net_df["grade"].to_list(),
    net_df["net_per_million"].to_numpy(),
    net_df["default_rate"].to_numpy(),
):
    ax2.annotate(
        f"{dr:.0%}",
        xy=(g, npm),
        ha="center",
        va="bottom" if npm > 0 else "top",
        fontsize=9,
    )
ax2.set_xlabel("LC grade")
ax2.set_ylabel("Net per $1M originated ($)")
ax2.set_title("Approve-all realized return by grade (annotation: default rate)")
ax2.grid(alpha=0.3, axis="y")
plt.tight_layout()

# ---------- Plot 3: strategy composition ----------
fig3, ax3 = plt.subplots(figsize=(8, 5))
strategy_order = ["lc_grade", "lr_v1", "lr_v2", "lgbm_v1", "lgbm_v2"]
grade_colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(GRADES)))

bottom = np.zeros(len(strategy_order))
for i, grade in enumerate(GRADES):
    fractions = np.array(
        [
            comp_df.filter((pl.col("strategy") == strat) & (pl.col("grade") == grade))[
                "fraction"
            ][0]
            for strat in strategy_order
        ]
    )
    ax3.bar(
        strategy_order,
        fractions,
        bottom=bottom,
        label=grade,
        color=grade_colors[i],
    )
    bottom += fractions

ax3.set_ylabel("Fraction of approved loans")
ax3.set_title(
    f"Grade composition of approved loans at {COMPOSITION_AR:.0%} global approval rate"
)
ax3.legend(title="Grade", bbox_to_anchor=(1.02, 1), loc="upper left")
ax3.grid(alpha=0.3, axis="y")
plt.tight_layout()

plt.show()
