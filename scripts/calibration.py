from pathlib import Path
import logging
from datetime import date

from sklearn.calibration import calibration_curve
import mlflow
import matplotlib.pyplot as plt

from tree_based_learning.data import Inventory, load_modeling_frame, split_by_time
from tree_based_learning.features import add_v3_features
from tree_based_learning.persistence import load_artifact

rc = Path().home() / ".config/matplotlib/matplotlibrc_6color"
if rc.exists():
    plt.style.use(rc)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)

################### Load data ########################
inv = Inventory.from_csv(Path("data/feature_inventory.csv"))
df = load_modeling_frame(
    Path("data/raw/accepted_2007_to_2018Q4.csv.gz"), inv, terms=["36 months"]
)
df = add_v3_features(df)
train_df, val_df, _ = split_by_time(df, date(2016, 1, 1), date(2017, 1, 1))

################### Load models ########################
run_id_lr_v1 = "a23cb6ba9c3540ddabc5e0643eb69e32"
run_id_lr_v2 = "4b27904bcc544459ab23d8d41d7b59d4"
run_id_lr_v3 = "ec4b0e2e42ec436d9f692e2523fd6838"

run_id_lgbm_v1 = "2a2c3f3c234f4e7fad63b1bcf8dac81d"
run_id_lgbm_v2 = "65dde2b133d6407eb55c1d41d09ee597"
run_id_lgbm_v3 = "5cd34e08654645dfaaf83ca4c9898d9d"

run_ids = {
    "lr_v1": "a23cb6ba9c3540ddabc5e0643eb69e32",
    "lr_v2": "4b27904bcc544459ab23d8d41d7b59d4",
    "lr_v3": "ec4b0e2e42ec436d9f692e2523fd6838",
    "lgbm_v1": "2a2c3f3c234f4e7fad63b1bcf8dac81d",
    "lgbm_v2": "65dde2b133d6407eb55c1d41d09ee597",
    "lgbm_v3": "5cd34e08654645dfaaf83ca4c9898d9d",
}

model_artifacts = {}
for model_name, run_id in run_ids.items():
    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="model"
    )
    model_artifacts[model_name] = load_artifact(Path(local_path))

predictions = {
    model_name: artifact.predict_proba(val_df)
    for model_name, artifact in model_artifacts.items()
}

y_val = val_df["default"].to_numpy()

fig, ax = plt.subplots(figsize=(6, 6))
fig2, ax2 = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

for name in ["lr_v1", "lr_v2", "lgbm_v1", "lgbm_v2"]:
    scores = predictions[name]

    frac_pos, mean_pred = calibration_curve(
        y_val, scores, n_bins=10, strategy="quantile"
    )
    ax.plot(mean_pred, frac_pos, "o-", label=name)
    ax2.hist(scores, bins=21, histtype="step", label=name, linewidth=1)
ax2.set_yscale("log")
ax2.legend()

ax.set_xlabel("Predicted default probability")
ax.set_ylabel("Observed default rate")
ax.legend()
plt.show()
