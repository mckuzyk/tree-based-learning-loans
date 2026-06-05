import json
from pathlib import Path
import joblib

import numpy as np
import polars as pl

from tree_based_learning.models import ModelArtifact, apply_ordinal_encoding


def save_artifact(artifact: ModelArtifact, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    # joblib handles sklearn Pipeline, LGBMClassifier, both
    model_obj = artifact.metadata.get("pipeline") or artifact.metadata["model"]
    joblib.dump(model_obj, path / "model.joblib")

    meta = {
        "name": artifact.name,
        "model_type": "lr" if "pipeline" in artifact.metadata else "lgbm",
        "features": artifact.metadata["features"],
        "cat_features": artifact.metadata.get("cat_features", []),
        "ordinal_features": artifact.metadata.get("ordinal_features", []),
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))


def load_artifact(path: Path) -> ModelArtifact:
    meta = json.loads((path / "meta.json").read_text())
    model_obj = joblib.load(path / "model.joblib")
    features = meta["features"]

    if meta["model_type"] == "lr":

        def predict_proba(df: pl.DataFrame) -> np.ndarray:
            return model_obj.predict_proba(df.select(features))[:, 1]

        metadata = {"pipeline": model_obj, "features": features}

    elif meta["model_type"] == "lgbm":
        cat_features = meta["cat_features"]
        ordinal_features = meta["ordinal_features"]

        def predict_proba(df: pl.DataFrame) -> np.ndarray:
            df = df.select(features)
            df = apply_ordinal_encoding(df, ordinal_features)
            df = df.with_columns([pl.col(c).cast(pl.Categorical) for c in cat_features])
            return model_obj.predict_proba(df.to_pandas())[:, 1]

        metadata = {
            "model": model_obj,
            "features": features,
            "cat_features": cat_features,
            "ordinal_features": ordinal_features,
        }

    else:
        raise ValueError(f"Unknown model_type: {meta['model_type']}")

    return ModelArtifact(meta["name"], predict_proba, metadata)
