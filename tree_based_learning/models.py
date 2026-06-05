from dataclasses import dataclass
from typing import Callable

import logging
from contextlib import contextmanager
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

from tree_based_learning.data import Inventory
from tree_based_learning.config import ORDINAL_CATEGORIES


logger = logging.getLogger(__name__)


@contextmanager
def _log_duration(msg: str):
    logger.info(f"{msg}...")
    start = perf_counter()
    try:
        yield
    finally:
        logger.info(f"{msg} done in {perf_counter() - start:.2f}s")


@dataclass(frozen=True)
class ModelArtifact:
    name: str
    predict_proba: Callable[[pl.DataFrame], np.ndarray]
    metadata: dict


def _log_training_metrics(y, preds):
    logger.info(
        f"Training metrics: "
        f"AUC={roc_auc_score(y, preds):.4f}, "
        f"AP={average_precision_score(y, preds):.4f}, "
        f"Brier={brier_score_loss(y, preds):.4f}"
    )


def apply_ordinal_encoding(
    df: pl.DataFrame, ordinal_features: list[str]
) -> pl.DataFrame:
    for col in ordinal_features:
        mapping = {v: i for i, v in enumerate(ORDINAL_CATEGORIES[col])}
        df = df.with_columns(pl.col(col).replace_strict(mapping, default=-1).alias(col))
    return df


def train_lr(
    name: str,
    train_df: pl.DataFrame,
    target_col: str,
    features: list[str],
    inventory: Inventory,
    eval_df: pl.DataFrame | None = None,  # accepted for API uniformity; LR doesn't use
    estimator: LogisticRegression | None = None,
) -> ModelArtifact:

    numeric_features = inventory.features_of_kind(features, "numeric")
    cat_features = inventory.features_of_kind(features, "categorical_low")
    ordinal_features = inventory.features_of_kind(features, "ordinal")

    numeric_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    low_cat_encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=50)
    ordinal_encoder = OrdinalEncoder(
        categories=[ORDINAL_CATEGORIES[c] for c in ordinal_features],
        handle_unknown="use_encoded_value",
        unknown_value=-1,
    )

    preprocess = ColumnTransformer(
        [
            ("num", numeric_pipeline, numeric_features),
            ("low_cat", low_cat_encoder, cat_features),
            ("ord", ordinal_encoder, ordinal_features),
        ],
        remainder="drop",
    )

    model = estimator or LogisticRegression(max_iter=5000, C=1.0)
    pipe = Pipeline(
        [
            ("preprocess", preprocess),
            ("model", model),
        ]
    )
    y = train_df[target_col].to_numpy()
    with _log_duration(f"Fitting LR (n={len(train_df):,}, features={len(features)})"):
        pipe.fit(train_df.select(features), y)

    def predict_proba(df: pl.DataFrame) -> np.ndarray:
        # Closure over features
        return pipe.predict_proba(df.select(features))[:, 1]

    preds = predict_proba(train_df)

    _log_training_metrics(y, preds)

    return ModelArtifact(
        name,
        predict_proba,
        {"pipeline": pipe, "features": features},
    )


def train_lgbm(
    name: str,
    train_df: pl.DataFrame,
    target_col: str,
    features: list[str],
    inventory: Inventory,
    eval_df: pl.DataFrame | None = None,
    estimator: lgb.LGBMClassifier | None = None,
) -> ModelArtifact:

    cat_features = inventory.features_of_kind(
        features, "categorical_low"
    ) + inventory.features_of_kind(features, "categorical_high")
    ordinal_features = inventory.features_of_kind(features, "ordinal")

    def preprocess(df: pl.DataFrame) -> pl.DataFrame:
        df = df.select(features)
        df = apply_ordinal_encoding(df, ordinal_features)
        df = df.with_columns([pl.col(c).cast(pl.Categorical) for c in cat_features])
        return df

    # LGBM has bug in polars implementation currently
    X_train = preprocess(train_df).to_pandas()

    if eval_df is not None:
        X_val = preprocess(eval_df).to_pandas()
        y_val = eval_df[target_col].to_numpy()
        eval_set = [(X_val, y_val)]
    else:
        eval_set = None

    callbacks = [lgb.early_stopping(50)] if eval_set is not None else None

    model = estimator or lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        verbose=-1,
    )

    y = train_df[target_col].to_numpy()
    with _log_duration(f"Fitting LGBM (n={len(train_df):,}, features={len(features)})"):
        model.fit(
            X_train,
            y,
            categorical_feature=cat_features,
            eval_set=eval_set,
            eval_metric="binary_logloss",
            callbacks=callbacks,
        )

    logger.info(
        f"LGBM stopped at iteration {model.best_iteration_} of {model.n_estimators}"
    )

    def predict_proba(df: pl.DataFrame) -> np.ndarray:
        return model.predict_proba(preprocess(df).to_pandas())[:, 1]

    preds = predict_proba(train_df)
    _log_training_metrics(y, preds)

    return ModelArtifact(
        name,
        predict_proba,
        {
            "model": model,
            "features": features,
            "cat_features": cat_features,
            "ordinal_features": ordinal_features,
        },
    )
