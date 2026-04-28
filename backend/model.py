from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocess import build_preprocessor, safe_feature_names


@dataclass
class TrainResult:
    pipeline: Pipeline
    metrics: Dict[str, float]
    feature_importance: List[Dict[str, Any]]


def train_lightgbm(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> TrainResult:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    preprocessor = build_preprocessor(X_train)
    model = LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
    )

    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    r2 = float(r2_score(y_test, preds))

    # Feature importance from the fitted model + transformed feature names
    fitted_pre = pipe.named_steps["preprocess"]
    fitted_model = pipe.named_steps["model"]
    names = safe_feature_names(fitted_pre)
    importances = getattr(fitted_model, "feature_importances_", None)
    if importances is None:
        fi = []
    else:
        fi_pairs = sorted(
            zip(names, importances.tolist()), key=lambda x: x[1], reverse=True
        )
        fi = [{"feature": f, "importance": float(v)} for f, v in fi_pairs[:25]]

    return TrainResult(
        pipeline=pipe,
        metrics={"mae": mae, "rmse": rmse, "r2": r2},
        feature_importance=fi,
    )


def predict(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return pipeline.predict(X)


def risk_level(value: float) -> str:
    if value <= 30:
        return "Low"
    if value <= 70:
        return "Medium"
    return "High"


def risk_color(level: str) -> str:
    level = (level or "").lower()
    if level == "low":
        return "green"
    if level == "medium":
        return "yellow"
    return "red"

