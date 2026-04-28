from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUM_COLS_BASE = [
    "temperature",
    "humidity",
    "rainfall",
    "wind_speed",
    "trap_count",
    "pesticide_usage",
]

CAT_COLS_BASE = ["crop_type"]


@dataclass
class PreparedData:
    df: pd.DataFrame
    feature_cols: List[str]
    target_col: str


def _ensure_date_column(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        out = df.copy()
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        return out
    out = df.copy()
    out["date"] = pd.date_range(end=pd.Timestamp.today().normalize(), periods=len(out), freq="D")
    return out


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [c.strip() for c in out.columns]
    out = out.drop_duplicates()
    out = _ensure_date_column(out)
    out = out.sort_values("date").reset_index(drop=True)
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dayofyear"] = out["date"].dt.dayofyear.astype(float)
    out["month"] = out["date"].dt.month.astype(float)
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int).astype(float)
    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    lag_days: int = 3,
    rolling_windows: Tuple[int, ...] = (3, 7),
) -> pd.DataFrame:
    """
    Creates lag + rolling averages for key numeric columns.
    Uses global time ordering (beginner-friendly); in real deployments you'd segment by field/location.
    """
    out = df.copy()
    out = out.sort_values("date").reset_index(drop=True)

    lag_sources = ["trap_count", "temperature", "humidity", "rainfall", "wind_speed"]
    for col in lag_sources:
        for lag in range(1, lag_days + 1):
            out[f"{col}_lag{lag}"] = out[col].shift(lag)

    roll_sources = ["trap_count", "temperature", "humidity", "rainfall", "wind_speed"]
    for col in roll_sources:
        for w in rolling_windows:
            out[f"{col}_roll{w}"] = out[col].rolling(window=w, min_periods=1).mean()

    return out


def build_preprocessor(feature_df: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [c for c in feature_df.columns if c not in CAT_COLS_BASE]
    categorical_features = [c for c in feature_df.columns if c in CAT_COLS_BASE]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def prepare_training_frame(df_raw: pd.DataFrame) -> PreparedData:
    required = set(NUM_COLS_BASE + CAT_COLS_BASE)
    missing = [c for c in required if c not in df_raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = basic_cleaning(df_raw)
    df = add_time_features(df)
    df = add_lag_and_rolling_features(df)

    target_col = "trap_count"
    feature_cols = [c for c in df.columns if c not in ["date"] and c != target_col]
    return PreparedData(df=df, feature_cols=feature_cols, target_col=target_col)


def split_xy(prepared: PreparedData) -> Tuple[pd.DataFrame, pd.Series]:
    X = prepared.df[prepared.feature_cols].copy()
    y = prepared.df[prepared.target_col].copy()
    return X, y


def safe_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Returns output feature names after ColumnTransformer.
    Works across scikit-learn versions.
    """
    try:
        names = list(preprocessor.get_feature_names_out())
        return [str(n) for n in names]
    except Exception:
        # Fallback: best-effort names
        out = []
        for name, trans, cols in preprocessor.transformers_:
            if name == "remainder":
                continue
            if hasattr(trans, "get_feature_names_out"):
                try:
                    out.extend(list(trans.get_feature_names_out(cols)))
                    continue
                except Exception:
                    pass
            out.extend([f"{name}__{c}" for c in cols])
        return [str(n) for n in out]

