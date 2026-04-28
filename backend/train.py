from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd

from model import train_lightgbm
from preprocess import prepare_training_frame, split_xy


ARTIFACT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ARTIFACT_DIR / "pest_model.pkl"
META_PATH = ARTIFACT_DIR / "model_meta.json"


def train_from_dataframe(df: pd.DataFrame) -> Dict:
    prepared = prepare_training_frame(df)
    X, y = split_xy(prepared)
    res = train_lightgbm(X, y)
    joblib.dump(res.pipeline, MODEL_PATH)
    meta = {
        "trained_rows": int(len(df)),
        "metrics": res.metrics,
        "feature_importance": res.feature_importance,
        "feature_cols": prepared.feature_cols,
        "target_col": prepared.target_col,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_model() -> Tuple[object, Dict]:
    pipe = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    return pipe, meta

