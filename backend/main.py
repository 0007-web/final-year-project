from __future__ import annotations

import io
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from model import risk_color, risk_level
from preprocess import (
    NUM_COLS_BASE,
    CAT_COLS_BASE,
    add_lag_and_rolling_features,
    add_time_features,
    basic_cleaning,
    prepare_training_frame,
)
from train import META_PATH, MODEL_PATH, load_model, train_from_dataframe


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR.parent / "dataset"
DEFAULT_DATASET_PATH = DATA_DIR / "pest_weather_dataset.csv"

app = FastAPI(title="AI Pest Population Forecast API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def generate_sample_dataset(n_days: int = 365, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp.today().normalize() - pd.Timedelta(days=n_days - 1)
    dates = pd.date_range(start=start, periods=n_days, freq="D")

    crop_types = ["Rice", "Wheat", "Cotton", "Maize", "Sugarcane"]
    crop = rng.choice(crop_types, size=n_days, replace=True, p=[0.25, 0.2, 0.2, 0.2, 0.15])

    # Seasonal temperature (India-like) + noise
    doy = dates.dayofyear.to_numpy()
    temp = 28 + 7 * np.sin(2 * np.pi * (doy - 80) / 365) + rng.normal(0, 1.3, size=n_days)
    humidity = 65 + 15 * np.sin(2 * np.pi * (doy - 140) / 365) + rng.normal(0, 5, size=n_days)
    humidity = np.clip(humidity, 25, 95)

    # Rainfall: monsoon-ish bursts
    monsoon = (doy >= 150) & (doy <= 280)
    rainfall = rng.gamma(shape=1.3, scale=3.0, size=n_days)
    rainfall[~monsoon] *= 0.35
    rainfall[monsoon] *= 1.8
    rainfall = np.clip(rainfall, 0, 60)

    wind = 2.5 + 1.2 * rng.random(n_days) + (rainfall / 60) * 2.0 + rng.normal(0, 0.25, size=n_days)
    wind = np.clip(wind, 0.2, 9)

    # Pesticide usage: 0..1, more during outbreaks
    pesticide_usage = np.clip(rng.normal(0.35, 0.18, size=n_days), 0, 1)

    # Pest dynamics: weather-driven + crop baseline + pesticide suppression + noise
    crop_baseline = pd.Series(crop).map(
        {"Rice": 1.05, "Wheat": 0.85, "Cotton": 1.25, "Maize": 0.95, "Sugarcane": 1.15}
    ).to_numpy()
    weather_pressure = (
        0.9 * (temp - 18) / 20
        + 0.8 * (humidity - 40) / 60
        + 0.4 * (rainfall / 60)
        - 0.2 * (wind / 9)
    )
    suppression = 1.0 - 0.55 * pesticide_usage
    latent = (35 + 40 * weather_pressure) * crop_baseline * suppression

    trap = latent + rng.normal(0, 6.0, size=n_days)
    trap = np.clip(trap, 0, 120)

    df = pd.DataFrame(
        {
            "date": dates,
            "temperature": np.round(temp, 2),
            "humidity": np.round(humidity, 2),
            "rainfall": np.round(rainfall, 2),
            "wind_speed": np.round(wind, 2),
            "trap_count": np.round(trap, 2),
            "crop_type": crop,
            "pesticide_usage": np.round(pesticide_usage, 3),
        }
    )

    # Add a tiny bit of missingness + duplicates to demonstrate preprocessing
    for col in ["humidity", "rainfall", "wind_speed", "pesticide_usage"]:
        idx = rng.choice(np.arange(n_days), size=max(1, n_days // 80), replace=False)
        df.loc[idx, col] = np.nan
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)  # duplicates
    return df


def fetch_open_meteo_daily(lat: float, lon: float) -> Dict[str, Any]:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "auto",
        "daily": ",".join(
            [
                "temperature_2m_mean",
                "relative_humidity_2m_mean",
                "precipitation_sum",
                "wind_speed_10m_max",
            ]
        ),
        "forecast_days": 7,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()
    if "daily" not in data:
        raise ValueError("Open-Meteo response missing 'daily'")
    return data


def _standardize_uploaded_df(df: pd.DataFrame) -> pd.DataFrame:
    # Accept either "wind_speed" or "windSpeed", etc. (beginner-friendly)
    cols_map = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=cols_map)
    # Common variants
    renames = {
        "windspeed": "wind_speed",
        "wind_speed_10m": "wind_speed",
        "precipitation": "rainfall",
        "rain": "rainfall",
        "trapcounts": "trap_count",
        "pesticide": "pesticide_usage",
    }
    for a, b in renames.items():
        if a in df.columns and b not in df.columns:
            df = df.rename(columns={a: b})
    return df


def _load_or_generate_dataset() -> pd.DataFrame:
    if DEFAULT_DATASET_PATH.exists():
        df = pd.read_csv(DEFAULT_DATASET_PATH)
        # If the bundled CSV is very small, auto-generate a fuller dataset for better training.
        if len(df) >= 120:
            return df
        df2 = generate_sample_dataset(n_days=365)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df2.to_csv(DEFAULT_DATASET_PATH, index=False)
        return df2
    df = generate_sample_dataset()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_DATASET_PATH, index=False)
    return df


def _ensure_model_trained(df_for_training: pd.DataFrame) -> Dict[str, Any]:
    if MODEL_PATH.exists() and META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        if int(meta.get("trained_rows", 0)) >= 120:
            return meta
        # Re-train if the previously trained model used a tiny dataset
        return train_from_dataframe(df_for_training)
    return train_from_dataframe(df_for_training)


def _build_forecast_frame(
    history_df: pd.DataFrame,
    weather_daily: Dict[str, Any],
    crop_type: str,
    pesticide_usage: float,
) -> pd.DataFrame:
    daily = weather_daily["daily"]
    times = pd.to_datetime(daily["time"])
    df_future = pd.DataFrame(
        {
            "date": times,
            "temperature": daily["temperature_2m_mean"],
            "humidity": daily["relative_humidity_2m_mean"],
            "rainfall": daily["precipitation_sum"],
            "wind_speed": daily["wind_speed_10m_max"],
            "crop_type": crop_type,
            "pesticide_usage": pesticide_usage,
            # trap_count is unknown (target). We'll set placeholder and compute lag/rolling from history.
            "trap_count": np.nan,
        }
    )

    # Seed lags/rolling features using last known trap_count
    hist = basic_cleaning(_standardize_uploaded_df(history_df))
    hist = add_time_features(hist)
    hist = add_lag_and_rolling_features(hist)

    last_trap = float(hist["trap_count"].dropna().iloc[-1]) if hist["trap_count"].notna().any() else 10.0

    # Create a combined frame to compute rolling features consistently
    combined = pd.concat([hist[["date"] + NUM_COLS_BASE + CAT_COLS_BASE], df_future], ignore_index=True)
    combined = basic_cleaning(combined)
    combined = add_time_features(combined)
    combined["trap_count"] = combined["trap_count"].fillna(last_trap)
    combined = add_lag_and_rolling_features(combined)

    future_enriched = combined.iloc[-len(df_future) :].copy()
    # For prediction time, we must remove target column
    future_features = future_enriched.drop(columns=["trap_count"])
    return future_features


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/dataset/sample")
def get_or_create_sample_dataset(n_days: int = Query(365, ge=30, le=2000)):
    df = generate_sample_dataset(n_days=n_days)
    return {"preview": df.head(20).to_dict(orient="records"), "rows": int(len(df))}


@app.get("/weather")
def get_weather(lat: float = Query(...), lon: float = Query(...)):
    try:
        data = fetch_open_meteo_daily(lat, lon)
        daily = data["daily"]
        # Provide today's values if available
        out = {
            "timezone": data.get("timezone"),
            "days": [
                {
                    "date": daily["time"][i],
                    "temperature": daily["temperature_2m_mean"][i],
                    "humidity": daily["relative_humidity_2m_mean"][i],
                    "rainfall": daily["precipitation_sum"][i],
                    "wind_speed": daily["wind_speed_10m_max"][i],
                }
                for i in range(min(7, len(daily["time"])))
            ],
        }
        return out
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/train")
async def train_model(file: Optional[UploadFile] = File(None)):
    """
    Train the model from an uploaded CSV.
    If no file is uploaded, a realistic sample dataset is generated.
    """
    try:
        if file is None:
            df = _load_or_generate_dataset()
        else:
            content = await file.read()
            df = pd.read_csv(io.BytesIO(content))
        df = _standardize_uploaded_df(df)
        meta = train_from_dataframe(df)
        return {"message": "Model trained successfully", "meta": meta}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/forecast")
async def forecast(
    lat: float = Query(...),
    lon: float = Query(...),
    crop_type: str = Query("Rice"),
    pesticide_usage: float = Query(0.35, ge=0.0, le=1.0),
    file: Optional[UploadFile] = File(None),
):
    """
    Returns a 7-day forecast using Open-Meteo weather + field inputs.
    If no CSV is uploaded, uses the auto-generated sample dataset.
    """
    try:
        if file is None:
            df_hist = _load_or_generate_dataset()
        else:
            content = await file.read()
            df_hist = pd.read_csv(io.BytesIO(content))
        df_hist = _standardize_uploaded_df(df_hist)

        # Ensure model exists (train once if needed)
        meta = _ensure_model_trained(df_hist)
        pipe, _ = load_model()

        weather = fetch_open_meteo_daily(lat, lon)
        X_future = _build_forecast_frame(df_hist, weather, crop_type=crop_type, pesticide_usage=pesticide_usage)

        # Align feature columns to what training used (drop extras, add missing as NaN)
        feature_cols = meta.get("feature_cols")
        if not feature_cols:
            prepared = prepare_training_frame(df_hist)
            feature_cols = prepared.feature_cols

        X_future = X_future.copy()
        for c in feature_cols:
            if c not in X_future.columns:
                X_future[c] = np.nan
        X_future = X_future[feature_cols]

        preds = pipe.predict(X_future)
        preds = np.clip(preds, 0, 150)

        forecast_rows = []
        for i, p in enumerate(preds.tolist()):
            lvl = risk_level(float(p))
            forecast_rows.append(
                {
                    "date": str(pd.to_datetime(weather["daily"]["time"][i]).date()),
                    "predicted_trap_count": float(round(p, 2)),
                    "risk_level": lvl,
                    "risk_color": risk_color(lvl),
                }
            )

        # Correlation (numeric only) from history
        hist_clean = basic_cleaning(df_hist)
        numeric_cols = [c for c in NUM_COLS_BASE if c in hist_clean.columns]
        corr = (
            hist_clean[numeric_cols]
            .corr(numeric_only=True)
            .round(3)
            .fillna(0)
            .to_dict()
        )

        return {
            "weather_daily": {
                "days": [
                    {
                        "date": weather["daily"]["time"][i],
                        "temperature": weather["daily"]["temperature_2m_mean"][i],
                        "humidity": weather["daily"]["relative_humidity_2m_mean"][i],
                        "rainfall": weather["daily"]["precipitation_sum"][i],
                        "wind_speed": weather["daily"]["wind_speed_10m_max"][i],
                    }
                    for i in range(min(7, len(weather["daily"]["time"])))
                ]
            },
            "metrics": meta.get("metrics", {}),
            "feature_importance": meta.get("feature_importance", []),
            "forecast": forecast_rows,
            "correlation": corr,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/report")
def download_report(
    lat: float = Query(...),
    lon: float = Query(...),
    crop_type: str = Query("Rice"),
    pesticide_usage: float = Query(0.35, ge=0.0, le=1.0),
):
    """
    Beginner-friendly: downloads report based on sample dataset + current 7-day weather.
    For custom CSV uploads, call /forecast first in the UI and download from there.
    """
    df_hist = _load_or_generate_dataset()
    meta = _ensure_model_trained(df_hist)
    pipe, _ = load_model()
    weather = fetch_open_meteo_daily(lat, lon)
    X_future = _build_forecast_frame(df_hist, weather, crop_type=crop_type, pesticide_usage=pesticide_usage)

    feature_cols = meta.get("feature_cols")
    if not feature_cols:
        prepared = prepare_training_frame(df_hist)
        feature_cols = prepared.feature_cols
    for c in feature_cols:
        if c not in X_future.columns:
            X_future[c] = np.nan
    X_future = X_future[feature_cols]
    preds = np.clip(pipe.predict(X_future), 0, 150)

    out = pd.DataFrame(
        {
            "date": [str(pd.to_datetime(t).date()) for t in weather["daily"]["time"][: len(preds)]],
            "predicted_trap_count": np.round(preds, 2),
        }
    )
    out["risk_level"] = out["predicted_trap_count"].apply(lambda v: risk_level(float(v)))

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)

    filename = f"pest_forecast_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )

