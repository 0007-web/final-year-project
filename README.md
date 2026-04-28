# AI-Powered Pest Population Forecasting (Final Year Project)

**Goal:** Predict pest outbreak risk (Low/Medium/High) for the next 7 days using **weather data (Open‑Meteo)** + **field inputs (CSV)**.

## Project Structure

- `backend/`
  - `main.py` (FastAPI API)
  - `preprocess.py` (cleaning + feature engineering)
  - `model.py` (LightGBM training helpers)
  - `train.py` (save/load model artifacts)
  - `pest_model.pkl` (auto-created after first train)
  - `requirements.txt`
- `frontend/`
  - `src/App.js`, `src/Dashboard.js`, `src/UploadComponent.js`, `src/ChartsComponent.js`, `src/WeatherPanel.js`
- `dataset/`
  - `pest_weather_dataset.csv` (sample dataset)

## Features (Implemented)

- **CSV upload** (or uses built-in sample dataset)
- **Real-time weather integration** via Open‑Meteo
- **Preprocessing**
  - duplicate removal
  - missing values handled (median/most-frequent)
  - normalization (StandardScaler)
  - categorical encoding (OneHot)
  - lag features + rolling averages
- **ML model:** LightGBM regressor
- **7‑day forecast** + **risk levels**
  - Low: 0–30 (Green)
  - Medium: 31–70 (Yellow)
  - High: 71+ (Red)
- **Evaluation metrics:** MAE, RMSE, R²
- **Dashboard charts**
  - 7‑day forecast line chart
  - feature importance bar chart
  - weather vs pest correlation bar chart
- **Report export:** download forecast CSV

## CSV Format

Required columns:
- `temperature`, `humidity`, `rainfall`, `wind_speed`, `trap_count`, `crop_type`, `pesticide_usage`

Optional:
- `date` (if missing, the backend auto-creates a daily date index)

## Run Locally (Beginner Friendly)

### 1) Backend (FastAPI)

Open PowerShell in the project root:

```bash
cd "C:\Users\LENOVO\Desktop\final year ppt\backend"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API docs (Swagger): `http://127.0.0.1:8000/docs`

### 2) Frontend (React)

Open a second terminal:

```bash
cd "C:\Users\LENOVO\Desktop\final year ppt\frontend"
npm install
setx REACT_APP_API_URL "http://127.0.0.1:8000"
npm start
```

Frontend: `http://127.0.0.1:3000`

## Deployment

### Backend on Render

- Create a new **Web Service**
- Root directory: `backend`
- Build command:

```bash
pip install -r requirements.txt
```

- Start command:

```bash
uvicorn main:app --host 0.0.0.0 --port 10000
```

### Frontend on Vercel

- Import the `frontend` folder as a Vercel project
- Set environment variable:
  - `REACT_APP_API_URL` = your Render backend URL (example: `https://your-backend.onrender.com`)

## Viva Tips (Explain Simply)

- **What problem?** Pest outbreaks cause huge crop loss; forecasting helps farmers act early.
- **Inputs?** Weather (temp/humidity/rain/wind) + field signals (trap counts, crop type, pesticide usage).
- **Model?** LightGBM learns non-linear patterns; lag + rolling features capture recent trend.
- **Output?** 7‑day predicted pest index + Low/Medium/High risk alerts + feature importance explanation.

