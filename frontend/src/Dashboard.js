import React, { useEffect, useMemo, useState } from "react";
import UploadComponent from "./UploadComponent";
import WeatherPanel from "./WeatherPanel";
import ChartsComponent from "./ChartsComponent";

const API_BASE =
  process.env.REACT_APP_API_URL?.replace(/\/$/, "") || "http://127.0.0.1:8000";

function riskBadge(level) {
  const l = (level || "").toLowerCase();
  if (l === "low") return "badge badgeLow";
  if (l === "medium") return "badge badgeMed";
  return "badge badgeHigh";
}

export default function Dashboard() {
  const [lat, setLat] = useState(17.385); // Hyderabad default
  const [lon, setLon] = useState(78.487);
  const [cropType, setCropType] = useState("Rice");
  const [pesticideUsage, setPesticideUsage] = useState(0.35);
  const [file, setFile] = useState(null);

  const [weather, setWeather] = useState(null);
  const [forecast, setForecast] = useState([]);
  const [metrics, setMetrics] = useState(null);
  const [featureImportance, setFeatureImportance] = useState([]);
  const [correlation, setCorrelation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const highestRisk = useMemo(() => {
    if (!forecast?.length) return null;
    const order = { Low: 0, Medium: 1, High: 2 };
    return forecast.reduce((best, cur) =>
      order[cur.risk_level] > order[best.risk_level] ? cur : best
    );
  }, [forecast]);

  async function fetchWeather() {
    setError("");
    const res = await fetch(`${API_BASE}/weather?lat=${lat}&lon=${lon}`);
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    setWeather(data);
  }

  async function runForecast() {
    setLoading(true);
    setError("");
    try {
      const form = new FormData();
      if (file) form.append("file", file);
      const url = `${API_BASE}/forecast?lat=${lat}&lon=${lon}&crop_type=${encodeURIComponent(
        cropType
      )}&pesticide_usage=${pesticideUsage}`;
      const res = await fetch(url, { method: "POST", body: form });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setForecast(data.forecast || []);
      setMetrics(data.metrics || null);
      setFeatureImportance(data.feature_importance || []);
      setCorrelation(data.correlation || null);
      setWeather({ timezone: data.weather_daily?.timezone, days: data.weather_daily?.days || [] });
    } catch (e) {
      setError(e.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  async function downloadReport() {
    setError("");
    const url = `${API_BASE}/report?lat=${lat}&lon=${lon}&crop_type=${encodeURIComponent(
      cropType
    )}&pesticide_usage=${pesticideUsage}`;
    window.open(url, "_blank");
  }

  useEffect(() => {
    fetchWeather().catch(() => {});
  }, []);

  return (
    <div className="grid">
      <section className="card span2">
        <div className="cardHeader">
          <div>
            <div className="cardTitle">Inputs</div>
            <div className="cardSub">Upload CSV or use auto-generated sample data</div>
          </div>
          <div className="actions">
            <button className="btn btnPrimary" onClick={runForecast} disabled={loading}>
              {loading ? "Forecasting..." : "Run 7‑Day Forecast"}
            </button>
            <button className="btn" onClick={downloadReport}>
              Download Report (CSV)
            </button>
          </div>
        </div>

        <div className="inputsRow">
          <div className="field">
            <label>Latitude</label>
            <input value={lat} onChange={(e) => setLat(e.target.value)} />
          </div>
          <div className="field">
            <label>Longitude</label>
            <input value={lon} onChange={(e) => setLon(e.target.value)} />
          </div>
          <div className="field">
            <label>Crop Type</label>
            <select value={cropType} onChange={(e) => setCropType(e.target.value)}>
              <option>Rice</option>
              <option>Wheat</option>
              <option>Cotton</option>
              <option>Maize</option>
              <option>Sugarcane</option>
            </select>
          </div>
          <div className="field">
            <label>Pesticide Usage (0–1)</label>
            <input
              type="number"
              step="0.01"
              min="0"
              max="1"
              value={pesticideUsage}
              onChange={(e) => setPesticideUsage(e.target.value)}
            />
          </div>
        </div>

        <UploadComponent file={file} setFile={setFile} />

        {error ? (
          <div className="alert alertError">
            <div className="alertTitle">Error</div>
            <div className="alertText">{error}</div>
          </div>
        ) : null}
      </section>

      <section className="card">
        <div className="cardTitle">Weather (Open‑Meteo)</div>
        <WeatherPanel weather={weather} />
      </section>

      <section className="card">
        <div className="cardTitle">Risk Alert</div>
        {highestRisk ? (
          <div className={`riskBox ${highestRisk.risk_color}`}>
            <div className="riskTop">
              <span className={riskBadge(highestRisk.risk_level)}>
                {highestRisk.risk_level} Risk
              </span>
              <div className="riskValue">
                Predicted Pest Index: <b>{highestRisk.predicted_trap_count}</b>
              </div>
            </div>
            <div className="riskHint">
              Tip: High risk days may need early scouting, pheromone trap checks, and preventive measures.
            </div>
          </div>
        ) : (
          <div className="muted">Run forecast to view risk level.</div>
        )}
      </section>

      <section className="card span2">
        <ChartsComponent
          forecast={forecast}
          featureImportance={featureImportance}
          correlation={correlation}
        />
      </section>

      <section className="card span2">
        <div className="cardHeader">
          <div>
            <div className="cardTitle">Prediction Table</div>
            <div className="cardSub">7‑day pest population forecast with risk levels</div>
          </div>
          {metrics ? (
            <div className="metrics">
              <div className="metric">
                <div className="metricLabel">MAE</div>
                <div className="metricValue">{metrics.mae?.toFixed?.(2) ?? metrics.mae}</div>
              </div>
              <div className="metric">
                <div className="metricLabel">RMSE</div>
                <div className="metricValue">{metrics.rmse?.toFixed?.(2) ?? metrics.rmse}</div>
              </div>
              <div className="metric">
                <div className="metricLabel">R²</div>
                <div className="metricValue">{metrics.r2?.toFixed?.(3) ?? metrics.r2}</div>
              </div>
            </div>
          ) : null}
        </div>

        <div className="tableWrap">
          <table className="table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Predicted Pest Index</th>
                <th>Risk Level</th>
              </tr>
            </thead>
            <tbody>
              {forecast?.length ? (
                forecast.map((r) => (
                  <tr key={r.date}>
                    <td>{r.date}</td>
                    <td>{r.predicted_trap_count}</td>
                    <td>
                      <span className={riskBadge(r.risk_level)}>{r.risk_level}</span>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan="3" className="muted">
                    No forecast yet. Upload CSV (optional) and click “Run 7‑Day Forecast”.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card span2">
        <div className="cardTitle">What influences pest growth?</div>
        <div className="explainGrid">
          <div className="explainCard">
            <div className="explainTitle">Model explanation (simple)</div>
            <div className="explainText">
              The model learns patterns between <b>weather</b> and <b>trap counts</b>. Higher
              temperature and humidity typically increase pest activity, while rainfall and wind
              can either increase breeding conditions or reduce movement depending on intensity.
            </div>
          </div>
          <div className="explainCard">
            <div className="explainTitle">How to read feature importance</div>
            <div className="explainText">
              The <b>Feature Importance</b> chart shows which inputs most affect predictions.
              “Lag” and “Rolling” features represent recent past trends (e.g., last 3–7 days),
              which are often strong signals for outbreaks.
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

