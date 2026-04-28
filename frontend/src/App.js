import React from "react";
import Dashboard from "./Dashboard";
import "./styles.css";

export default function App() {
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brandMark">AgriAI</div>
          <div className="brandText">
            <div className="title">Pest Population Forecasting</div>
            <div className="subtitle">Weather + Field Data → 7‑Day Risk Alerts</div>
          </div>
        </div>
      </header>
      <main className="container">
        <Dashboard />
      </main>
      <footer className="footer">
        Built with FastAPI + LightGBM + React + Chart.js
      </footer>
    </div>
  );
}

