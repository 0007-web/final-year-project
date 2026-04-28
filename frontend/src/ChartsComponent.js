import React, { useMemo } from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Tooltip,
  Legend,
} from "chart.js";
import { Line, Bar } from "react-chartjs-2";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Tooltip,
  Legend
);

function corrToPairs(correlation) {
  if (!correlation) return [];
  const target = "trap_count";
  const keys = Object.keys(correlation).filter((k) => k !== target);
  return keys
    .map((k) => ({
      feature: k,
      value: correlation?.[target]?.[k] ?? 0,
    }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 8);
}

export default function ChartsComponent({ forecast, featureImportance, correlation }) {
  const forecastChart = useMemo(() => {
    const labels = (forecast || []).map((r) => r.date);
    const values = (forecast || []).map((r) => r.predicted_trap_count);
    return {
      data: {
        labels,
        datasets: [
          {
            label: "Predicted Pest Index (7 days)",
            data: values,
            borderColor: "#1c7c54",
            backgroundColor: "rgba(28, 124, 84, 0.15)",
            fill: true,
            tension: 0.35,
            pointRadius: 3,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: true } },
        scales: {
          y: { beginAtZero: true },
        },
      },
    };
  }, [forecast]);

  const fiChart = useMemo(() => {
    const top = (featureImportance || []).slice(0, 12);
    return {
      data: {
        labels: top.map((x) => x.feature.replace("num__", "").replace("cat__", "")),
        datasets: [
          {
            label: "Feature importance (top)",
            data: top.map((x) => x.importance),
            backgroundColor: "#2f9e44",
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { maxRotation: 45, minRotation: 45 } },
          y: { beginAtZero: true },
        },
      },
    };
  }, [featureImportance]);

  const corrChart = useMemo(() => {
    const pairs = corrToPairs(correlation);
    return {
      data: {
        labels: pairs.map((p) => p.feature),
        datasets: [
          {
            label: "Correlation with trap_count",
            data: pairs.map((p) => p.value),
            backgroundColor: pairs.map((p) =>
              p.value >= 0 ? "rgba(28,124,84,0.85)" : "rgba(220,53,69,0.75)"
            ),
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          y: { min: -1, max: 1 },
        },
      },
    };
  }, [correlation]);

  return (
    <div className="chartsGrid">
      <div className="chartCard">
        <div className="chartTitle">7‑Day Pest Forecast</div>
        {forecast?.length ? <Line data={forecastChart.data} options={forecastChart.options} /> : <div className="muted">Run forecast to view chart.</div>}
      </div>

      <div className="chartCard">
        <div className="chartTitle">Feature Importance</div>
        {featureImportance?.length ? (
          <Bar data={fiChart.data} options={fiChart.options} />
        ) : (
          <div className="muted">Train/forecast to view feature importance.</div>
        )}
      </div>

      <div className="chartCard">
        <div className="chartTitle">Weather vs Pest Correlation</div>
        {correlation ? (
          <Bar data={corrChart.data} options={corrChart.options} />
        ) : (
          <div className="muted">Run forecast to view correlations.</div>
        )}
      </div>
    </div>
  );
}

