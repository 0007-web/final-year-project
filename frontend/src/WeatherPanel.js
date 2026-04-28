import React from "react";

export default function WeatherPanel({ weather }) {
  if (!weather?.days?.length) {
    return <div className="muted">Weather will appear here after loading/forecast.</div>;
  }

  const today = weather.days[0];
  return (
    <div>
      <div className="weatherTop">
        <div className="weatherBig">
          <div className="weatherLabel">Today</div>
          <div className="weatherValue">{today.temperature?.toFixed?.(1) ?? today.temperature}°C</div>
        </div>
        <div className="weatherMini">
          <div className="pill">Humidity: {today.humidity?.toFixed?.(0) ?? today.humidity}%</div>
          <div className="pill">Rainfall: {today.rainfall?.toFixed?.(1) ?? today.rainfall} mm</div>
          <div className="pill">Wind: {today.wind_speed?.toFixed?.(1) ?? today.wind_speed} m/s</div>
        </div>
      </div>

      <div className="weatherList">
        {weather.days.slice(0, 7).map((d) => (
          <div key={d.date} className="weatherDay">
            <div className="weatherDate">{d.date}</div>
            <div className="weatherStat">{(d.temperature?.toFixed?.(1) ?? d.temperature) + "°C"}</div>
            <div className="weatherStat">{(d.humidity?.toFixed?.(0) ?? d.humidity) + "%"}</div>
            <div className="weatherStat">{(d.rainfall?.toFixed?.(1) ?? d.rainfall) + "mm"}</div>
            <div className="weatherStat">{(d.wind_speed?.toFixed?.(1) ?? d.wind_speed) + "m/s"}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

