import React from "react";

export default function UploadComponent({ file, setFile }) {
  return (
    <div className="uploadBox">
      <div className="uploadTitle">CSV Upload</div>
      <div className="uploadHint">
        Required columns: <code>temperature</code>, <code>humidity</code>, <code>rainfall</code>,{" "}
        <code>wind_speed</code>, <code>trap_count</code>, <code>crop_type</code>,{" "}
        <code>pesticide_usage</code>. Optional: <code>date</code>.
      </div>
      <div className="uploadRow">
        <input
          type="file"
          accept=".csv"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
        />
        {file ? <div className="filePill">{file.name}</div> : <div className="muted">No file selected</div>}
        {file ? (
          <button className="btn btnGhost" onClick={() => setFile(null)}>
            Clear
          </button>
        ) : null}
      </div>
    </div>
  );
}

