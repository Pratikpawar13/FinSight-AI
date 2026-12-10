import { useCallback, useEffect, useState } from "react";
import {
  acknowledgeWarning,
  evaluateWarnings,
  fetchWarnings,
} from "../services/api";
import { formatDateTime } from "../utils/format";

function severityBadgeClass(severity) {
  if (severity === "critical") return "badge-err";
  if (severity === "high" || severity === "medium") return "badge-warn";
  return "badge-neutral";
}

export default function AlertsPage({ selectedBusinessId }) {
  const [warnings, setWarnings] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadWarnings = useCallback(async () => {
    if (!selectedBusinessId) return;
    setError("");
    try {
      const res = await fetchWarnings(selectedBusinessId);
      setWarnings(res.warnings || []);
    } catch (err) {
      setError(err.message);
    }
  }, [selectedBusinessId]);

  useEffect(() => {
    loadWarnings();
  }, [loadWarnings]);

  async function handleEvaluate() {
    if (!selectedBusinessId) return;
    setLoading(true);
    setError("");
    try {
      const res = await evaluateWarnings(selectedBusinessId);
      setWarnings(res.warnings || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleAcknowledge(warningId, nextState) {
    try {
      await acknowledgeWarning(warningId, nextState);
      await loadWarnings();
    } catch (err) {
      setError(err.message);
    }
  }

  if (!selectedBusinessId) {
    return <div className="notice-box">Select a business to inspect financial warnings.</div>;
  }

  return (
    <div>
      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">Early Financial Warning System</h2>
            <p className="card-meta">
              Rule-based financial stress signals backed by cash balance, 30-day forecast,
              receivables delay, EMI coverage, and anomaly activity.
            </p>
            <p className="helper-text">
              Click Run Warning Evaluation to check this business against transparent risk rules,
              inspect the numbers in Evidence Indicators, and click Acknowledge once reviewed.
            </p>
          </div>
          <button
            type="button"
            className="btn-primary"
            disabled={loading}
            onClick={handleEvaluate}
          >
            {loading ? "Evaluating..." : "Run Warning Evaluation"}
          </button>
        </div>
      </div>

      {error && <div className="notice-box notice-error">{error}</div>}

      <div className="card">
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Severity</th>
                <th>Warning Type</th>
                <th>Explanation</th>
                <th>Evidence Indicators</th>
                <th>Status</th>
                <th>Evaluated At</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {warnings.map((w) => (
                <tr key={w.warning_id}>
                  <td>
                    <span className={`badge ${severityBadgeClass(w.severity)}`}>
                      {w.severity}
                    </span>
                  </td>
                  <td>{w.warning_type}</td>
                  <td>{w.message}</td>
                  <td>
                    <div style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                      {Object.entries(w.evidence || {}).map(([k, v]) => (
                        <div key={k}>
                          <strong>{k}:</strong> {String(v)}
                        </div>
                      ))}
                    </div>
                  </td>
                  <td>
                    <span
                      className={`badge ${
                        w.is_acknowledged ? "badge-ok" : "badge-warn"
                      }`}
                    >
                      {w.is_acknowledged ? "Reviewed" : "Open"}
                    </span>
                  </td>
                  <td>{formatDateTime(w.created_at)}</td>
                  <td>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => handleAcknowledge(w.warning_id, !w.is_acknowledged)}
                    >
                      {w.is_acknowledged ? "Reopen" : "Acknowledge"}
                    </button>
                  </td>
                </tr>
              ))}
              {warnings.length === 0 && (
                <tr>
                  <td colSpan={7}>
                    No stored warnings for this business yet. Click &ldquo;Run Warning
                    Evaluation&rdquo; to evaluate current financial indicators.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
