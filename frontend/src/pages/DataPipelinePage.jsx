import { useEffect, useState } from "react";
import {
  fetchOlistSellers,
  fetchPipelineRuns,
  fetchQualityReportByBatch,
  fetchRegisteredModels,
} from "../services/api";
import { formatDateTime, formatNumber } from "../utils/format";

export default function DataPipelinePage() {
  const [runs, setRuns] = useState([]);
  const [models, setModels] = useState([]);
  const [sellers, setSellers] = useState([]);
  const [selectedReport, setSelectedReport] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([
      fetchPipelineRuns(30),
      fetchRegisteredModels(),
      fetchOlistSellers(10),
    ])
      .then(([rRes, mRes, sRes]) => {
        setRuns(rRes.pipeline_runs || []);
        setModels(mRes.models || []);
        setSellers(sRes.sellers || []);
      })
      .catch((err) => setError(err.message));
  }, []);

  async function handleInspectBatch(batchId) {
    setError("");
    try {
      const report = await fetchQualityReportByBatch(batchId);
      setSelectedReport(report);
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div>
      {error && <div className="notice-box notice-error">{error}</div>}

      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">ETL Pipeline Execution History</h2>
            <p className="card-meta">
              Tracks received, processed, skipped duplicate, and quarantined records per batch.
            </p>
            <p className="helper-text">
              Click Inspect Quality on any batch row to view validation checks and rejected sample
              records. Active ML models and Olist seller summaries appear below.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Batch ID</th>
                <th>Dataset</th>
                <th>Status</th>
                <th>Received</th>
                <th>Processed</th>
                <th>Skipped Dup</th>
                <th>Rejected</th>
                <th>Started</th>
                <th>Report</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.batch_id}>
                  <td style={{ maxWidth: 190, wordBreak: "break-all" }}>
                    <code style={{ fontSize: "0.76rem" }}>{r.batch_id}</code>
                  </td>
                  <td>{r.source_dataset}</td>
                  <td>
                    <span
                      className={`badge ${
                        r.status === "success" ? "badge-ok" : "badge-err"
                      }`}
                    >
                      {r.status}
                    </span>
                  </td>
                  <td className="num">{r.records_received.toLocaleString()}</td>
                  <td className="num">{r.records_processed.toLocaleString()}</td>
                  <td className="num">{r.records_skipped_duplicate.toLocaleString()}</td>
                  <td className="num">{r.records_rejected.toLocaleString()}</td>
                  <td>{formatDateTime(r.started_at)}</td>
                  <td>
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => handleInspectBatch(r.batch_id)}
                    >
                      Inspect Quality
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {selectedReport && (
        <div className="card">
          <div className="section-header">
            <h3 className="section-title">
              Data Quality Report — {selectedReport.batch_id}
            </h3>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setSelectedReport(null)}
            >
              Close
            </button>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Check Name</th>
                  <th>Outcome</th>
                  <th>Affected Records</th>
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {selectedReport.checks.map((c, idx) => (
                  <tr key={idx}>
                    <td>{c.check_name}</td>
                    <td>
                      <span className={`badge ${c.passed ? "badge-ok" : "badge-warn"}`}>
                        {c.passed ? "Passed" : "Flagged"}
                      </span>
                    </td>
                    <td className="num">{c.affected_records.toLocaleString()}</td>
                    <td>
                      <code>{JSON.stringify(c.details)}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {selectedReport.quarantine_sample?.length > 0 && (
            <div style={{ marginTop: 14 }}>
              <h4 className="section-title" style={{ marginBottom: 8 }}>
                Quarantined Records Sample
              </h4>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Table</th>
                      <th>Rejection Reason</th>
                      <th>Raw Payload</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedReport.quarantine_sample.slice(0, 5).map((q, idx) => (
                      <tr key={idx}>
                        <td>{q.table_name}</td>
                        <td>{q.rejection_reason}</td>
                        <td>
                          <code>{JSON.stringify(q.raw_payload)}</code>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      <div className="grid-two">
        <div className="card">
          <h3 className="section-title" style={{ marginBottom: 10 }}>
            Model Training Registry
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Module</th>
                  <th>Model</th>
                  <th>Dataset</th>
                  <th>Active</th>
                  <th>Trained</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.model_id}>
                    <td>{m.module_name}</td>
                    <td>{m.model_name}</td>
                    <td>{m.dataset_source}</td>
                    <td>
                      <span className={`badge ${m.is_active ? "badge-ok" : "badge-neutral"}`}>
                        {m.is_active ? "Active" : "Archived"}
                      </span>
                    </td>
                    <td>{formatDateTime(m.trained_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="section-title" style={{ marginBottom: 10 }}>
            Olist Multi-Table Seller Warehouse (Top 10 by GMV, BRL)
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Seller ID</th>
                  <th>State</th>
                  <th>Orders</th>
                  <th>GMV (BRL)</th>
                  <th>Avg Review</th>
                </tr>
              </thead>
              <tbody>
                {sellers.map((s) => (
                  <tr key={s.seller_id}>
                    <td>
                      <code>{s.seller_id.slice(0, 10)}...</code>
                    </td>
                    <td>{s.seller_state}</td>
                    <td className="num">{s.total_orders}</td>
                    <td className="num">{formatNumber(s.total_gmv, 2)}</td>
                    <td className="num">
                      {s.avg_review_score ? s.avg_review_score.toFixed(2) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
