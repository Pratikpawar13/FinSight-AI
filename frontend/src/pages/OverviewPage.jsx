import { useEffect, useState } from "react";
import {
  fetchFinancialHealth,
  fetchPipelineRuns,
  fetchRegisteredModels,
} from "../services/api";
import { formatDateTime, formatINR } from "../utils/format";

export default function OverviewPage({
  activeMode,
  selectedBusinessId,
  apiHealth,
  dbHealth,
  healthLoading,
  onNavigate,
}) {
  const [health, setHealth] = useState(null);
  const [models, setModels] = useState([]);
  const [runs, setRuns] = useState([]);
  const [showGuide, setShowGuide] = useState(true);
  const [err, setErr] = useState("");

  useEffect(() => {
    let active = true;
    Promise.all([
      selectedBusinessId ? fetchFinancialHealth(selectedBusinessId) : Promise.resolve(null),
      fetchRegisteredModels().catch(() => ({ models: [] })),
      fetchPipelineRuns(5).catch(() => ({ pipeline_runs: [] })),
    ])
      .then(([hRes, mRes, rRes]) => {
        if (!active) return;
        setHealth(hRes);
        setModels((mRes?.models || []).filter((m) => m.is_active));
        setRuns(rRes?.pipeline_runs || []);
        setErr("");
      })
      .catch((e) => {
        if (active) setErr(e.message);
      });
    return () => {
      active = false;
    };
  }, [selectedBusinessId]);

  const apiConnected = Boolean(apiHealth?.ok && apiHealth?.data?.status === "ok");
  const dbConnected = Boolean(
    dbHealth?.ok && dbHealth?.data?.database_status === "connected"
  );

  return (
    <div>
      {err && <div className="notice-box notice-error">{err}</div>}

      <div className="card">
        <div className="section-header" style={{ marginBottom: showGuide ? 6 : 0 }}>
          <div>
            <h2 className="section-title">How to Use FinSight AI</h2>
            <p className="helper-text">
              Follow these 4 steps to review an SME&apos;s cash position, forecast liquidity, check
              warnings, or evaluate loan risk.
            </p>
          </div>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setShowGuide((prev) => !prev)}
          >
            {showGuide ? "Hide Guide" : "Show Guide"}
          </button>
        </div>

        {showGuide && (
          <div className="guide-grid">
            <div className="guide-step">
              <div>
                <p className="guide-step-title">1. Pick a Business</p>
                <p className="guide-step-desc">
                  Use the <strong>Business</strong> dropdown in the top bar (e.g. SME001) or upload
                  your own CSV in Settings.
                </p>
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("settings")}
              >
                Onboard / Upload CSV
              </button>
            </div>

            <div className="guide-step">
              <div>
                <p className="guide-step-title">2. Check Cash &amp; Forecast</p>
                <p className="guide-step-desc">
                  Review revenue, expenses, and EMIs, then project cash 7–90 days ahead or test
                  late customer payments.
                </p>
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("cashflow")}
              >
                Open Forecast
              </button>
            </div>

            <div className="guide-step">
              <div>
                <p className="guide-step-title">3. Review Anomalies &amp; Alerts</p>
                <p className="guide-step-desc">
                  Scan transactions for unusual spikes and run rule-based early financial warnings.
                </p>
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("alerts")}
              >
                View Alerts
              </button>
            </div>

            <div className="guide-step">
              <div>
                <p className="guide-step-title">4. Credit Risk &amp; ETL Audit</p>
                <p className="guide-step-desc">
                  Estimate borrower default risk with SHAP explanations or inspect data pipeline
                  quality reports.
                </p>
              </div>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("credit-risk")}
              >
                Assess Credit Risk
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="grid-cards">
        <div className="card">
          <p className="card-label">API &amp; Database</p>
          <p className="card-value">
            {healthLoading ? (
              <span className="badge badge-warn">Checking</span>
            ) : apiConnected && dbConnected ? (
              <span className="badge badge-ok">Operational</span>
            ) : (
              <span className="badge badge-err">Degraded</span>
            )}
          </p>
          <p className="card-meta">
            {dbHealth?.data?.database_detail || "PostgreSQL status"}
          </p>
        </div>

        <div className="card">
          <p className="card-label">Active Perspective</p>
          <p className="card-value">{activeMode?.label || "SME Owner"}</p>
          <p className="card-meta">{activeMode?.description}</p>
        </div>

        <div className="card">
          <p className="card-label">Selected SME Cash Balance</p>
          <p className="card-value num">
            {health ? formatINR(health.current_unified_balance) : "—"}
          </p>
          <p className="card-meta">
            {health
              ? `${health.business_name} (${health.health_status})`
              : "Select a business above"}
          </p>
        </div>

        <div className="card">
          <p className="card-label">Active ML Models</p>
          <p className="card-value num">{models.length}</p>
          <p className="card-meta">Registered active artifacts in PostgreSQL</p>
        </div>
      </div>

      {health && (
        <div className="card">
          <div className="section-header">
            <h2 className="section-title">
              Selected Business Snapshot — {health.business_name} ({health.business_id})
            </h2>
            <div className="inline-row">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("financial-health")}
              >
                Open Financial Health
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onNavigate("cashflow")}
              >
                Open Cash Flow Forecast
              </button>
            </div>
          </div>
          <div className="grid-cards" style={{ marginBottom: 0 }}>
            <div>
              <p className="card-label">Total Revenue</p>
              <p className="card-value num">{formatINR(health.total_revenue)}</p>
            </div>
            <div>
              <p className="card-label">Operating Expenses</p>
              <p className="card-value num">{formatINR(health.total_operating_expenses)}</p>
            </div>
            <div>
              <p className="card-label">Loan Repayments Paid</p>
              <p className="card-value num">{formatINR(health.total_loan_repayments)}</p>
            </div>
            <div>
              <p className="card-label">Outstanding Receivables</p>
              <p className="card-value num">{formatINR(health.outstanding_receivables)}</p>
            </div>
          </div>
        </div>
      )}

      <div className="grid-two">
        <div className="card">
          <div className="section-header">
            <h2 className="section-title">Active ML Model Registry</h2>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onNavigate("credit-risk")}
            >
              Assess Credit Risk
            </button>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Module</th>
                  <th>Model (Version)</th>
                  <th>Dataset</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.model_id}>
                    <td>{m.module_name}</td>
                    <td style={{ wordBreak: "break-word" }}>
                      {m.model_name} <span className="card-meta">({m.version})</span>
                    </td>
                    <td>{m.dataset_source}</td>
                  </tr>
                ))}
                {models.length === 0 && (
                  <tr>
                    <td colSpan={3}>No active models found.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="section-header">
            <h2 className="section-title">Recent ETL Pipeline Runs</h2>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onNavigate("pipeline")}
            >
              Inspect Pipeline
            </button>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Status</th>
                  <th>Processed</th>
                  <th>Started</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr key={r.batch_id}>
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
                    <td className="num">{r.records_processed.toLocaleString()}</td>
                    <td>{formatDateTime(r.started_at)}</td>
                  </tr>
                ))}
                {runs.length === 0 && (
                  <tr>
                    <td colSpan={4}>No pipeline executions recorded.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
