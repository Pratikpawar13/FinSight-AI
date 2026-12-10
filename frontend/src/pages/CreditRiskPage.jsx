import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchCreditRiskEvaluation,
  fetchCreditRiskHistory,
  predictCreditRisk,
} from "../services/api";
import { formatDateTime, formatPercent } from "../utils/format";

const DEFAULT_LC_FORM = {
  loan_amnt: 15000,
  term_months: 36,
  int_rate: 13.5,
  installment: 509,
  grade: "C",
  sub_grade: "C2",
  emp_length_years: 5,
  home_ownership: "RENT",
  annual_inc: 65000,
  verification_status: "Verified",
  purpose: "debt_consolidation",
  dti: 18.5,
  delinq_2yrs: 0,
  fico_mid: 690,
  open_acc: 8,
  pub_rec: 0,
  revol_bal: 10500,
  revol_util: 52.0,
  total_acc: 15,
  application_type: "Individual",
};

const DEFAULT_UCI_FORM = {
  limit_bal: 80000,
  sex: 2,
  education: 2,
  marriage: 1,
  age: 34,
  pay_0: 1,
  pay_2: 0,
  pay_3: 0,
  pay_4: 0,
  pay_5: 0,
  pay_6: 0,
  bill_amt1: 42000,
  bill_amt2: 40000,
  bill_amt3: 38000,
  bill_amt4: 35000,
  bill_amt5: 32000,
  bill_amt6: 30000,
  pay_amt1: 2000,
  pay_amt2: 2000,
  pay_amt3: 2000,
  pay_amt4: 2000,
  pay_amt5: 2000,
  pay_amt6: 2000,
};

function riskBadgeClass(band) {
  if (band === "Low") return "badge-ok";
  if (band === "Moderate") return "badge-warn";
  return "badge-err";
}

export default function CreditRiskPage({ selectedBusinessId }) {
  const [schema, setSchema] = useState("lending_club");
  const [lcForm, setLcForm] = useState(DEFAULT_LC_FORM);
  const [uciForm, setUciForm] = useState(DEFAULT_UCI_FORM);
  const [notes, setNotes] = useState("");
  const [attachBusiness, setAttachBusiness] = useState(false);

  const [prediction, setPrediction] = useState(null);
  const [history, setHistory] = useState([]);
  const [evaluation, setEvaluation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadReferenceData = useCallback(() => {
    Promise.all([
      fetchCreditRiskHistory(20).catch(() => ({ predictions: [] })),
      fetchCreditRiskEvaluation().catch(() => null),
    ]).then(([histRes, evalRes]) => {
      setHistory(histRes?.predictions || []);
      setEvaluation(evalRes);
    });
  }, []);

  useEffect(() => {
    loadReferenceData();
  }, [loadReferenceData]);

  async function handlePredict(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const features = schema === "lending_club" ? lcForm : uciForm;
      const res = await predictCreditRisk({
        dataset_schema: schema,
        business_id: attachBusiness && selectedBusinessId ? selectedBusinessId : null,
        analyst_notes: notes.trim() || null,
        features,
      });
      setPrediction(res);
      loadReferenceData();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const evalSection = evaluation?.[schema];
  const evalRows = evalSection?.metrics ? Object.entries(evalSection.metrics) : [];

  return (
    <div>
      <div className="notice-box">
        <strong>Decision Support Notice:</strong> Benchmark credit risk models are trained on
        LendingClub (US consumer loans) and UCI (Taiwanese credit cards) and are provided for
        analyst decision support only — never automated loan approvals or Indian SME underwriting.
      </div>

      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">Credit Risk Assessment</h2>
            <p className="helper-text">
              Step 1: Pick a benchmark model (LendingClub or UCI). Step 2: Review or edit the
              borrower numbers below. Step 3: Click Estimate Default Risk to see the score and SHAP
              reasons.
            </p>
          </div>
          <div className="inline-row">
            <select
              className="select-input"
              value={schema}
              onChange={(e) => {
                setSchema(e.target.value);
                setPrediction(null);
              }}
            >
              <option value="lending_club">LendingClub Origination Model</option>
              <option value="uci_credit_default">UCI Credit Card Benchmark Model</option>
            </select>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => {
                setLcForm(DEFAULT_LC_FORM);
                setUciForm(DEFAULT_UCI_FORM);
                setNotes("");
              }}
            >
              Reset Sample Inputs
            </button>
          </div>
        </div>

        <form onSubmit={handlePredict}>
          {schema === "lending_club" ? (
            <div className="form-grid">
              <div className="field-group">
                <label className="field-label">Loan Amount (USD)</label>
                <input
                  type="number"
                  className="number-input"
                  value={lcForm.loan_amnt}
                  onChange={(e) => setLcForm({ ...lcForm, loan_amnt: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Annual Income (USD)</label>
                <input
                  type="number"
                  className="number-input"
                  value={lcForm.annual_inc}
                  onChange={(e) => setLcForm({ ...lcForm, annual_inc: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Interest Rate (%)</label>
                <input
                  type="number"
                  step="0.1"
                  className="number-input"
                  value={lcForm.int_rate}
                  onChange={(e) => setLcForm({ ...lcForm, int_rate: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Term (Months)</label>
                <select
                  className="select-input"
                  value={lcForm.term_months}
                  onChange={(e) => setLcForm({ ...lcForm, term_months: Number(e.target.value) })}
                >
                  <option value={36}>36</option>
                  <option value={60}>60</option>
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Installment</label>
                <input
                  type="number"
                  className="number-input"
                  value={lcForm.installment}
                  onChange={(e) => setLcForm({ ...lcForm, installment: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">DTI (% — Debt-to-Income)</label>
                <input
                  type="number"
                  step="0.1"
                  className="number-input"
                  value={lcForm.dti}
                  onChange={(e) => setLcForm({ ...lcForm, dti: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">FICO Score (300–850)</label>
                <input
                  type="number"
                  className="number-input"
                  value={lcForm.fico_mid}
                  onChange={(e) => setLcForm({ ...lcForm, fico_mid: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Grade / Sub-grade</label>
                <div className="inline-row" style={{ gap: 6 }}>
                  <select
                    className="select-input"
                    value={lcForm.grade}
                    onChange={(e) =>
                      setLcForm({
                        ...lcForm,
                        grade: e.target.value,
                        sub_grade: `${e.target.value}2`,
                      })
                    }
                  >
                    {["A", "B", "C", "D", "E", "F", "G"].map((g) => (
                      <option key={g} value={g}>
                        {g}
                      </option>
                    ))}
                  </select>
                  <input
                    type="text"
                    className="text-input"
                    style={{ width: 70 }}
                    value={lcForm.sub_grade}
                    onChange={(e) => setLcForm({ ...lcForm, sub_grade: e.target.value })}
                  />
                </div>
              </div>
              <div className="field-group">
                <label className="field-label">Revolving Util (%)</label>
                <input
                  type="number"
                  step="0.1"
                  className="number-input"
                  value={lcForm.revol_util}
                  onChange={(e) => setLcForm({ ...lcForm, revol_util: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Home Ownership</label>
                <select
                  className="select-input"
                  value={lcForm.home_ownership}
                  onChange={(e) => setLcForm({ ...lcForm, home_ownership: e.target.value })}
                >
                  <option value="RENT">RENT</option>
                  <option value="MORTGAGE">MORTGAGE</option>
                  <option value="OWN">OWN</option>
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Purpose</label>
                <select
                  className="select-input"
                  value={lcForm.purpose}
                  onChange={(e) => setLcForm({ ...lcForm, purpose: e.target.value })}
                >
                  <option value="debt_consolidation">debt_consolidation</option>
                  <option value="small_business">small_business</option>
                  <option value="credit_card">credit_card</option>
                  <option value="home_improvement">home_improvement</option>
                  <option value="major_purchase">major_purchase</option>
                </select>
              </div>
              <div className="field-group">
                <label className="field-label">Analyst Notes</label>
                <input
                  type="text"
                  className="text-input"
                  placeholder="Optional review note"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </div>
            </div>
          ) : (
            <div className="form-grid">
              <div className="field-group">
                <label className="field-label">Credit Limit (LIMIT_BAL)</label>
                <input
                  type="number"
                  className="number-input"
                  value={uciForm.limit_bal}
                  onChange={(e) => setUciForm({ ...uciForm, limit_bal: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Age</label>
                <input
                  type="number"
                  className="number-input"
                  value={uciForm.age}
                  onChange={(e) => setUciForm({ ...uciForm, age: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Last Month Status (PAY_0: 0=on time, 2+=late)</label>
                <input
                  type="number"
                  min={-2}
                  max={8}
                  className="number-input"
                  value={uciForm.pay_0}
                  onChange={(e) => setUciForm({ ...uciForm, pay_0: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">2 Months Ago Status (PAY_2)</label>
                <input
                  type="number"
                  min={-2}
                  max={8}
                  className="number-input"
                  value={uciForm.pay_2}
                  onChange={(e) => setUciForm({ ...uciForm, pay_2: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Latest Bill Amount (BILL_AMT1)</label>
                <input
                  type="number"
                  className="number-input"
                  value={uciForm.bill_amt1}
                  onChange={(e) => setUciForm({ ...uciForm, bill_amt1: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Latest Payment Amount (PAY_AMT1)</label>
                <input
                  type="number"
                  className="number-input"
                  value={uciForm.pay_amt1}
                  onChange={(e) => setUciForm({ ...uciForm, pay_amt1: Number(e.target.value) })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Analyst Notes</label>
                <input
                  type="text"
                  className="text-input"
                  placeholder="Optional review note"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </div>
            </div>
          )}

          <div className="inline-row" style={{ justifyContent: "space-between" }}>
            <label className="field-label" style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                checked={attachBusiness}
                onChange={(e) => setAttachBusiness(e.target.checked)}
              />
              Link audit record to selected business ({selectedBusinessId || "none"})
            </label>
            <button type="submit" className="btn-primary" disabled={loading}>
              {loading ? "Evaluating..." : "Estimate Default Risk"}
            </button>
          </div>
        </form>
      </div>

      {error && <div className="notice-box notice-error">{error}</div>}

      {prediction && (
        <div className="grid-two">
          <div className="card">
            <h3 className="section-title" style={{ marginBottom: 12 }}>
              Prediction Result (Audit #{prediction.prediction_id})
            </h3>
            <div className="grid-cards" style={{ marginBottom: 12 }}>
              <div>
                <p className="card-label">Calibrated PD</p>
                <p className="card-value num">
                  {formatPercent(prediction.probability_of_default, 2)}
                </p>
              </div>
              <div>
                <p className="card-label">Risk Band</p>
                <p className="card-value">
                  <span className={`badge ${riskBadgeClass(prediction.risk_band)}`}>
                    {prediction.risk_band}
                  </span>
                </p>
              </div>
              <div>
                <p className="card-label">Model</p>
                <p className="card-meta">
                  {prediction.model_name} ({prediction.model_version})
                </p>
              </div>
            </div>
            <p className="card-meta">{prediction.decision_support_notice}</p>
          </div>

          <div className="card">
            <h3 className="section-title" style={{ marginBottom: 8 }}>
              Top SHAP Risk Drivers
            </h3>
            <div style={{ width: "100%", height: 220 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  layout="vertical"
                  data={prediction.top_factors}
                  margin={{ left: 30, right: 16 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#e5ebf1" />
                  <XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={140}
                    tick={{ fontSize: 11 }}
                  />
                  <Tooltip />
                  <Bar dataKey="shap_impact" name="SHAP Impact (log-odds)">
                    {prediction.top_factors.map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={entry.shap_impact >= 0 ? "#a12323" : "#146c43"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      <div className="grid-two">
        <div className="card">
          <h3 className="section-title" style={{ marginBottom: 10 }}>
            Benchmark Model Comparison ({schema})
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>ROC-AUC</th>
                  <th>PR-AUC</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>Brier</th>
                </tr>
              </thead>
              <tbody>
                {evalRows.map(([name, m]) => (
                  <tr key={name}>
                    <td>{name}</td>
                    <td className="num">{m.roc_auc}</td>
                    <td className="num">{m.pr_auc}</td>
                    <td className="num">{m.precision}</td>
                    <td className="num">{m.recall}</td>
                    <td className="num">{m.brier_score}</td>
                  </tr>
                ))}
                {evalRows.length === 0 && (
                  <tr>
                    <td colSpan={6}>Evaluation report unavailable.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="section-title" style={{ marginBottom: 10 }}>
            Prediction Audit History
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Schema</th>
                  <th>PD</th>
                  <th>Band</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h) => (
                  <tr key={h.prediction_id}>
                    <td className="num">#{h.prediction_id}</td>
                    <td>{h.dataset_schema}</td>
                    <td className="num">{formatPercent(h.probability_of_default, 2)}</td>
                    <td>
                      <span className={`badge ${riskBadgeClass(h.risk_band)}`}>
                        {h.risk_band}
                      </span>
                    </td>
                    <td>{formatDateTime(h.created_at)}</td>
                  </tr>
                ))}
                {history.length === 0 && (
                  <tr>
                    <td colSpan={5}>No credit risk assessments recorded yet.</td>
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
