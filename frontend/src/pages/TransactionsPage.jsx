import { useCallback, useEffect, useState } from "react";
import {
  categorizeDescriptions,
  fetchAnomalies,
  fetchTransactions,
  reviewAnomaly,
  scanAnomalies,
  verifyTransactionCategory,
} from "../services/api";
import { formatINR } from "../utils/format";

const CATEGORIES = [
  "Sales Revenue",
  "Payroll",
  "Rent",
  "Supplier Payment",
  "Utilities",
  "Tax",
  "Other Operating Expense",
];

function reviewBadgeClass(status) {
  if (status === "legitimate") return "badge-ok";
  if (status === "suspicious") return "badge-err";
  return "badge-warn";
}

export default function TransactionsPage({ selectedBusinessId }) {
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("");
  const [txnType, setTxnType] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 20;

  const [txns, setTxns] = useState([]);
  const [total, setTotal] = useState(0);
  const [anomalies, setAnomalies] = useState([]);
  const [descInput, setDescInput] = useState("Office and premises rent");
  const [catResult, setCatResult] = useState(null);

  const [loading, setLoading] = useState(false);
  const [scanLoading, setScanLoading] = useState(false);
  const [error, setError] = useState("");

  const loadTransactions = useCallback(async () => {
    if (!selectedBusinessId) return;
    setLoading(true);
    setError("");
    try {
      const res = await fetchTransactions(selectedBusinessId, {
        search: search.trim() || undefined,
        category: category || undefined,
        transaction_type: txnType || undefined,
        limit,
        offset,
      });
      setTxns(res.transactions || []);
      setTotal(res.total || 0);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [selectedBusinessId, search, category, txnType, offset]);

  const loadAnomalies = useCallback(async () => {
    if (!selectedBusinessId) return;
    try {
      const res = await fetchAnomalies(selectedBusinessId);
      setAnomalies(res.anomalies || []);
    } catch {
      setAnomalies([]);
    }
  }, [selectedBusinessId]);

  useEffect(() => {
    setOffset(0);
  }, [selectedBusinessId, category, txnType]);

  useEffect(() => {
    loadTransactions();
    loadAnomalies();
  }, [loadTransactions, loadAnomalies]);

  async function handleRunAnomalyScan() {
    if (!selectedBusinessId) return;
    setScanLoading(true);
    setError("");
    try {
      const res = await scanAnomalies(selectedBusinessId);
      setAnomalies(res.anomalies || []);
    } catch (err) {
      setError(err.message);
    } finally {
      setScanLoading(false);
    }
  }

  async function handleReviewAnomaly(anomalyId, status) {
    try {
      await reviewAnomaly(anomalyId, status);
      await loadAnomalies();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleVerifyCategory(txnId, verifiedCat) {
    if (!verifiedCat) return;
    try {
      await verifyTransactionCategory(txnId, verifiedCat);
      await loadTransactions();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleCategorizeText(e) {
    e.preventDefault();
    if (!descInput.trim()) return;
    try {
      const res = await categorizeDescriptions([descInput.trim()]);
      setCatResult(res.results?.[0] || null);
    } catch (err) {
      setError(err.message);
    }
  }

  if (!selectedBusinessId) {
    return <div className="notice-box">Select a business to view transactions.</div>;
  }

  return (
    <div>
      {error && <div className="notice-box notice-error">{error}</div>}

      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">Unusual Transaction Review (Anomaly Detection)</h2>
            <p className="card-meta">
              Isolation Forest flags statistical outliers for analyst review. An anomaly is not
              automatically fraud.
            </p>
            <p className="helper-text">
              Click Scan Transactions to find unusual amounts, then mark each row as Legitimate or
              Suspicious. You can also test category prediction or correct ledger categories below.
            </p>
          </div>
          <button
            type="button"
            className="btn-primary"
            disabled={scanLoading}
            onClick={handleRunAnomalyScan}
          >
            {scanLoading ? "Scanning..." : "Scan Transactions for Anomalies"}
          </button>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Txn ID</th>
                <th>Category</th>
                <th>Amount</th>
                <th>Score</th>
                <th>Explanation</th>
                <th>Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {anomalies.slice(0, 15).map((a) => (
                <tr key={a.anomaly_id}>
                  <td>{a.transaction_date}</td>
                  <td>{a.transaction_id}</td>
                  <td>{a.category}</td>
                  <td className="num">{formatINR(a.amount)}</td>
                  <td className="num">{a.anomaly_score.toFixed(3)}</td>
                  <td>{a.reason_summary}</td>
                  <td>
                    <span className={`badge ${reviewBadgeClass(a.review_status)}`}>
                      {a.review_status}
                    </span>
                  </td>
                  <td>
                    <div className="inline-row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => handleReviewAnomaly(a.anomaly_id, "legitimate")}
                      >
                        Legitimate
                      </button>
                      <button
                        type="button"
                        className="btn-secondary"
                        onClick={() => handleReviewAnomaly(a.anomaly_id, "suspicious")}
                      >
                        Suspicious
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
              {anomalies.length === 0 && (
                <tr>
                  <td colSpan={8}>
                    No stored anomalies yet. Click &ldquo;Scan Transactions for Anomalies&rdquo;
                    to evaluate this business.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <h3 className="section-title" style={{ marginBottom: 10 }}>
          Transaction Description Categorizer (TF-IDF)
        </h3>
        <form className="inline-row" onSubmit={handleCategorizeText}>
          <input
            type="text"
            className="text-input"
            style={{ maxWidth: 420 }}
            value={descInput}
            onChange={(e) => setDescInput(e.target.value)}
            placeholder="Enter transaction memo..."
          />
          <button type="submit" className="btn-secondary">
            Predict Category
          </button>
          {catResult && (
            <span className="badge badge-ok">
              {catResult.predicted_category} ({catResult.model_name})
            </span>
          )}
        </form>
      </div>

      <div className="card">
        <div className="section-header">
          <h3 className="section-title">Transaction Ledger ({total} records)</h3>
          <div className="inline-row">
            <input
              type="text"
              className="select-input"
              style={{ minWidth: 230 }}
              placeholder="Search ID, memo, counterparty"
              value={search}
              onChange={(e) => {
                setSearch(e.target.value);
                setOffset(0);
              }}
            />
            <select
              className="select-input"
              value={category}
              onChange={(e) => setCategory(e.target.value)}
            >
              <option value="">All Categories</option>
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <select
              className="select-input"
              value={txnType}
              onChange={(e) => setTxnType(e.target.value)}
            >
              <option value="">All Types</option>
              <option value="Credit">Credit</option>
              <option value="Debit">Debit</option>
            </select>
          </div>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Date</th>
                <th>Txn ID</th>
                <th>Description</th>
                <th>Type</th>
                <th>Category</th>
                <th>Verified Category</th>
                <th>Amount</th>
                <th>Counterparty</th>
              </tr>
            </thead>
            <tbody>
              {txns.map((t) => (
                <tr key={t.transaction_id}>
                  <td>{t.transaction_date}</td>
                  <td>{t.transaction_id}</td>
                  <td>{t.description}</td>
                  <td>{t.transaction_type}</td>
                  <td>{t.category}</td>
                  <td>
                    <select
                      className="select-input"
                      value={t.user_verified_category || ""}
                      onChange={(e) => handleVerifyCategory(t.transaction_id, e.target.value)}
                    >
                      <option value="">Confirm / Correct</option>
                      {CATEGORIES.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </td>
                  <td className="num">{formatINR(t.amount)}</td>
                  <td>{t.counterparty_id}</td>
                </tr>
              ))}
              {!loading && txns.length === 0 && (
                <tr>
                  <td colSpan={8}>No transactions match the current filter.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <div className="inline-row" style={{ marginTop: 12, justifyContent: "space-between" }}>
          <span className="card-meta">
            Showing {txns.length === 0 ? 0 : offset + 1}–{offset + txns.length} of {total}
          </span>
          <div className="inline-row">
            <button
              type="button"
              className="btn-secondary"
              disabled={offset === 0}
              onClick={() => setOffset(Math.max(0, offset - limit))}
            >
              Previous
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={offset + limit >= total}
              onClick={() => setOffset(offset + limit)}
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
