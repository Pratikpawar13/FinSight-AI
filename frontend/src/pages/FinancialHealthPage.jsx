import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchFinancialHealth } from "../services/api";
import { formatINR } from "../utils/format";

function aggregateMonthly(dailySeries) {
  const byMonth = {};
  for (const row of dailySeries) {
    const ym = row.flow_date.slice(0, 7);
    if (!byMonth[ym]) {
      byMonth[ym] = {
        month: ym,
        revenue: 0,
        outflow: 0,
        closingBalance: row.unified_closing_balance,
      };
    }
    byMonth[ym].revenue += row.operating_inflow;
    byMonth[ym].outflow += row.operating_outflow + row.loan_repayment_outflow;
    byMonth[ym].closingBalance = row.unified_closing_balance;
  }
  return Object.values(byMonth);
}

function statusBadgeClass(status) {
  if (status === "Healthy") return "badge-ok";
  if (status === "Critical") return "badge-err";
  return "badge-warn";
}

export default function FinancialHealthPage({ selectedBusinessId }) {
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const loadData = useCallback(
    async (sDate, eDate) => {
      if (!selectedBusinessId) return;
      setLoading(true);
      setError("");
      try {
        const res = await fetchFinancialHealth(
          selectedBusinessId,
          sDate || undefined,
          eDate || undefined
        );
        setData(res);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    },
    [selectedBusinessId]
  );

  useEffect(() => {
    setStartDate("");
    setEndDate("");
    loadData("", "");
  }, [selectedBusinessId, loadData]);

  const monthlySeries = useMemo(
    () => (data?.daily_series ? aggregateMonthly(data.daily_series) : []),
    [data]
  );

  if (!selectedBusinessId) {
    return <div className="notice-box">Select a business to view financial health.</div>;
  }

  return (
    <div>
      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">
              {data ? `${data.business_name} (${data.business_id})` : "Financial Health"}
            </h2>
            <p className="card-meta">
              {data
                ? `${data.industry} · Window ${data.start_date} to ${data.end_date}`
                : "Loading..."}
            </p>
            <p className="helper-text">
              Unified Cash Balance combines operating sales/expenses with loan repayments paid (no
              double-counting). Use From/To dates to inspect any period.
            </p>
          </div>

          <div className="inline-row">
            <label className="field-label">
              From
              <input
                type="date"
                className="select-input"
                style={{ marginLeft: 6 }}
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
              />
            </label>
            <label className="field-label">
              To
              <input
                type="date"
                className="select-input"
                style={{ marginLeft: 6 }}
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
              />
            </label>
            <button
              type="button"
              className="btn-primary"
              disabled={loading}
              onClick={() => loadData(startDate, endDate)}
            >
              Apply Filter
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={loading}
              onClick={() => {
                setStartDate("");
                setEndDate("");
                loadData("", "");
              }}
            >
              Reset
            </button>
          </div>
        </div>
      </div>

      {error && <div className="notice-box notice-error">{error}</div>}

      {data && (
        <>
          <div className="grid-cards">
            <div className="card">
              <p className="card-label">Unified Cash Balance</p>
              <p className="card-value num">{formatINR(data.current_unified_balance)}</p>
              <p className="card-meta">
                Operating ledger: {formatINR(data.current_operating_balance)}
              </p>
            </div>
            <div className="card">
              <p className="card-label">Total Revenue</p>
              <p className="card-value num">{formatINR(data.total_revenue)}</p>
              <p className="card-meta">Net cash flow: {formatINR(data.net_cash_flow)}</p>
            </div>
            <div className="card">
              <p className="card-label">Operating Expenses</p>
              <p className="card-value num">{formatINR(data.total_operating_expenses)}</p>
              <p className="card-meta">
                Loan repayments: {formatINR(data.total_loan_repayments)}
              </p>
            </div>
            <div className="card">
              <p className="card-label">Outstanding Receivables</p>
              <p className="card-value num">{formatINR(data.outstanding_receivables)}</p>
              <p className="card-meta">
                Overdue: {formatINR(data.overdue_receivables)} (avg delay{" "}
                {data.avg_invoice_delay_days}d)
              </p>
            </div>
            <div className="card">
              <p className="card-label">Upcoming EMI &amp; Status</p>
              <p className="card-value num">{formatINR(data.upcoming_emi_amount)}</p>
              <p className="card-meta">
                <span className={`badge ${statusBadgeClass(data.health_status)}`}>
                  {data.health_status}
                </span>
              </p>
            </div>
          </div>

          <div className="grid-two">
            <div className="card">
              <div className="section-header">
                <h3 className="section-title">Monthly Revenue vs. Total Outflows</h3>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={monthlySeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5ebf1" />
                    <XAxis dataKey="month" tick={{ fontSize: 11 }} minTickGap={16} />
                    <YAxis
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => `${(v / 100000).toFixed(1)}L`}
                    />
                    <Tooltip formatter={(val) => formatINR(val)} />
                    <Legend />
                    <Bar dataKey="revenue" name="Revenue" fill="#1b4b72" />
                    <Bar dataKey="outflow" name="Expenses + EMI" fill="#9fb3c8" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="card">
              <div className="section-header">
                <h3 className="section-title">Monthly Unified Closing Cash Balance</h3>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={monthlySeries}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e5ebf1" />
                    <XAxis dataKey="month" tick={{ fontSize: 11 }} minTickGap={16} />
                    <YAxis
                      tick={{ fontSize: 11 }}
                      tickFormatter={(v) => `${(v / 100000).toFixed(1)}L`}
                    />
                    <Tooltip formatter={(val) => formatINR(val)} />
                    <Line
                      type="monotone"
                      dataKey="closingBalance"
                      name="Closing Balance"
                      stroke="#1b4b72"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="card">
            <h3 className="section-title" style={{ marginBottom: 10 }}>
              Active Loan Obligations
            </h3>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Loan ID</th>
                    <th>Principal</th>
                    <th>Interest Rate</th>
                    <th>Tenure (Months)</th>
                    <th>Monthly EMI</th>
                    <th>Outstanding Balance</th>
                  </tr>
                </thead>
                <tbody>
                  {data.loans.map((l) => (
                    <tr key={l.loan_id}>
                      <td>{l.loan_id}</td>
                      <td className="num">{formatINR(l.loan_amount)}</td>
                      <td className="num">{l.interest_rate.toFixed(2)}%</td>
                      <td className="num">{l.loan_tenure_months}</td>
                      <td className="num">{formatINR(l.emi_amount)}</td>
                      <td className="num">{formatINR(l.outstanding_balance)}</td>
                    </tr>
                  ))}
                  {data.loans.length === 0 && (
                    <tr>
                      <td colSpan={6}>No loan records associated with this business.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
