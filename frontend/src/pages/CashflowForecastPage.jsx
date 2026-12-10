import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  generateCashflowForecast,
  simulateCashflowScenario,
} from "../services/api";
import { formatINR } from "../utils/format";

export default function CashflowForecastPage({ selectedBusinessId }) {
  const [horizonDays, setHorizonDays] = useState(30);
  const [delayedPct, setDelayedPct] = useState(20);
  const [delayDays, setDelayDays] = useState(15);
  const [expenseIncPct, setExpenseIncPct] = useState(0);

  const [forecast, setForecast] = useState(null);
  const [scenario, setScenario] = useState(null);
  const [loading, setLoading] = useState(false);
  const [simLoading, setSimLoading] = useState(false);
  const [error, setError] = useState("");

  const runForecast = useCallback(
    async (horizon) => {
      if (!selectedBusinessId) return;
      setLoading(true);
      setError("");
      setScenario(null);
      try {
        const res = await generateCashflowForecast(selectedBusinessId, horizon);
        setForecast(res);
      } catch (err) {
        setError(err.message);
      } finally {
        setLoading(false);
      }
    },
    [selectedBusinessId]
  );

  useEffect(() => {
    runForecast(horizonDays);
  }, [selectedBusinessId, horizonDays, runForecast]);

  async function handleSimulate(e) {
    e.preventDefault();
    if (!selectedBusinessId) return;
    setSimLoading(true);
    setError("");
    try {
      const res = await simulateCashflowScenario({
        business_id: selectedBusinessId,
        horizon_days: horizonDays,
        delayed_customer_pct: Number(delayedPct),
        delay_days: Number(delayDays),
        expense_increase_pct: Number(expenseIncPct),
      });
      setScenario(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setSimLoading(false);
    }
  }

  const chartData = useMemo(() => {
    if (!forecast?.points) return [];
    const scenByDate = new Map(
      (scenario?.points || []).map((p) => [p.forecast_date, p.scenario_balance])
    );
    return forecast.points.map((p) => ({
      date: p.forecast_date,
      predicted_balance: p.predicted_balance,
      lower_bound: p.lower_bound,
      upper_bound: p.upper_bound,
      scenario_balance: scenByDate.get(p.forecast_date) ?? null,
    }));
  }, [forecast, scenario]);

  if (!selectedBusinessId) {
    return <div className="notice-box">Select a business to generate forecasts.</div>;
  }

  return (
    <div>
      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">
              Cash Flow Forecast — {forecast?.business_name || selectedBusinessId}
            </h2>
            <p className="card-meta">
              Daily ML inflow/outflow forecast with 80% uncertainty bounds and payment-delay
              scenario simulation.
            </p>
            <p className="helper-text">
              Step 1: Choose 7, 30, or 90 days on the right. Step 2: Scroll to the Scenario
              Simulator below to test what happens if customers pay late.
            </p>
          </div>
          <div className="inline-row">
            {[7, 30, 90].map((h) => (
              <button
                key={h}
                type="button"
                className={horizonDays === h ? "btn-primary" : "btn-secondary"}
                disabled={loading}
                onClick={() => setHorizonDays(h)}
              >
                {h} Days
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && <div className="notice-box notice-error">{error}</div>}

      {forecast && (
        <div className="grid-cards">
          <div className="card">
            <p className="card-label">Opening Unified Balance</p>
            <p className="card-value num">{formatINR(forecast.opening_balance)}</p>
          </div>
          <div className="card">
            <p className="card-label">Projected {horizonDays}d Ending Balance</p>
            <p className="card-value num">{formatINR(forecast.ending_predicted_balance)}</p>
          </div>
          <div className="card">
            <p className="card-label">Projected Minimum Balance</p>
            <p className="card-value num">{formatINR(forecast.min_predicted_balance)}</p>
          </div>
          <div className="card">
            <p className="card-label">Liquidity Shortage Days</p>
            <p className="card-value num">
              {forecast.liquidity_shortage_dates.length > 0 ? (
                <span className="badge badge-err">
                  {forecast.liquidity_shortage_dates.length} days
                </span>
              ) : (
                <span className="badge badge-ok">0 days</span>
              )}
            </p>
            <p className="card-meta">
              {forecast.liquidity_shortage_dates[0]
                ? `First shortfall: ${forecast.liquidity_shortage_dates[0]}`
                : "No negative balance projected"}
            </p>
          </div>
        </div>
      )}

      <div className="card">
        <h3 className="section-title" style={{ marginBottom: 10 }}>
          Predicted Cash Balance Trajectory ({horizonDays}-Day Horizon)
        </h3>
        <div className="chart-box">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e5ebf1" />
              <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={18} />
              <YAxis
                tick={{ fontSize: 11 }}
                tickFormatter={(v) => `${(v / 100000).toFixed(1)}L`}
              />
              <Tooltip formatter={(val) => formatINR(val)} />
              <Legend />
              <Line
                type="monotone"
                dataKey="predicted_balance"
                name="Baseline Forecast"
                stroke="#1b4b72"
                strokeWidth={2}
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="upper_bound"
                name="Upper Bound (80% CI)"
                stroke="#8aa4bd"
                strokeDasharray="4 4"
                dot={false}
              />
              <Line
                type="monotone"
                dataKey="lower_bound"
                name="Lower Bound (80% CI)"
                stroke="#8aa4bd"
                strokeDasharray="4 4"
                dot={false}
              />
              {scenario && (
                <Line
                  type="monotone"
                  dataKey="scenario_balance"
                  name="Scenario Balance"
                  stroke="#a12323"
                  strokeWidth={2}
                  dot={false}
                />
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="card">
        <div className="section-header">
          <div>
            <h3 className="section-title">What-If Scenario Simulator</h3>
            <p className="helper-text">
              Example: leave 20% late customers and 15 delay days, then click Run Scenario
              Simulation to see the red comparison line on the chart above.
            </p>
          </div>
        </div>
        <form onSubmit={handleSimulate}>
          <div className="form-grid">
            <div className="field-group">
              <label className="field-label">Customers Paying Late (%)</label>
              <input
                type="number"
                min={0}
                max={100}
                className="number-input"
                value={delayedPct}
                onChange={(e) => setDelayedPct(e.target.value)}
              />
            </div>
            <div className="field-group">
              <label className="field-label">Payment Delay (Days)</label>
              <input
                type="number"
                min={0}
                max={90}
                className="number-input"
                value={delayDays}
                onChange={(e) => setDelayDays(e.target.value)}
              />
            </div>
            <div className="field-group">
              <label className="field-label">Expense Change (%)</label>
              <input
                type="number"
                min={-50}
                max={200}
                className="number-input"
                value={expenseIncPct}
                onChange={(e) => setExpenseIncPct(e.target.value)}
              />
            </div>
          </div>
          <button type="submit" className="btn-primary" disabled={simLoading || loading}>
            {simLoading ? "Simulating..." : "Run Scenario Simulation"}
          </button>
        </form>

        {scenario?.summary && (
          <div className="grid-cards" style={{ marginTop: 16, marginBottom: 0 }}>
            <div>
              <p className="card-label">Scenario Ending Balance</p>
              <p className="card-value num">
                {formatINR(scenario.summary.scenario_ending_balance)}
              </p>
              <p className="card-meta">
                Impact vs baseline: {formatINR(scenario.summary.ending_balance_impact)}
              </p>
            </div>
            <div>
              <p className="card-label">Scenario Min Balance</p>
              <p className="card-value num">
                {formatINR(scenario.summary.scenario_min_balance)}
              </p>
              <p className="card-meta">
                Shortage days: {scenario.summary.liquidity_shortage_days}
              </p>
            </div>
            <div>
              <p className="card-label">Deferred Beyond Horizon</p>
              <p className="card-value num">
                {formatINR(scenario.summary.deferred_inflow_beyond_horizon)}
              </p>
              <p className="card-meta">Inflows pushed past {horizonDays}-day window</p>
            </div>
          </div>
        )}
      </div>

      {forecast?.points && (
        <div className="card">
          <h3 className="section-title" style={{ marginBottom: 10 }}>
            Daily Forecast Schedule (First 14 Days)
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Date</th>
                  <th>Predicted Inflow</th>
                  <th>Predicted Outflow</th>
                  <th>Net Flow</th>
                  <th>Projected Balance</th>
                  <th>80% Interval</th>
                </tr>
              </thead>
              <tbody>
                {forecast.points.slice(0, 14).map((p) => (
                  <tr key={p.forecast_date}>
                    <td>{p.forecast_date}</td>
                    <td className="num">{formatINR(p.predicted_inflow)}</td>
                    <td className="num">{formatINR(p.predicted_outflow)}</td>
                    <td className="num">{formatINR(p.predicted_net_cash_flow)}</td>
                    <td className="num">{formatINR(p.predicted_balance)}</td>
                    <td className="num">
                      {formatINR(p.lower_bound)} to {formatINR(p.upper_bound)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
