import { useCallback, useEffect, useState } from "react";
import ViewSelector from "./components/ViewSelector";
import AlertsPage from "./pages/AlertsPage";
import CashflowForecastPage from "./pages/CashflowForecastPage";
import CreditRiskPage from "./pages/CreditRiskPage";
import DataPipelinePage from "./pages/DataPipelinePage";
import FinancialHealthPage from "./pages/FinancialHealthPage";
import OverviewPage from "./pages/OverviewPage";
import SettingsPage from "./pages/SettingsPage";
import TransactionsPage from "./pages/TransactionsPage";
import {
  fetchBusinesses,
  fetchHealthSummary,
  fetchWorkspaceModes,
} from "./services/api";

const DEFAULT_MODES = [
  {
    id: "sme_owner",
    label: "SME Owner",
    description: "Cash flow health, forecasts, transactions, and early warnings.",
  },
  {
    id: "credit_analyst",
    label: "Credit Analyst",
    description: "Default risk assessment, SHAP explanations, and pipeline operations.",
  },
];

const NAV_ITEMS = [
  { id: "overview", label: "Overview" },
  { id: "financial-health", label: "Financial Health" },
  { id: "cashflow", label: "Cash Flow Forecast" },
  { id: "transactions", label: "Transactions" },
  { id: "alerts", label: "Alerts" },
  { id: "credit-risk", label: "Credit Risk" },
  { id: "pipeline", label: "Data Pipeline" },
  { id: "settings", label: "Settings" },
];

export default function App() {
  const [activePage, setActivePage] = useState("overview");
  const [modes, setModes] = useState(DEFAULT_MODES);
  const [activeRole, setActiveRole] = useState("sme_owner");

  const [businesses, setBusinesses] = useState([]);
  const [selectedBusinessId, setSelectedBusinessId] = useState("");

  const [apiHealth, setApiHealth] = useState(null);
  const [dbHealth, setDbHealth] = useState(null);
  const [healthLoading, setHealthLoading] = useState(true);

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const { apiRes, dbRes } = await fetchHealthSummary();
      setApiHealth(apiRes);
      setDbHealth(dbRes);
    } catch {
      setApiHealth(null);
      setDbHealth(null);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const loadBusinesses = useCallback(async (preferId) => {
    try {
      const res = await fetchBusinesses();
      const list = res.businesses || [];
      setBusinesses(list);
      if (preferId && list.some((b) => b.business_id === preferId)) {
        setSelectedBusinessId(preferId);
      } else if (list.length > 0) {
        setSelectedBusinessId((prev) =>
          prev && list.some((b) => b.business_id === prev) ? prev : list[0].business_id
        );
      }
    } catch {
      setBusinesses([]);
    }
  }, []);

  useEffect(() => {
    loadHealth();
    loadBusinesses();
    fetchWorkspaceModes()
      .then((res) => {
        if (Array.isArray(res.modes) && res.modes.length > 0) {
          setModes(res.modes);
        }
      })
      .catch(() => {});
  }, [loadHealth, loadBusinesses]);

  const activeMode = modes.find((m) => m.id === activeRole) || modes[0];
  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <h1 className="brand-title">FinSight AI</h1>
          <p className="brand-subtitle">SME Risk &amp; Cash Flow</p>
        </div>

        <nav aria-label="Primary navigation">
          <ul className="nav-list">
            {NAV_ITEMS.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  className={`nav-btn ${activePage === item.id ? "active" : ""}`}
                  onClick={() => setActivePage(item.id)}
                >
                  <span>{item.label}</span>
                </button>
              </li>
            ))}
          </ul>
        </nav>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <h2 className="topbar-title">{currentNav.label}</h2>
          <div className="topbar-controls">
            <label className="field-label" style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span>Business</span>
              <select
                aria-label="Selected SME Business"
                className="select-input"
                value={selectedBusinessId}
                onChange={(e) => setSelectedBusinessId(e.target.value)}
              >
                {businesses.map((b) => (
                  <option key={b.business_id} value={b.business_id}>
                    {b.business_id} — {b.business_name}
                  </option>
                ))}
                {businesses.length === 0 && <option value="">No businesses loaded</option>}
              </select>
            </label>

            <ViewSelector
              modes={modes}
              activeRole={activeRole}
              onChange={(role) => {
                setActiveRole(role);
                if (role === "credit_analyst" && activePage === "financial-health") {
                  setActivePage("credit-risk");
                }
              }}
            />

            <button
              type="button"
              className="btn-secondary"
              disabled={healthLoading}
              onClick={loadHealth}
            >
              {healthLoading ? "Checking..." : "Refresh Health"}
            </button>
          </div>
        </header>

        <main className="content">
          {activePage === "overview" && (
            <OverviewPage
              activeMode={activeMode}
              selectedBusinessId={selectedBusinessId}
              apiHealth={apiHealth}
              dbHealth={dbHealth}
              healthLoading={healthLoading}
              onNavigate={setActivePage}
            />
          )}
          {activePage === "financial-health" && (
            <FinancialHealthPage selectedBusinessId={selectedBusinessId} />
          )}
          {activePage === "credit-risk" && (
            <CreditRiskPage selectedBusinessId={selectedBusinessId} />
          )}
          {activePage === "cashflow" && (
            <CashflowForecastPage selectedBusinessId={selectedBusinessId} />
          )}
          {activePage === "transactions" && (
            <TransactionsPage selectedBusinessId={selectedBusinessId} />
          )}
          {activePage === "alerts" && (
            <AlertsPage selectedBusinessId={selectedBusinessId} />
          )}
          {activePage === "pipeline" && <DataPipelinePage />}
          {activePage === "settings" && (
            <SettingsPage
              modes={modes}
              activeRole={activeRole}
              onRoleChange={setActiveRole}
              selectedBusinessId={selectedBusinessId}
              onBusinessCreated={(newId) => loadBusinesses(newId)}
            />
          )}
        </main>
      </div>
    </div>
  );
}
