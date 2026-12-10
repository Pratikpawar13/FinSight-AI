const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api/v1";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) {
    const detail =
      data?.detail || `Request failed with status ${response.status}`;
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    err.status = response.status;
    err.data = data;
    throw err;
  }
  return data;
}

export async function fetchHealthSummary() {
  const [apiRes, dbRes] = await Promise.all([
    fetch(`${API_BASE}/health`).then(async (r) => ({
      ok: r.ok,
      status: r.status,
      data: await r.json().catch(() => null),
    })),
    fetch(`${API_BASE}/health/db`).then(async (r) => ({
      ok: r.ok,
      status: r.status,
      data: await r.json().catch(() => null),
    })),
  ]);
  return { apiRes, dbRes };
}

export function fetchWorkspaceModes() {
  return request("/workspace/modes");
}

export function fetchBusinesses() {
  return request("/businesses");
}

export function createBusiness(payload) {
  return request("/businesses", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function uploadTransactionsCsv(file, businessId) {
  const form = new FormData();
  form.append("file", file);
  if (businessId) {
    form.append("business_id", businessId);
  }
  return request("/data/upload", { method: "POST", body: form });
}

export function getSampleTemplateUrl() {
  return `${API_BASE}/data/sample-template`;
}

export function fetchFinancialHealth(businessId, startDate, endDate) {
  const params = new URLSearchParams();
  if (startDate) params.set("start_date", startDate);
  if (endDate) params.set("end_date", endDate);
  const qs = params.toString();
  return request(`/financial-health/${encodeURIComponent(businessId)}${qs ? `?${qs}` : ""}`);
}

export function predictCreditRisk(payload) {
  return request("/credit-risk/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchCreditRiskHistory(limit = 30) {
  return request(`/credit-risk/history?limit=${limit}`);
}

export function fetchCreditRiskEvaluation() {
  return request("/credit-risk/evaluation");
}

export function generateCashflowForecast(businessId, horizonDays) {
  return request("/cashflow/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ business_id: businessId, horizon_days: horizonDays }),
  });
}

export function simulateCashflowScenario(payload) {
  return request("/cashflow/scenario", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchTransactions(businessId, filters = {}) {
  const params = new URLSearchParams();
  if (filters.category) params.set("category", filters.category);
  if (filters.transaction_type) params.set("transaction_type", filters.transaction_type);
  if (filters.search) params.set("search", filters.search);
  if (filters.limit) params.set("limit", String(filters.limit));
  if (filters.offset !== undefined) params.set("offset", String(filters.offset));
  const qs = params.toString();
  return request(`/transactions/${encodeURIComponent(businessId)}${qs ? `?${qs}` : ""}`);
}

export function categorizeDescriptions(descriptions) {
  return request("/transactions/categorize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ descriptions }),
  });
}

export function verifyTransactionCategory(transactionId, category) {
  return request(`/transactions/${encodeURIComponent(transactionId)}/category`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ category }),
  });
}

export function scanAnomalies(businessId) {
  return request(`/anomalies/${encodeURIComponent(businessId)}/scan`, {
    method: "POST",
  });
}

export function fetchAnomalies(businessId) {
  return request(`/anomalies/${encodeURIComponent(businessId)}`);
}

export function reviewAnomaly(anomalyId, reviewStatus) {
  return request(`/anomalies/${anomalyId}/review`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ review_status: reviewStatus }),
  });
}

export function evaluateWarnings(businessId) {
  return request(`/warnings/${encodeURIComponent(businessId)}/evaluate`, {
    method: "POST",
  });
}

export function fetchWarnings(businessId) {
  return request(`/warnings/${encodeURIComponent(businessId)}`);
}

export function acknowledgeWarning(warningId, isAcknowledged) {
  return request(`/warnings/${warningId}/acknowledge`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ is_acknowledged: isAcknowledged }),
  });
}

export function fetchPipelineRuns(limit = 30) {
  return request(`/pipeline-runs?limit=${limit}`);
}

export function fetchQualityReportByBatch(batchId) {
  return request(`/data-quality/batch/${encodeURIComponent(batchId)}`);
}

export function fetchRegisteredModels() {
  return request("/models");
}

export function fetchOlistSellers(limit = 15) {
  return request(`/olist/sellers?limit=${limit}`);
}
