import { useState } from "react";
import ViewSelector from "../components/ViewSelector";
import {
  createBusiness,
  getSampleTemplateUrl,
  uploadTransactionsCsv,
} from "../services/api";

export default function SettingsPage({
  modes,
  activeRole,
  onRoleChange,
  selectedBusinessId,
  onBusinessCreated,
}) {
  const [bizForm, setBizForm] = useState({
    business_id: "",
    business_name: "",
    industry: "Retail",
    business_location: "Pune, Maharashtra",
    business_start_date: "2024-01-01",
    initial_cash_balance: 500000,
  });
  const [bizMsg, setBizMsg] = useState("");
  const [bizErr, setBizErr] = useState("");

  const [uploadFile, setUploadFile] = useState(null);
  const [restrictBusiness, setRestrictBusiness] = useState(false);
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadErr, setUploadErr] = useState("");
  const [uploading, setUploading] = useState(false);

  async function handleCreateBusiness(e) {
    e.preventDefault();
    setBizMsg("");
    setBizErr("");
    try {
      const created = await createBusiness({
        ...bizForm,
        initial_cash_balance: Number(bizForm.initial_cash_balance),
      });
      setBizMsg(`Created business ${created.business_name} (${created.business_id}).`);
      setBizForm({ ...bizForm, business_id: "", business_name: "" });
      onBusinessCreated(created.business_id);
    } catch (err) {
      setBizErr(err.message);
    }
  }

  async function handleUploadCsv(e) {
    e.preventDefault();
    if (!uploadFile) return;
    setUploading(true);
    setUploadErr("");
    setUploadResult(null);
    try {
      const res = await uploadTransactionsCsv(
        uploadFile,
        restrictBusiness ? selectedBusinessId : undefined
      );
      setUploadResult(res);
    } catch (err) {
      setUploadErr(err.message);
    } finally {
      setUploading(false);
    }
  }

  return (
    <div>
      <div className="card">
        <div className="section-header">
          <div>
            <h2 className="section-title">Workspace Mode</h2>
            <p className="card-meta">
              Single-workspace v1 demo mode. Switch perspective between SME Owner and Credit
              Analyst.
            </p>
          </div>
          <ViewSelector modes={modes} activeRole={activeRole} onChange={onRoleChange} />
        </div>
      </div>

      <div className="grid-two">
        <div className="card">
          <h3 className="section-title" style={{ marginBottom: 12 }}>
            Create New SME Business Profile
          </h3>
          {bizMsg && <div className="notice-box">{bizMsg}</div>}
          {bizErr && <div className="notice-box notice-error">{bizErr}</div>}

          <form onSubmit={handleCreateBusiness}>
            <div className="form-grid">
              <div className="field-group">
                <label className="field-label">Business ID (e.g. SME076)</label>
                <input
                  type="text"
                  required
                  className="text-input"
                  value={bizForm.business_id}
                  onChange={(e) => setBizForm({ ...bizForm, business_id: e.target.value })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Business Name</label>
                <input
                  type="text"
                  required
                  className="text-input"
                  value={bizForm.business_name}
                  onChange={(e) => setBizForm({ ...bizForm, business_name: e.target.value })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Industry</label>
                <input
                  type="text"
                  required
                  className="text-input"
                  value={bizForm.industry}
                  onChange={(e) => setBizForm({ ...bizForm, industry: e.target.value })}
                />
              </div>
              <div className="field-group">
                <label className="field-label">Location</label>
                <input
                  type="text"
                  required
                  className="text-input"
                  value={bizForm.business_location}
                  onChange={(e) =>
                    setBizForm({ ...bizForm, business_location: e.target.value })
                  }
                />
              </div>
              <div className="field-group">
                <label className="field-label">Start Date</label>
                <input
                  type="date"
                  required
                  className="text-input"
                  value={bizForm.business_start_date}
                  onChange={(e) =>
                    setBizForm({ ...bizForm, business_start_date: e.target.value })
                  }
                />
              </div>
              <div className="field-group">
                <label className="field-label">Initial Cash Balance (INR)</label>
                <input
                  type="number"
                  required
                  min={0}
                  className="number-input"
                  value={bizForm.initial_cash_balance}
                  onChange={(e) =>
                    setBizForm({ ...bizForm, initial_cash_balance: e.target.value })
                  }
                />
              </div>
            </div>
            <button type="submit" className="btn-primary">
              Create Business
            </button>
          </form>
        </div>

        <div className="card">
          <div className="section-header">
            <h3 className="section-title">Upload SME Transactions CSV</h3>
            <a href={getSampleTemplateUrl()} className="btn-secondary" download>
              Download Sample CSV
            </a>
          </div>
          <p className="card-meta" style={{ marginBottom: 12 }}>
            Step 1: Download the Sample CSV template to see required columns. Step 2: Choose your
            CSV file (or edit the sample for your business ID). Step 3: Click Ingest CSV — invalid
            rows are quarantined and duplicates are skipped automatically.
          </p>

          {uploadErr && <div className="notice-box notice-error">{uploadErr}</div>}

          <form onSubmit={handleUploadCsv}>
            <div className="field-group" style={{ marginBottom: 12 }}>
              <input
                type="file"
                accept=".csv"
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
              />
            </div>
            <label
              className="field-label"
              style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 12 }}
            >
              <input
                type="checkbox"
                checked={restrictBusiness}
                onChange={(e) => setRestrictBusiness(e.target.checked)}
              />
              Validate rows belong only to selected business ({selectedBusinessId || "none"})
            </label>
            <button
              type="submit"
              className="btn-primary"
              disabled={!uploadFile || uploading}
            >
              {uploading ? "Uploading..." : "Ingest CSV"}
            </button>
          </form>

          {uploadResult && (
            <div className="notice-box" style={{ marginTop: 14, marginBottom: 0 }}>
              <strong>Batch {uploadResult.batch_id}</strong>: received{" "}
              {uploadResult.records_received}, inserted {uploadResult.records_processed}, skipped
              duplicates {uploadResult.records_skipped_duplicate}, quarantined{" "}
              {uploadResult.records_rejected}.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
