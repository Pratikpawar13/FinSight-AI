# FinSight AI — PostgreSQL Database Schema

Defined via SQLAlchemy 2.x ORM in [models.py](file:///d:/Pratik/GitHub/FinSight%20AI/backend/app/infrastructure/database/models.py) and initialized via `backend/app/infrastructure/database/init_db.py`.

## 1. Data Engineering Audit & Quarantine Tables
- **`pipeline_runs`** (`batch_id` PK, `source_dataset`, `started_at`, `finished_at`, `status`, `records_received`, `records_processed`, `records_rejected`, `records_skipped_duplicate`, `error_details`)
- **`data_quality_reports`** (`report_id` PK, `batch_id` FK, `source_dataset`, `check_name`, `passed`, `affected_records`, `details_json`, `created_at`)
- **`quarantined_records`** (`quarantine_id` PK, `batch_id` FK, `source_dataset`, `table_name`, `raw_payload_json`, `rejection_reason`, `created_at`)

## 2. SME Operational & Unified Cash Flow Tables
- **`businesses`** (`business_id` PK, `business_name`, `industry`, `business_location`, `business_start_date`, `initial_cash_balance`, `scenario`, `created_at`)
- **`transactions`** (`transaction_id` PK, `business_id` FK, `transaction_date`, `description`, `transaction_type`, `category`, `predicted_category`, `user_verified_category`, `amount`, `payment_method`, `counterparty_id`, `balance_after_transaction`, `record_hash` UNIQUE, `batch_id` FK)
- **`invoices`** (`invoice_id` PK, `business_id` FK, `invoice_date`, `due_date`, `invoice_amount`, `payment_status`, `actual_payment_date`, `record_hash` UNIQUE, `batch_id` FK)
- **`loans`** (`loan_id` PK, `business_id` FK, `loan_amount`, `interest_rate`, `loan_tenure_months`, `emi_amount`, `outstanding_balance`, `batch_id` FK)
- **`loan_repayments`** (`repayment_id` PK, `loan_id` FK, `business_id` FK, `due_date`, `payment_date`, `amount_due`, `amount_paid`, `repayment_status`, `record_hash` UNIQUE, `batch_id` FK)
- **`sme_daily_cashflow`** (Composite PK `(business_id, flow_date)`, `operating_inflow`, `operating_outflow`, `loan_repayment_outflow`, `net_cash_flow`, `operating_closing_balance`, `unified_closing_balance`)
  - Keeps operating inflows/outflows separate from `loan_repayment_outflow` so `unified_closing_balance` reflects actual cash without double-counting.

## 3. Public Benchmark & Warehouse Tables
- **`uci_credit_records`** (`client_id` PK, 23 explanatory features, `default_next_month`, `batch_id` FK) — 30,000 rows.
- **`lending_club_loans`** (`loan_id` PK, `issue_date`, `issue_year`, origination-only loan/borrower attributes, `loan_status`, `is_default`, `batch_id` FK) — 200,000 stratified sample rows from 2014–2018 resolved loans.
- **`olist_seller_summary`** (`seller_id` PK, `seller_city`, `seller_state`, `total_orders`, `delivered_orders`, `total_gmv`, `total_freight`, `avg_review_score`, `late_delivery_rate`, `first_order_date`, `last_order_date`, `batch_id` FK) — 3,095 sellers.
- **`olist_monthly_seller_revenue`** (`id` PK, UNIQUE `(seller_id, year_month)`, `order_count`, `item_revenue`, `freight_value`, `batch_id` FK) — 16,441 rows.

## 4. ML Registry, Predictions & Alerts Tables
- **`model_registry`** (`model_id` PK, `module_name`, `model_name`, `version`, `dataset_source`, `metrics_json`, `artifact_path`, `is_active`, `trained_at`)
- **`credit_predictions`** (`prediction_id` PK, `business_id` nullable FK, `model_id` FK, `dataset_schema`, `input_features_json`, `probability_of_default`, `risk_band`, `shap_factors_json`, `analyst_notes`, `created_at`)
- **`cashflow_forecasts`** (`forecast_id` PK, `business_id` FK, `model_id` FK, `horizon_days`, `forecast_date`, `predicted_inflow`, `predicted_outflow`, `predicted_balance`, `lower_bound`, `upper_bound`, `is_scenario`, `scenario_params_json`, `created_at`)
- **`anomaly_alerts`** (`anomaly_id` PK, `transaction_id` FK, `business_id` FK, `model_id` FK, `anomaly_score`, `reason_summary`, `review_status`, `created_at`)
- **`early_warnings`** (`warning_id` PK, `business_id` FK, `severity`, `warning_type`, `message`, `evidence_json`, `is_acknowledged`, `created_at`)
