# Phase 2 — Data Engineering Pipeline & Methodology

## 1. Independent Dataset Pipelines

All raw files under `data/raw/` remain untouched. Each dataset has its own independent ETL module under `data_pipeline/pipelines/`:

1. **UCI Credit Default (`data_pipeline/pipelines/uci.py`)**
   - Extracts `default of credit card clients.xls` (`header=1`, 30,000 rows).
   - Validates schema, non-positive limits, age bounds (`18..100`), binary target `{0, 1}`, and duplicate `ID`s.
   - Standardizes undocumented codes (`EDUCATION` `0,5,6 -> 4`; `MARRIAGE` `0 -> 3`) and logs affected counts in `data_quality_reports`.
   - Outputs `data/processed/uci_credit_default/uci_clean.parquet` and loads `uci_credit_records` (30,000 rows).

2. **Olist E-Commerce (`data_pipeline/pipelines/olist.py`)**
   - Ingests all 9 CSV files (`1,550,922` total raw rows).
   - Deduplicates `olist_geolocation_dataset.csv` (removes `261,831` exact duplicates) and computes zip-code centroids.
   - Fixes raw column typos (`product_name_lenght` -> `product_name_length`) and left-joins Portuguese-to-English product category translations, falling back safely for the 2 untranslated categories and 610 null-category products.
   - Pre-aggregates `reviews` to order grain before joining with `order_items` and `orders` so multi-review orders never inflate item GMV.
   - Outputs cleaned Parquet files and loads `olist_seller_summary` (`3,095` sellers) and `olist_monthly_seller_revenue` (`16,441` rows).

3. **LendingClub (`data_pipeline/pipelines/lending_club.py`)**
   - Streams `accepted_2007_to_2018Q4.csv` (`2,260,701` rows) in 150k-row chunks to keep memory usage bounded.
   - Quarantines the `33` footer/summary rows with missing `loan_status` / `issue_d`.
   - Filters chronologically to `issue_year` `2014–2018` with verified terminal outcomes (`Fully Paid` = `0`; `Charged Off` / `Default` = `1`), retaining `1,117,393` rows in `data/processed/lending_club/lending_club_2014_2018_clean.parquet`.
   - Excludes all post-origination leakage columns (`out_prncp`, `total_pymnt`, `recoveries`, `last_pymnt_*`, `last_fico_*`, `hardship_*`, `settlement_*`).
   - Builds a reproducible `(issue_year, is_default)` stratified sample (`200,000` rows, `random_state=42`) in `lending_club_2014_2018_sample.parquet` and `lending_club_loans`.
   - **Limitations:** US consumer lending (not Indian SME loans); accepted-loan selection bias (`rejected_2007_to_2018Q4.csv` lacks outcomes); 2018 cohort right-censoring (recent 36/60-month loans still `Current` at Q4 2018 are excluded, understating 2018 eventual default rate).

4. **Synthetic SME (`data_pipeline/pipelines/synthetic_sme.py`)**
   - Incrementally ingests `businesses.csv`, `sme_transactions.csv`, `invoices.csv`, `loans.csv`, and `loan_repayments.csv`.
   - Uses deterministic SHA-256 `record_hash` and primary key checks to skip already-ingested rows and only recompute `sme_daily_cashflow` for affected `business_id`s.

## 2. Unified SME Cash Flow Methodology (No Double-Counting)

Direct verification on `synthetic_sme` confirmed:
- `sme_transactions.csv` contains **0** loan repayment transactions (the 2,700 descriptions matching substring `emi` were `"Office and premises rent"`).
- `balance_after_transaction` equals `initial_cash_balance + cumsum(Credit - Debit)` across all 75 businesses (`max diff = 0.0`).
- `loan_repayments.csv` is stored separately.

Therefore, `sme_daily_cashflow` (`data_pipeline/transformations.py`) computes per `(business_id, flow_date)`:
- `operating_inflow` = sum of `Credit` transactions
- `operating_outflow` = sum of `Debit` transactions
- `loan_repayment_outflow` = sum of `loan_repayments.amount_paid` on non-null `payment_date`
- `net_cash_flow = operating_inflow - operating_outflow - loan_repayment_outflow`
- `operating_closing_balance = initial_cash_balance + cumsum(operating_inflow - operating_outflow)`
- `unified_closing_balance = initial_cash_balance + cumsum(net_cash_flow)`
