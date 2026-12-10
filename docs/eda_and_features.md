# Phase 3 — Exploratory Data Analysis & Feature Engineering

## 1. UCI Credit Default (`30,000` rows × `38` engineered columns)
- **Target:** `default_next_month` (`22.12%` positive class).
- **Key Findings:** Recent repayment status (`pay_0` corr `0.3248`, `pay_2` `0.2636`, `pay_3` `0.2353`) and credit limit (`limit_bal` corr `-0.1535`) are the strongest predictors. `bill_amt1..6` can be negative (overpayments/credits).
- **Engineered Features (`ml/credit_risk/features.py`):** `avg_bill_amt`, `max_bill_amt`, `avg_pay_amt`, `total_pay_amt_6m`, `utilization_m1`, `avg_utilization_6m`, `bill_trend_m1_vs_m6`, `pay_trend_m1_vs_m6`, `pay_to_bill_ratio_m1`, `total_pay_to_bill_ratio_6m`, `max_delinquency_months`, `num_delayed_months`, `recent_delay_flag`.
- **Leakage Audit:** `client_id` is excluded from model features. All billing/payment variables precede the target month.

## 2. LendingClub 2014–2018 Resolved Loans (`1,117,393` full / `200,000` sample × `36` columns)
- **Target:** `is_default` (`20.88%` positive class across 2014–2018; monotonic risk by grade: A `6.10%` → G `52.52%`).
- **Chronological Distribution:** `2014`: 223,103 (`18.45%` default), `2015`: 375,546 (`20.19%`), `2016`: 293,105 (`23.29%`), `2017`: 169,321 (`23.13%`), `2018`: 56,318 (`15.76%`).
- **Missingness:** Only 3 origination columns contain nulls in the full dataset (`emp_length_years`: 69,551; `revol_util`: 682; `dti`: 374). Missingness indicator flags (`emp_length_missing`, `dti_missing`, `revol_util_missing`) are engineered before model-time median imputation.
- **Engineered Features (`ml/credit_risk/features.py`):** `grade_ordinal`, `sub_grade_ordinal`, `loan_to_income`, `installment_to_monthly_inc`, `revol_bal_to_income`, `open_to_total_acc_ratio`, `dti_clipped` (`[0, 100]`), plus missingness flags.
- **Leakage Audit:** Post-origination columns (`out_prncp`, `total_pymnt`, `recoveries`, `last_pymnt_*`, `last_fico_*`, `hardship_*`, `settlement_*`) are excluded. Chronological split (`2014–2016` train, `2017` val/calibration, `2018` out-of-time test) prevents temporal leakage; 2018 right-censoring bias is explicitly noted.

## 3. Olist E-Commerce Seller Analytics (`3,095` sellers × `16` columns)
- **Key Findings:** Highly skewed GMV (`median` R\$821.48, `mean` R\$4,391.48, `max` R\$229,472.63); `mean late_delivery_rate` `6.23%`; only 5 sellers lack `avg_review_score`.
- **Engineered Features (`ml/common/olist_features.py`):** `active_span_days`, `avg_order_value`, `freight_to_gmv_ratio`, `delivery_completion_rate`, `orders_per_active_month`.

## 4. Synthetic SME Financial Features
- **Calendar Expansion (`ml/cashflow/features.py`):** Reindexed sparse event dates (`24,461` rows, including 7 late Dec-2026 repayments paid in Jan 2027) onto an exact dense daily grid (`2024-01-01` to `2026-12-31`: `82,200` rows = 75 SMEs × 1,096 days) and weekly grid (`11,775` rows). Over 50% of individual days have `0.0` operating inflow (`median net_cash_flow = -₹24,116.46` on active event days), making weekly aggregation + rolling windows essential alongside daily forecasting.
- **Invoice Delays:** `9,998` invoices paid late (`mean` delay `16.75` days, `median` `9.0`, `max` `65.0`), `574` paid on time, `1,630` unpaid.
- **Strict Backward-Looking Features:** Every lag (`1, 7, 14, 30` daily; `1, 2, 4, 8, 12` weekly), rolling stat, `prev_unified_balance`, and `open_receivables_prev` / `overdue_receivables_prev` is shifted by `>= 1` step.
- **Leakage Audit:**
  - `scenario` from `businesses.csv` is **strictly excluded** from all ML feature tables.
  - Transaction anomaly features (`ml/anomaly_detection/features.py`) compute per-`(business_id, category)` expanding baselines using `.shift(1)` so future transactions never leak into past baselines.
  - Transaction text categorization (`ml/transaction_classification/features.py`) uses chronological split (`2024–2025` train, `2026` test) and documents the synthetic fixed-template limitation (`6` fixed expense descriptions + `Customer payment for INV...`).
