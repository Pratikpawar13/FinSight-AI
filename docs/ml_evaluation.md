# Phase 4 — Machine Learning Evaluation & Limitations

All metrics below were measured directly on held-out / out-of-time splits after training.

## 1. Credit Risk Prediction (`ml/credit_risk/train.py`)

### A. UCI Credit Default (Stratified 70/15/15 split; 4,500 holdout test rows)
| Model | ROC-AUC | PR-AUC | Precision (@0.5) | Recall (@0.5) | F1 (@0.5) | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7553 | 0.4959 | 0.4375 | 0.6185 | 0.5125 | 0.1926 |
| Decision Tree | 0.7688 | 0.5207 | 0.4886 | 0.6004 | 0.5387 | 0.1846 |
| Random Forest | 0.7801 | 0.5523 | 0.5025 | 0.6034 | 0.5484 | 0.1677 |
| XGBoost | **0.7822** | **0.5638** | 0.4615 | 0.6376 | 0.5354 | 0.1765 |
| LightGBM | 0.7788 | 0.5546 | 0.4721 | 0.6195 | 0.5358 | 0.1705 |
| **XGBoost + Isotonic Calibration** | 0.7811 | 0.5454 | 0.6661 | 0.3665 | 0.4728 | **0.1343** |

### B. LendingClub 2014–2018 (Chronological split: 2014–2016 train 159,613; 2017 val 30,307; 2018 test 10,080)
| Model | ROC-AUC | PR-AUC | Precision (@0.5) | Recall (@0.5) | F1 (@0.5) | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7003 | 0.2783 | 0.2636 | 0.5938 | 0.3651 | 0.2094 |
| Decision Tree | 0.6911 | 0.2737 | 0.2418 | 0.6562 | 0.3533 | 0.2168 |
| Random Forest | 0.7077 | 0.2890 | 0.2656 | 0.5913 | 0.3665 | 0.1972 |
| XGBoost | **0.7105** | **0.2973** | 0.2628 | 0.6448 | 0.3734 | 0.2071 |
| LightGBM | 0.7088 | 0.2953 | 0.2579 | 0.6366 | 0.3671 | 0.2073 |
| **XGBoost + Isotonic Calibration** | 0.7104 | 0.2949 | 0.4053 | 0.0957 | 0.1549 | **0.1273** |

- **Why `@0.5` recall drops after calibration:** `scale_pos_weight` inflates uncalibrated probabilities toward `0.5`, whereas isotonic calibration aligns probabilities to actual default base rates (~16–22%). Risk bands (`Low < 15%`, `Moderate 15–30%`, `High 30–50%`, `Critical >= 50%`) are therefore used instead of a `0.5` hard cutoff, strictly for human decision support.
- **Limitations:** Consumer credit datasets (Taiwanese credit cards & US consumer loans) do not generalize directly to Indian SME lending; LendingClub 2018 resolved loans carry right-censoring bias.

## 2. Cash Flow Forecasting (`ml/cashflow/train.py`)

Chronological out-of-time evaluation: train `< 2026-07-01`, test `>= 2026-07-01` (synthetic SME data).

### Weekly Net Cash Flow (8,925 train / 1,950 test weeks)
| Model | MAE (INR) | RMSE (INR) | WAPE | 80% Coverage |
| :--- | ---: | ---: | ---: | ---: |
| Naive (Last Week) | 238,594.97 | 340,698.92 | 1.5476 | — |
| Moving Average (4-Week) | 182,713.67 | 260,633.11 | 1.1852 | — |
| **ARIMA (1,0,1)** | **155,469.09** | **225,307.71** | **1.0084** | **0.8472** |
| XGBoost | 156,860.40 | 226,051.00 | 1.0175 | — |
| LightGBM (+ Quantile 10/90) | 157,007.09 | 226,827.76 | 1.0184 | 0.7703 |

### Daily Inflow & Outflow (66,150 train / 13,800 test days)
- **Operating Inflow:** `moving_avg_30d` MAE `₹38,326.32` (RMSE `₹72,297.75`) vs `xgboost` MAE `₹44,958.59` (RMSE `₹74,174.81`) vs `lightgbm` MAE `₹45,268.20` (RMSE `₹73,834.88`, 80% coverage `0.9175`) vs `naive_lag_7` MAE `₹39,481.68` (RMSE `₹100,554.52`).
- **Total Outflow:** `moving_avg_30d` MAE `₹30,463.41` (RMSE `₹63,088.49`) vs `lightgbm` MAE `₹37,675.43` (RMSE `₹63,941.83`, 80% coverage `0.9283`) vs `xgboost` MAE `₹37,810.28` (RMSE `₹64,150.91`) vs `naive_lag_7` MAE `₹34,074.44` (RMSE `₹88,073.12`).
- **Interpretation:** Individual days are zero-inflated (>70% zero inflow days), so smooth rolling averages achieve lower daily point MAE while ML quantile models provide calibrated uncertainty bands (`~92%` coverage) and incorporate receivables/EMI covariates for multi-day trajectory forecasting and what-if payment-delay simulations.

## 3. Transaction Categorization (`ml/transaction_classification/train.py`)
- Train `2024–2025` (`17,686` rows), Test `2026` (`9,086` rows).
- Both `tfidf_logistic_regression` and `tfidf_linear_svm` achieved `macro_f1 = 1.0`, `macro_precision = 1.0`, `macro_recall = 1.0`.
- **Honest Limitation:** Synthetic expense descriptions use 1 fixed string per category and revenue uses `"Customer payment for INV..."`. Real bank memos with noisy abbreviations will score lower.

## 4. Transaction Anomaly Detection (`ml/anomaly_detection/train.py`)
- Trained on `2024–2025` (`17,686` rows, `contamination=0.03`), evaluated on `2026` (`9,086` rows) using stationary behavioral features (after removing non-stationary `prior_cat_txn_count` which caused temporal drift).
- **Isolation Forest:** flagged `404` (`4.45%`), flagged mean amount ratio `1.032` vs normal `0.931`, mean `|z| = 1.502`.
- **Local Outlier Factor (novelty):** flagged `133` (`1.46%`), mean `|z| = 1.839`, Jaccard vs IF `0.1282`.
- **One-Class SVM:** flagged `285` (`3.14%`), mean `|z| = 1.697`, Jaccard vs IF `0.3301`.
- Flagged transactions are surfaced for analyst review with plain-English feature explanations, never labeled as confirmed fraud.

## 5. Early Warning Rules (`ml/early_warning/rules.py`)
- Purely transparent financial rules (never reading `scenario`). Across all 75 SMEs at `2026-12-31`, average warnings fired per business were `3.818` for `High Expenses` and `Liquidity Stressed`, `2.083` for `Declining`, `2.000` for `Delayed Payments` and `Seasonal`, vs `1.667` for `Healthy`.
