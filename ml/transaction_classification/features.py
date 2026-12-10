"""Prepare transaction categorization training/evaluation data with chronological splits."""

import pandas as pd


def prepare_transaction_text_dataset(transactions_df: pd.DataFrame) -> pd.DataFrame:
    """Prepare cleaned transaction descriptions and chronological train/test splits.

    Limitation documented in Phase 3: Synthetic SME expense descriptions use 1 fixed
    template string per category, and Sales Revenue uses 'Customer payment for INV...'.
    Train/test split is chronological (2024-2025 train, 2026 test).
    """
    out = transactions_df[
        [
            "transaction_id",
            "business_id",
            "transaction_date",
            "description",
            "transaction_type",
            "amount",
            "payment_method",
            "category",
        ]
    ].copy()
    dt = pd.to_datetime(out["transaction_date"])
    out["txn_year"] = dt.dt.year
    out["split"] = out["txn_year"].map(lambda y: "train" if y <= 2025 else "test")
    out["description_clean"] = out["description"].astype(str).str.strip().str.lower()
    return out
