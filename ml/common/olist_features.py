"""Seller-level business feature engineering for Olist E-Commerce."""

import numpy as np
import pandas as pd


def build_olist_seller_features(seller_summary_df: pd.DataFrame) -> pd.DataFrame:
    """Create business performance indicators from aggregated Olist seller metrics."""
    out = seller_summary_df.copy()
    for col in ["total_gmv", "total_freight"]:
        out[col] = out[col].astype(float)

    first_dt = pd.to_datetime(out["first_order_date"])
    last_dt = pd.to_datetime(out["last_order_date"])
    out["active_span_days"] = (last_dt - first_dt).dt.days.clip(lower=1)

    orders_safe = out["total_orders"].clip(lower=1).astype(float)
    gmv_safe = out["total_gmv"].clip(lower=0.01)

    out["avg_order_value"] = out["total_gmv"] / orders_safe
    out["freight_to_gmv_ratio"] = (out["total_freight"] / gmv_safe).clip(upper=5.0)
    out["delivery_completion_rate"] = out["delivered_orders"] / orders_safe
    out["orders_per_active_month"] = out["total_orders"] / np.maximum(
        out["active_span_days"] / 30.0, 1.0
    )
    return out
