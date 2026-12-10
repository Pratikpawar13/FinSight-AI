"""Gold-layer financial transformations for Synthetic SME and Olist E-Commerce."""

from decimal import Decimal
import pandas as pd


def build_sme_daily_cashflow(
    businesses_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    repayments_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build daily unified SME cash flow combining operating ledger and loan repayments.

    Note: sme_transactions.csv contains only operating inflows/outflows (Sales Revenue,
    Payroll, Rent, Supplier Payment, Utilities, Tax, Other Operating Expense) and does NOT
    include loan repayments. Combining loan_repayments.amount_paid on payment_date with
    operating flows yields unified_closing_balance with zero double-counting while
    preserving operating_closing_balance for auditability against raw ledger balances.
    """
    if businesses_df.empty:
        return pd.DataFrame(
            columns=[
                "business_id",
                "flow_date",
                "operating_inflow",
                "operating_outflow",
                "loan_repayment_outflow",
                "net_cash_flow",
                "operating_closing_balance",
                "unified_closing_balance",
            ]
        )

    txn = transactions_df.copy()
    txn["amount"] = pd.to_numeric(txn["amount"], errors="coerce").fillna(0.0).astype(float)
    txn["operating_inflow"] = txn["amount"].where(txn["transaction_type"] == "Credit", 0.0)
    txn["operating_outflow"] = txn["amount"].where(txn["transaction_type"] == "Debit", 0.0)

    daily_ops = (
        txn.groupby(["business_id", "transaction_date"], as_index=False)[
            ["operating_inflow", "operating_outflow"]
        ]
        .sum()
        .rename(columns={"transaction_date": "flow_date"})
    )

    rep = repayments_df.copy()
    rep["amount_paid"] = pd.to_numeric(rep["amount_paid"], errors="coerce").fillna(0.0).astype(float)
    rep_paid = rep[rep["payment_date"].notna() & (rep["amount_paid"] > 0)].copy()
    if not rep_paid.empty:
        daily_rep = (
            rep_paid.groupby(["business_id", "payment_date"], as_index=False)["amount_paid"]
            .sum()
            .rename(
                columns={
                    "payment_date": "flow_date",
                    "amount_paid": "loan_repayment_outflow",
                }
            )
        )
    else:
        daily_rep = pd.DataFrame(
            columns=["business_id", "flow_date", "loan_repayment_outflow"]
        )

    merged = pd.merge(
        daily_ops,
        daily_rep,
        on=["business_id", "flow_date"],
        how="outer",
    )
    merged["operating_inflow"] = merged["operating_inflow"].fillna(0.0).astype(float)
    merged["operating_outflow"] = merged["operating_outflow"].fillna(0.0).astype(float)
    merged["loan_repayment_outflow"] = (
        merged["loan_repayment_outflow"].fillna(0.0).astype(float)
    )

    merged = merged.merge(
        businesses_df[["business_id", "initial_cash_balance"]],
        on="business_id",
        how="inner",
    )
    merged = merged.sort_values(["business_id", "flow_date"]).reset_index(drop=True)

    merged["operating_net"] = merged["operating_inflow"] - merged["operating_outflow"]
    merged["net_cash_flow"] = (
        merged["operating_net"] - merged["loan_repayment_outflow"]
    )
    merged["initial_cash_balance"] = merged["initial_cash_balance"].astype(float)

    merged["operating_closing_balance"] = (
        merged["initial_cash_balance"]
        + merged.groupby("business_id")["operating_net"].cumsum()
    )
    merged["unified_closing_balance"] = (
        merged["initial_cash_balance"]
        + merged.groupby("business_id")["net_cash_flow"].cumsum()
    )

    money_cols = [
        "operating_inflow",
        "operating_outflow",
        "loan_repayment_outflow",
        "net_cash_flow",
        "operating_closing_balance",
        "unified_closing_balance",
    ]
    for col in money_cols:
        merged[col] = merged[col].round(2).map(lambda x: Decimal(f"{x:.2f}"))

    return merged[["business_id", "flow_date", *money_cols]]


def build_olist_seller_aggregates(
    orders_df: pd.DataFrame,
    items_df: pd.DataFrame,
    reviews_df: pd.DataFrame,
    sellers_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build seller-level summary and monthly seller revenue from multi-table Olist joins."""
    # Pre-aggregate reviews to order level to avoid duplicating item GMV on multi-review orders
    order_reviews = (
        reviews_df.groupby("order_id", as_index=False)["review_score"]
        .mean()
        .rename(columns={"review_score": "order_review_score"})
    )

    orders_slim = orders_df[
        [
            "order_id",
            "order_status",
            "purchase_date",
            "delivered_customer_date",
            "estimated_delivery_date",
        ]
    ].copy()
    orders_slim["is_delivered"] = orders_slim["order_status"] == "delivered"
    orders_slim["is_late"] = (
        orders_slim["delivered_customer_date"].notna()
        & orders_slim["estimated_delivery_date"].notna()
        & (orders_slim["delivered_customer_date"] > orders_slim["estimated_delivery_date"])
    )

    joined = (
        items_df.merge(orders_slim, on="order_id", how="inner")
        .merge(order_reviews, on="order_id", how="left")
    )
    joined["year_month"] = pd.to_datetime(joined["purchase_date"]).dt.strftime("%Y-%m")

    # Deduplicate to seller-order grain for order-level metrics (late rate, review score)
    seller_orders = joined.drop_duplicates(subset=["seller_id", "order_id"])
    order_metrics = seller_orders.groupby("seller_id", as_index=False).agg(
        total_orders=("order_id", "nunique"),
        delivered_orders=("is_delivered", "sum"),
        avg_review_score=("order_review_score", "mean"),
        late_delivery_rate=("is_late", "mean"),
        first_order_date=("purchase_date", "min"),
        last_order_date=("purchase_date", "max"),
    )

    gmv_metrics = joined.groupby("seller_id", as_index=False).agg(
        total_gmv=("price", "sum"),
        total_freight=("freight_value", "sum"),
    )

    seller_summary = (
        sellers_df[["seller_id", "seller_city", "seller_state"]]
        .merge(order_metrics, on="seller_id", how="inner")
        .merge(gmv_metrics, on="seller_id", how="inner")
    )
    seller_summary["delivered_orders"] = seller_summary["delivered_orders"].astype(int)
    seller_summary["total_orders"] = seller_summary["total_orders"].astype(int)
    seller_summary["avg_review_score"] = seller_summary["avg_review_score"].round(3)
    seller_summary["late_delivery_rate"] = seller_summary["late_delivery_rate"].round(4)
    seller_summary["total_gmv"] = seller_summary["total_gmv"].round(2).map(lambda x: Decimal(f"{x:.2f}"))
    seller_summary["total_freight"] = seller_summary["total_freight"].round(2).map(lambda x: Decimal(f"{x:.2f}"))

    monthly_seller = joined.groupby(["seller_id", "year_month"], as_index=False).agg(
        order_count=("order_id", "nunique"),
        item_revenue=("price", "sum"),
        freight_value=("freight_value", "sum"),
    )
    monthly_seller["order_count"] = monthly_seller["order_count"].astype(int)
    monthly_seller["item_revenue"] = monthly_seller["item_revenue"].round(2).map(lambda x: Decimal(f"{x:.2f}"))
    monthly_seller["freight_value"] = monthly_seller["freight_value"].round(2).map(lambda x: Decimal(f"{x:.2f}"))

    return seller_summary, monthly_seller
