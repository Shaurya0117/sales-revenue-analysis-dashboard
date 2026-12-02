"""KPI calculations, trend aggregations, Pareto analysis, and automated insight generation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def compute_kpis(df: pd.DataFrame, targets_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Calculate executive sales & revenue KPIs on the filtered dataset."""
    if df.empty:
        return {
            "total_orders": 0,
            "completed_orders": 0,
            "returned_orders": 0,
            "return_rate_pct": 0.0,
            "gross_sales": 0.0,
            "net_revenue": 0.0,
            "total_profit": 0.0,
            "gross_margin_pct": 0.0,
            "units_sold": 0,
            "avg_order_value": 0.0,
            "unique_customers": 0,
            "target_revenue": 0.0,
            "target_attainment_pct": 0.0,
            "mom_growth_pct": 0.0,
        }

    completed = df[df["order_status"] != "Returned"]
    total_orders = int(len(df))
    completed_orders = int(len(completed))
    returned_orders = total_orders - completed_orders
    return_rate_pct = (returned_orders / total_orders) * 100.0 if total_orders else 0.0

    gross_sales = float(completed["gross_sales"].sum())
    net_revenue = float(completed["net_revenue"].sum())
    total_profit = float(completed["profit"].sum())
    gross_margin_pct = (total_profit / net_revenue) * 100.0 if net_revenue > 0 else 0.0
    units_sold = int(completed["quantity"].sum())
    avg_order_value = net_revenue / completed_orders if completed_orders > 0 else 0.0
    unique_customers = int(completed["customer_id"].nunique())

    # Target attainment over matching months & regions
    target_revenue = 0.0
    target_attainment_pct = 0.0
    if targets_df is not None and not targets_df.empty and not completed.empty:
        active_months = completed["year_month"].unique()
        active_regions = completed["region"].unique()
        matched_targets = targets_df[
            targets_df["year_month"].isin(active_months)
            & targets_df["region"].isin(active_regions)
        ]
        target_revenue = float(matched_targets["revenue_target"].sum())
        if target_revenue > 0:
            target_attainment_pct = (net_revenue / target_revenue) * 100.0

    # Latest full-month MoM growth
    monthly = (
        completed.groupby("year_month", as_index=False)["net_revenue"]
        .sum()
        .sort_values("year_month")
    )
    mom_growth_pct = 0.0
    if len(monthly) >= 2:
        prev_rev = float(monthly.iloc[-2]["net_revenue"])
        curr_rev = float(monthly.iloc[-1]["net_revenue"])
        if prev_rev > 0:
            mom_growth_pct = ((curr_rev - prev_rev) / prev_rev) * 100.0

    return {
        "total_orders": total_orders,
        "completed_orders": completed_orders,
        "returned_orders": returned_orders,
        "return_rate_pct": round(return_rate_pct, 2),
        "gross_sales": round(gross_sales, 2),
        "net_revenue": round(net_revenue, 2),
        "total_profit": round(total_profit, 2),
        "gross_margin_pct": round(gross_margin_pct, 2),
        "units_sold": units_sold,
        "avg_order_value": round(avg_order_value, 2),
        "unique_customers": unique_customers,
        "target_revenue": round(target_revenue, 2),
        "target_attainment_pct": round(target_attainment_pct, 2),
        "mom_growth_pct": round(mom_growth_pct, 2),
    }


def compute_monthly_trends(df: pd.DataFrame, targets_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Compute monthly revenue, profit, orders, margin %, and target attainment."""
    completed = df[df["order_status"] != "Returned"]
    if completed.empty:
        return pd.DataFrame()

    monthly = (
        completed.groupby("year_month", as_index=False)
        .agg(
            orders=("order_id", "count"),
            units=("quantity", "sum"),
            gross_sales=("gross_sales", "sum"),
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly["margin_pct"] = np.where(
        monthly["net_revenue"] > 0, (monthly["profit"] / monthly["net_revenue"]) * 100.0, 0.0
    ).round(2)
    monthly["rolling_3m_revenue"] = monthly["net_revenue"].rolling(3, min_periods=1).mean().round(2)
    monthly["mom_growth_pct"] = monthly["net_revenue"].pct_change().mul(100.0).fillna(0.0).round(2)

    if targets_df is not None and not targets_df.empty:
        active_regions = completed["region"].unique()
        tgt = (
            targets_df[targets_df["region"].isin(active_regions)]
            .groupby("year_month", as_index=False)["revenue_target"]
            .sum()
        )
        monthly = monthly.merge(tgt, on="year_month", how="left")
        monthly["revenue_target"] = monthly["revenue_target"].fillna(0.0)
        monthly["attainment_pct"] = np.where(
            monthly["revenue_target"] > 0,
            (monthly["net_revenue"] / monthly["revenue_target"]) * 100.0,
            0.0,
        ).round(2)
    else:
        monthly["revenue_target"] = 0.0
        monthly["attainment_pct"] = 0.0

    return monthly


def compute_product_pareto(df: pd.DataFrame) -> pd.DataFrame:
    """Rank products by net revenue with profit margin and cumulative Pareto %."""
    completed = df[df["order_status"] != "Returned"]
    if completed.empty:
        return pd.DataFrame()

    prod = (
        completed.groupby(["product_id", "product_name", "category", "sub_category"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            units_sold=("quantity", "sum"),
            net_revenue=("net_revenue", "sum"),
            profit=("profit", "sum"),
            avg_discount_pct=("discount_pct", "mean"),
        )
        .sort_values("net_revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = prod["net_revenue"].sum()
    prod["revenue_share_pct"] = np.where(total_rev > 0, (prod["net_revenue"] / total_rev) * 100.0, 0.0).round(2)
    prod["cumulative_share_pct"] = prod["revenue_share_pct"].cumsum().round(2)
    prod["margin_pct"] = np.where(prod["net_revenue"] > 0, (prod["profit"] / prod["net_revenue"]) * 100.0, 0.0).round(2)
    prod["avg_discount_pct"] = (prod["avg_discount_pct"] * 100.0).round(2)
    return prod


def compute_dimension_summary(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Aggregate revenue, profit, orders, AOV, and return rate across arbitrary grouping columns."""
    if df.empty:
        return pd.DataFrame()

    total_rows = df.groupby(group_cols, as_index=False).agg(
        total_orders=("order_id", "count"),
        returned_orders=("order_status", lambda s: int((s == "Returned").sum())),
    )
    completed = df[df["order_status"] != "Returned"]
    perf = completed.groupby(group_cols, as_index=False).agg(
        units_sold=("quantity", "sum"),
        net_revenue=("net_revenue", "sum"),
        profit=("profit", "sum"),
    )
    merged = total_rows.merge(perf, on=group_cols, how="left").fillna(0.0)
    merged["margin_pct"] = np.where(merged["net_revenue"] > 0, (merged["profit"] / merged["net_revenue"]) * 100.0, 0.0).round(2)
    merged["return_rate_pct"] = np.where(merged["total_orders"] > 0, (merged["returned_orders"] / merged["total_orders"]) * 100.0, 0.0).round(2)
    completed_orders = merged["total_orders"] - merged["returned_orders"]
    merged["aov"] = np.where(completed_orders > 0, merged["net_revenue"] / completed_orders, 0.0).round(2)
    return merged.sort_values("net_revenue", ascending=False).reset_index(drop=True)


def generate_business_insights(
    kpis: Dict[str, Any],
    monthly_df: pd.DataFrame,
    product_df: pd.DataFrame,
    region_df: pd.DataFrame,
    channel_df: pd.DataFrame,
    category_df: pd.DataFrame,
) -> List[str]:
    """Synthesize clear, quantified business findings from aggregated metrics."""
    insights: List[str] = []
    if kpis["total_orders"] == 0:
        return ["No matching records for the active filter selection."]

    insights.append(
        f"Total completed net revenue stands at ${kpis['net_revenue']:,.2f} across "
        f"{kpis['completed_orders']:,} orders (AOV: ${kpis['avg_order_value']:,.2f}), "
        f"delivering ${kpis['total_profit']:,.2f} in gross profit ({kpis['gross_margin_pct']:.2f}% margin)."
    )

    if kpis["target_revenue"] > 0:
        status = "ahead of" if kpis["target_attainment_pct"] >= 100 else "below"
        insights.append(
            f"Target attainment is {kpis['target_attainment_pct']:.1f}% against ${kpis['target_revenue']:,.2f} "
            f"in planned regional revenue targets ({status} plan)."
        )

    if not product_df.empty:
        top1 = product_df.iloc[0]
        top_80_count = int((product_df["cumulative_share_pct"] <= 80.0).sum()) + 1
        top_80_count = min(top_80_count, len(product_df))
        insights.append(
            f"Pareto concentration: Top product '{top1['product_name']}' generated ${top1['net_revenue']:,.2f} "
            f"({top1['revenue_share_pct']:.1f}% of revenue, {top1['margin_pct']:.1f}% margin); "
            f"{top_80_count} of {len(product_df)} products drive ~80% of total revenue."
        )

    if not category_df.empty:
        best_rev_cat = category_df.sort_values("net_revenue", ascending=False).iloc[0]
        best_margin_cat = category_df.sort_values("margin_pct", ascending=False).iloc[0]
        insights.append(
            f"'{best_rev_cat['category']}' leads in top-line revenue (${best_rev_cat['net_revenue']:,.2f}), "
            f"while '{best_margin_cat['category']}' achieves the strongest profitability ({best_margin_cat['margin_pct']:.1f}% margin)."
        )

    if not channel_df.empty:
        best_ch = channel_df.iloc[0]
        high_ret = channel_df.sort_values("return_rate_pct", ascending=False).iloc[0]
        insights.append(
            f"'{best_ch['sales_channel']}' is the largest revenue channel (${best_ch['net_revenue']:,.2f}, AOV ${best_ch['aov']:,.2f}); "
            f"'{high_ret['sales_channel']}' experiences the highest return rate ({high_ret['return_rate_pct']:.2f}%)."
        )

    if not monthly_df.empty:
        peak_m = monthly_df.sort_values("net_revenue", ascending=False).iloc[0]
        insights.append(
            f"Peak monthly performance occurred in {peak_m['year_month']} with ${peak_m['net_revenue']:,.2f} "
            f"in net revenue across {int(peak_m['orders']):,} completed orders."
        )

    return insights
