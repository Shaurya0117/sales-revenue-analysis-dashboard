"""Interactive Streamlit Sales & Revenue Analysis Dashboard."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics import (
    compute_dimension_summary,
    compute_kpis,
    compute_monthly_trends,
    compute_product_pareto,
    generate_business_insights,
)
from src.data_generator import generate_sales_datasets
from src.data_loader import load_from_csv, load_from_sqlite, load_multi_source, load_uploaded_file


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

st.set_page_config(
    page_title="Sales & Revenue Analysis Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_built_in_data(mode: str):
    if not (RAW_DIR / "sales_orders.csv").exists():
        generate_sales_datasets(RAW_DIR)

    if mode == "SQLite Database (sales_warehouse.db)":
        df, targets = load_from_sqlite(RAW_DIR / "sales_warehouse.db")
        info = "Connected to SQLite database (`sales_warehouse.db` via SQL JOIN)."
    elif mode == "CSV + Excel Workbook (Orders CSV + Catalog XLSX)":
        df = load_from_csv(RAW_DIR / "sales_orders.csv", RAW_DIR / "product_catalog.xlsx")
        targets = pd.read_excel(RAW_DIR / "product_catalog.xlsx", sheet_name="monthly_targets")
        info = "Joined CSV orders (`sales_orders.csv`) with Excel catalog & targets (`product_catalog.xlsx`)."
    else:
        df, targets, meta = load_multi_source(RAW_DIR)
        info = (
            f"Multi-source sync: {meta['csv_rows']:,} CSV orders | "
            f"{meta['excel_products']} Excel SKUs | {meta['sqlite_rows']:,} SQLite rows verified."
        )
    return df, targets, info


def main() -> None:
    st.title("📊 Sales & Revenue Analysis Dashboard")
    st.caption(
        "Interactive executive command center supporting CSV, Excel (.xlsx), and SQLite database ingestion, "
        "dynamic slicers, Pareto product analysis, and downloadable KPI reports."
    )

    with st.sidebar:
        st.header("1. Data Source Ingestion")
        source_choice = st.radio(
            "Select Data Source",
            [
                "Multi-Source Sync (CSV + Excel + SQLite)",
                "SQLite Database (sales_warehouse.db)",
                "CSV + Excel Workbook (Orders CSV + Catalog XLSX)",
                "Upload Custom File (CSV / XLSX / SQLite)",
            ],
        )

        targets_df = pd.DataFrame(columns=["year_month", "region", "revenue_target"])
        if source_choice == "Upload Custom File (CSV / XLSX / SQLite)":
            uploaded = st.file_uploader(
                "Upload sales data",
                type=["csv", "xlsx", "xls", "db", "sqlite"],
                help="Auto-maps common sales columns (Date, Revenue/Sales, Product, Category, Region, Profit).",
            )
            if uploaded is None:
                st.info("Upload a CSV, Excel, or SQLite file above — or switch to a built-in source.")
                st.stop()
            sales_df, targets_df = load_uploaded_file(uploaded, uploaded.name)
            st.success(f"Loaded `{uploaded.name}` ({len(sales_df):,} rows)")
        else:
            sales_df, targets_df, source_info = _load_built_in_data(source_choice)
            st.success(source_info)

        st.divider()
        st.header("2. Interactive Slicers")

        min_date = sales_df["order_date"].min().date()
        max_date = sales_df["order_date"].max().date()
        date_range = st.date_input("Order Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

        regions = sorted(sales_df["region"].dropna().unique().tolist())
        selected_regions = st.multiselect("Region", regions, default=regions)

        channels = sorted(sales_df["sales_channel"].dropna().unique().tolist())
        selected_channels = st.multiselect("Sales Channel", channels, default=channels)

        categories = sorted(sales_df["category"].dropna().unique().tolist())
        selected_categories = st.multiselect("Category", categories, default=categories)

        segments = sorted(sales_df["customer_segment"].dropna().unique().tolist())
        selected_segments = st.multiselect("Customer Segment", segments, default=segments)

        include_returns = st.checkbox("Include Returned Orders in Table/Return Rate", value=True)

    # Apply slicers
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = sales_df["order_date"].min(), sales_df["order_date"].max()

    filtered = sales_df[
        (sales_df["order_date"] >= start_d)
        & (sales_df["order_date"] <= end_d)
        & (sales_df["region"].isin(selected_regions))
        & (sales_df["sales_channel"].isin(selected_channels))
        & (sales_df["category"].isin(selected_categories))
        & (sales_df["customer_segment"].isin(selected_segments))
    ].copy()

    if not include_returns:
        filtered = filtered[filtered["order_status"] != "Returned"]

    if filtered.empty:
        st.warning("No orders match the current slicer selection. Adjust filters in the sidebar.")
        st.stop()

    kpis = compute_kpis(filtered, targets_df)
    monthly_df = compute_monthly_trends(filtered, targets_df)
    product_df = compute_product_pareto(filtered)
    region_df = compute_dimension_summary(filtered, ["region"])
    channel_df = compute_dimension_summary(filtered, ["sales_channel"])
    category_df = compute_dimension_summary(filtered, ["category"])
    insights = generate_business_insights(kpis, monthly_df, product_df, region_df, channel_df, category_df)

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Net Revenue", f"${kpis['net_revenue']:,.0f}", f"{kpis['mom_growth_pct']:+.1f}% MoM")
    c2.metric("Gross Profit", f"${kpis['total_profit']:,.0f}", f"{kpis['gross_margin_pct']:.1f}% margin")
    c3.metric("Completed Orders", f"{kpis['completed_orders']:,}", f"{kpis['units_sold']:,} units")
    c4.metric("Avg Order Value", f"${kpis['avg_order_value']:,.2f}", f"{kpis['unique_customers']:,} customers")
    c5.metric(
        "Target Attainment" if kpis["target_revenue"] > 0 else "Return Rate",
        f"{kpis['target_attainment_pct']:.1f}%" if kpis["target_revenue"] > 0 else f"{kpis['return_rate_pct']:.2f}%",
        f"Return rate: {kpis['return_rate_pct']:.2f}%" if kpis["target_revenue"] > 0 else f"{kpis['returned_orders']:,} returns",
    )

    # Automated insights banner
    with st.expander("💡 Executive Insights Summary", expanded=True):
        for bullet in insights:
            st.markdown(f"- {bullet}")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📈 Revenue & Profit Trends", "🏆 Top Products & Pareto", "🗺️ Region & Channel Matrix", "📋 Data Explorer & Exports"]
    )

    with tab1:
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Bar(x=monthly_df["year_month"], y=monthly_df["net_revenue"], name="Net Revenue", marker_color="#1f77b4"),
            secondary_y=False,
        )
        if monthly_df["revenue_target"].sum() > 0:
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly_df["year_month"],
                    y=monthly_df["revenue_target"],
                    name="Revenue Target",
                    line=dict(color="#ff7f0e", width=2.5, dash="dash"),
                ),
                secondary_y=False,
            )
        fig_trend.add_trace(
            go.Scatter(
                x=monthly_df["year_month"],
                y=monthly_df["rolling_3m_revenue"],
                name="3M Rolling Avg",
                line=dict(color="#2ca02c", width=2.5),
            ),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(
                x=monthly_df["year_month"],
                y=monthly_df["margin_pct"],
                name="Gross Margin %",
                line=dict(color="#9467bd", width=2),
                mode="lines+markers",
            ),
            secondary_y=True,
        )
        fig_trend.update_layout(
            title="Monthly Revenue Performance vs Target & Gross Margin %",
            height=440,
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12),
        )
        fig_trend.update_yaxes(title_text="Revenue ($)", secondary_y=False)
        fig_trend.update_yaxes(title_text="Margin (%)", secondary_y=True)
        st.plotly_chart(fig_trend, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_cat = px.bar(
                category_df,
                x="category",
                y=["net_revenue", "profit"],
                barmode="group",
                title="Revenue vs Gross Profit by Category",
                labels={"value": "Amount ($)", "variable": "Metric"},
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        with col_b:
            completed_only = filtered[filtered["order_status"] != "Returned"]
            fig_sun = px.sunburst(
                completed_only,
                path=["category", "sub_category"],
                values="net_revenue",
                color="profit",
                color_continuous_scale="Blues",
                title="Category & Sub-Category Revenue Hierarchy",
            )
            st.plotly_chart(fig_sun, use_container_width=True)

    with tab2:
        col_left, col_right = st.columns([1.3, 1.0])
        with col_left:
            top_n = st.slider("Top N Products", min_value=5, max_value=min(20, len(product_df)), value=min(10, len(product_df)))
            top_prods = product_df.head(top_n)
            fig_pareto = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pareto.add_trace(
                go.Bar(x=top_prods["product_name"], y=top_prods["net_revenue"], name="Net Revenue", marker_color="#1f4e78"),
                secondary_y=False,
            )
            fig_pareto.add_trace(
                go.Scatter(
                    x=top_prods["product_name"],
                    y=top_prods["cumulative_share_pct"],
                    name="Cumulative %",
                    line=dict(color="#e74c3c", width=2.5),
                    mode="lines+markers",
                ),
                secondary_y=True,
            )
            fig_pareto.update_layout(title="Product Pareto Chart (80/20 Contribution)", height=430)
            fig_pareto.update_yaxes(title_text="Net Revenue ($)", secondary_y=False)
            fig_pareto.update_yaxes(title_text="Cumulative %", range=[0, 105], secondary_y=True)
            st.plotly_chart(fig_pareto, use_container_width=True)

        with col_right:
            fig_scatter = px.scatter(
                product_df,
                x="net_revenue",
                y="margin_pct",
                size="units_sold",
                color="category",
                hover_name="product_name",
                title="Product Portfolio: Revenue vs Margin %",
                labels={"net_revenue": "Net Revenue ($)", "margin_pct": "Gross Margin (%)"},
                height=430,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.dataframe(product_df, use_container_width=True, hide_index=True)

    with tab3:
        completed_only = filtered[filtered["order_status"] != "Returned"]
        heatmap_df = completed_only.pivot_table(
            index="region", columns="sales_channel", values="net_revenue", aggfunc="sum", fill_value=0.0
        )
        fig_hm = px.imshow(
            heatmap_df,
            text_auto="$.2s",
            color_continuous_scale="YlGnBu",
            title="Net Revenue Heatmap (Region x Sales Channel)",
            height=400,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        r_col, ch_col = st.columns(2)
        with r_col:
            st.subheader("Regional Performance")
            st.dataframe(region_df, use_container_width=True, hide_index=True)
        with ch_col:
            st.subheader("Sales Channel Performance")
            st.dataframe(channel_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("Export Filtered Data & Pre-Built Reports")
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download Filtered Orders (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="filtered_sales_orders.csv",
                mime="text/csv",
            )
        with dl2:
            xlsx_path = REPORTS_DIR / "sales_kpi_report.xlsx"
            if xlsx_path.exists():
                st.download_button(
                    "⬇️ Download Executive KPI Workbook (.xlsx)",
                    data=xlsx_path.read_bytes(),
                    file_name="sales_kpi_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
        st.dataframe(filtered.head(500), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
