"""End-to-end CLI pipeline for the Sales & Revenue Analysis Dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analytics import (
    compute_dimension_summary,
    compute_kpis,
    compute_monthly_trends,
    compute_product_pareto,
    generate_business_insights,
)
from src.data_generator import generate_sales_datasets
from src.data_loader import load_from_csv, load_from_excel, load_from_sqlite, load_multi_source
from src.reporting import export_sales_reports
from src.visualizations import generate_sales_charts


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"


def run_pipeline(source: str = "multi", regenerate: bool = False) -> None:
    """Execute data generation (if needed), ingestion, KPI analytics, charts, and reports."""
    if regenerate or not (RAW_DIR / "sales_orders.csv").exists():
        print("[1/5] Generating synthetic sales feeds (CSV, Excel, SQLite)...")
        generate_sales_datasets(RAW_DIR)
    else:
        print("[1/5] Using existing raw data feeds in data/raw/...")

    print(f"[2/5] Ingesting data via source='{source}'...")
    targets_df = None
    if source == "csv":
        sales_df = load_from_csv(RAW_DIR / "sales_orders.csv", RAW_DIR / "product_catalog.xlsx")
        targets_df = __import__("pandas").read_excel(RAW_DIR / "product_catalog.xlsx", sheet_name="monthly_targets")
    elif source == "excel":
        sales_df = load_from_csv(RAW_DIR / "sales_orders.csv", RAW_DIR / "product_catalog.xlsx")
        targets_df = __import__("pandas").read_excel(RAW_DIR / "product_catalog.xlsx", sheet_name="monthly_targets")
    elif source == "sqlite":
        sales_df, targets_df = load_from_sqlite(RAW_DIR / "sales_warehouse.db")
    else:
        sales_df, targets_df, meta = load_multi_source(RAW_DIR)
        print(
            f"      Multi-source sync verified: CSV={meta['csv_rows']:,} orders, "
            f"Excel={meta['excel_products']} products / {meta['excel_targets']} targets, "
            f"SQLite={meta['sqlite_rows']:,} orders."
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sales_df.to_csv(PROCESSED_DIR / "enriched_sales_orders.csv", index=False)

    print("[3/5] Computing KPIs, monthly trends, Pareto rankings & segment summaries...")
    kpis = compute_kpis(sales_df, targets_df)
    monthly_df = compute_monthly_trends(sales_df, targets_df)
    product_df = compute_product_pareto(sales_df)
    region_df = compute_dimension_summary(sales_df, ["region"])
    channel_df = compute_dimension_summary(sales_df, ["sales_channel"])
    category_df = compute_dimension_summary(sales_df, ["category"])
    insights = generate_business_insights(kpis, monthly_df, product_df, region_df, channel_df, category_df)

    print("[4/5] Generating 300-DPI Matplotlib charts...")
    figs = generate_sales_charts(sales_df, monthly_df, product_df, category_df, FIGURES_DIR)

    print("[5/5] Exporting Excel KPI workbook & Markdown summary...")
    reports = export_sales_reports(
        kpis, monthly_df, product_df, region_df, channel_df, category_df, insights, REPORTS_DIR, FIGURES_DIR
    )

    print("\nPipeline complete!")
    print(f"  Net Revenue : ${kpis['net_revenue']:,.2f}")
    print(f"  Total Profit: ${kpis['total_profit']:,.2f} ({kpis['gross_margin_pct']:.2f}% margin)")
    print(f"  Orders      : {kpis['completed_orders']:,} completed ({kpis['return_rate_pct']:.2f}% return rate)")
    print(f"  Charts      : {len(figs)} saved in {FIGURES_DIR}")
    print(f"  Reports     : {reports['excel'].name}, {reports['markdown'].name} in {REPORTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sales & Revenue Analysis Pipeline")
    parser.add_argument(
        "--source",
        choices=["multi", "csv", "excel", "sqlite"],
        default="multi",
        help="Data ingestion mode (default: multi)",
    )
    parser.add_argument("--regenerate", action="store_true", help="Regenerate synthetic datasets")
    args = parser.parse_args()
    run_pipeline(source=args.source, regenerate=args.regenerate)


if __name__ == "__main__":
    main()
