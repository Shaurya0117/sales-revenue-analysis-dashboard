# Sales & Revenue Analysis Dashboard

An end-to-end **Sales & Revenue Analytics Platform** built with **Python, Pandas, SQLite, OpenPyXL, XlsxWriter, Plotly, Matplotlib, and Streamlit**.

## Key Features Implemented

1. **Multi-Source Data Ingestion (`CSV`, `Excel`, & `SQLite Database`)**
   - `data/raw/sales_orders.csv` — 16,000 order line items across 23 months (`2025-01` to `2026-11`).
   - `data/raw/product_catalog.xlsx` — Multi-sheet Excel workbook (`products` catalog + `monthly_targets`).
   - `data/raw/sales_warehouse.db` — Relational SQLite warehouse supporting SQL JOIN queries.
   - Live **Custom File Upload** in the Streamlit dashboard accepting `.csv`, `.xlsx`, or `.db` files with automatic schema normalization.

2. **Executive KPI Tracking & Business Insights**
   - Net Revenue, Gross Sales, Total Profit, Gross Margin %, Completed Orders, Average Order Value (AOV), Return Rate %, MoM Revenue Growth %, and Target Attainment %.
   - Pareto (80/20) product revenue concentration analysis.
   - Regional × Sales Channel profitability heatmap and category mix breakdown.

3. **Interactive Slicers & Exportable Reports**
   - Streamlit dashboard (`app.py`) with dynamic Date Range, Region, Sales Channel, Category, and Customer Segment slicers.
   - 4 publication-grade 300-DPI PNG charts in `outputs/figures/`.
   - Multi-sheet styled Excel KPI workbook (`outputs/reports/sales_kpi_report.xlsx`) and automated insights summary (`outputs/reports/executive_insights.md`).

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full CLI analytics & reporting pipeline
python run_pipeline.py --source multi

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py

# 4. Run unit & integration tests
python -m unittest discover -s tests -v
```
