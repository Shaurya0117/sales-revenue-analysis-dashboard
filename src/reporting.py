"""Export styled Excel KPI workbook and Markdown executive summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def export_sales_reports(
    kpis: Dict[str, Any],
    monthly_df: pd.DataFrame,
    product_df: pd.DataFrame,
    region_df: pd.DataFrame,
    channel_df: pd.DataFrame,
    category_df: pd.DataFrame,
    insights: List[str],
    reports_dir: str | Path,
    figures_dir: str | Path,
) -> Dict[str, Path]:
    """Write styled multi-sheet Excel KPI workbook and executive Markdown summary."""
    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    fig_path = Path(figures_dir)

    excel_file = rep_path / "sales_kpi_report.xlsx"
    with pd.ExcelWriter(excel_file, engine="xlsxwriter") as writer:
        wb = writer.book
        header_fmt = wb.add_format({"bold": True, "bg_color": "#1F4E78", "font_color": "white", "border": 1})
        curr_fmt = wb.add_format({"num_format": "$#,##0.00"})
        pct_fmt = wb.add_format({"num_format": "0.00\"%\""})
        int_fmt = wb.add_format({"num_format": "#,##0"})

        # Sheet 1: Executive KPIs
        kpi_rows = [
            ("Completed Orders", kpis["completed_orders"]),
            ("Returned Orders", kpis["returned_orders"]),
            ("Return Rate (%)", kpis["return_rate_pct"]),
            ("Gross Sales ($)", kpis["gross_sales"]),
            ("Net Revenue ($)", kpis["net_revenue"]),
            ("Total Profit ($)", kpis["total_profit"]),
            ("Gross Margin (%)", kpis["gross_margin_pct"]),
            ("Units Sold", kpis["units_sold"]),
            ("Average Order Value ($)", kpis["avg_order_value"]),
            ("Target Revenue ($)", kpis["target_revenue"]),
            ("Target Attainment (%)", kpis["target_attainment_pct"]),
            ("Latest MoM Growth (%)", kpis["mom_growth_pct"]),
        ]
        kpi_table = pd.DataFrame(kpi_rows, columns=["KPI Metric", "Value"])
        kpi_table.to_excel(writer, sheet_name="Executive_KPIs", index=False, startrow=1)
        ws_kpi = writer.sheets["Executive_KPIs"]
        ws_kpi.write(0, 0, "Sales & Revenue Executive KPI Summary", wb.add_format({"bold": True, "font_size": 14}))
        for col_idx, col_name in enumerate(kpi_table.columns):
            ws_kpi.write(1, col_idx, col_name, header_fmt)
        ws_kpi.set_column(0, 0, 30)
        ws_kpi.set_column(1, 1, 20)

        chart_1 = fig_path / "01_revenue_profit_trend.png"
        if chart_1.exists():
            ws_kpi.insert_image("D2", str(chart_1), {"x_scale": 0.55, "y_scale": 0.55})

        # Helper to format tabular sheets
        sheets = [
            ("Monthly_Trends", monthly_df),
            ("Top_Products", product_df),
            ("Region_Summary", region_df),
            ("Channel_Summary", channel_df),
            ("Category_Summary", category_df),
        ]
        for s_name, s_df in sheets:
            if s_df.empty:
                continue
            s_df.to_excel(writer, sheet_name=s_name, index=False)
            ws = writer.sheets[s_name]
            for c_idx, col_name in enumerate(s_df.columns):
                ws.write(0, c_idx, col_name, header_fmt)
                width = max(len(str(col_name)) + 4, 15)
                col_lower = col_name.lower()
                if any(k in col_lower for k in ["revenue", "sales", "profit", "target", "aov"]):
                    ws.set_column(c_idx, c_idx, width, curr_fmt)
                elif "pct" in col_lower or "rate" in col_lower or "margin" in col_lower:
                    ws.set_column(c_idx, c_idx, width, pct_fmt)
                elif s_df[col_name].dtype.kind in {"i", "u"}:
                    ws.set_column(c_idx, c_idx, width, int_fmt)
                else:
                    ws.set_column(c_idx, c_idx, width)

    # Markdown report
    md_file = rep_path / "executive_insights.md"
    lines = [
        "# Sales & Revenue Analysis — Executive Report",
        "",
        "## Key Performance Indicators",
        "",
        "| KPI | Value |",
        "|---|---:|",
        f"| Net Revenue | ${kpis['net_revenue']:,.2f} |",
        f"| Gross Sales | ${kpis['gross_sales']:,.2f} |",
        f"| Total Gross Profit | ${kpis['total_profit']:,.2f} |",
        f"| Gross Margin | {kpis['gross_margin_pct']:.2f}% |",
        f"| Completed Orders | {kpis['completed_orders']:,} |",
        f"| Average Order Value (AOV) | ${kpis['avg_order_value']:,.2f} |",
        f"| Return Rate | {kpis['return_rate_pct']:.2f}% |",
        f"| Target Attainment | {kpis['target_attainment_pct']:.2f}% |",
        "",
        "## Automated Business Insights",
        "",
    ]
    lines.extend([f"- {item}" for item in insights])
    lines.extend(["", "## Top 5 Products by Revenue", ""])
    if not product_df.empty:
        top5 = product_df.head(5)[["product_name", "category", "units_sold", "net_revenue", "profit", "margin_pct"]]
        lines.append("| Product | Category | Units | Net Revenue | Profit | Margin % |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for _, r in top5.iterrows():
            lines.append(
                f"| {r['product_name']} | {r['category']} | {int(r['units_sold']):,} | "
                f"${r['net_revenue']:,.2f} | ${r['profit']:,.2f} | {r['margin_pct']:.2f}% |"
            )

    md_file.write_text("\n".join(lines), encoding="utf-8")
    return {"excel": excel_file, "markdown": md_file}
