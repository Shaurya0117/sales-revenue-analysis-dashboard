"""Publication-grade 300-DPI Matplotlib charts for the Sales & Revenue Analysis Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def _currency_fmt(x: float, _pos: int) -> str:
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.1f}M"
    if abs(x) >= 1_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:,.0f}"


def generate_sales_charts(
    df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    product_df: pd.DataFrame,
    category_df: pd.DataFrame,
    figures_dir: str | Path,
) -> List[Path]:
    """Create 4 high-resolution analytical PNGs in figures_dir."""
    fig_path = Path(figures_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Monthly Revenue vs Target + Margin %
    fig, ax1 = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(monthly_df))
    bars = ax1.bar(x, monthly_df["net_revenue"], width=0.62, color="#1f4e78", alpha=0.88, label="Actual Net Revenue")
    if monthly_df["revenue_target"].sum() > 0:
        ax1.plot(x, monthly_df["revenue_target"], color="#e67e22", marker="o", linewidth=2.2, linestyle="--", label="Revenue Target")
    ax1.plot(x, monthly_df["rolling_3m_revenue"], color="#2ecc71", linewidth=2.4, label="3-Month Rolling Avg")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(_currency_fmt))
    ax1.set_xticks(x)
    ax1.set_xticklabels(monthly_df["year_month"], rotation=45, ha="right", fontsize=8.5)
    ax1.set_ylabel("Net Revenue ($)", fontweight="bold")
    ax1.set_title("Monthly Revenue Performance vs. Target & Gross Margin %", fontsize=13, fontweight="bold", pad=14)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, monthly_df["margin_pct"], color="#8e44ad", marker="s", markersize=4.5, linewidth=1.8, label="Gross Margin %")
    ax2.set_ylabel("Gross Margin (%)", color="#8e44ad", fontweight="bold")
    ax2.set_ylim(0, max(60.0, float(monthly_df["margin_pct"].max()) * 1.25))
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    p1 = fig_path / "01_revenue_profit_trend.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2. Top 10 Products Pareto Chart
    top10 = product_df.head(10).copy()
    fig, ax1 = plt.subplots(figsize=(11.5, 5.8))
    y_pos = np.arange(len(top10))
    colors = plt.cm.Blues(np.linspace(0.85, 0.40, len(top10)))
    ax1.barh(y_pos, top10["net_revenue"], color=colors, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top10["product_name"], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.xaxis.set_major_formatter(mtick.FuncFormatter(_currency_fmt))
    ax1.set_xlabel("Net Revenue ($)", fontweight="bold")
    ax1.set_title("Top 10 Performing Products (Revenue & Gross Margin %)", fontsize=13, fontweight="bold", pad=12)

    for idx, row in top10.iterrows():
        ax1.text(
            row["net_revenue"] * 1.01,
            idx,
            f"${row['net_revenue']:,.0f} ({row['margin_pct']:.1f}% margin)",
            va="center",
            fontsize=8.5,
            color="#222222",
        )
    ax1.set_xlim(0, float(top10["net_revenue"].max()) * 1.32)
    fig.tight_layout()
    p2 = fig_path / "02_top_products_pareto.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(p2)

    # 3. Region x Channel Revenue Heatmap
    completed = df[df["order_status"] != "Returned"]
    pivot = completed.pivot_table(index="region", columns="sales_channel", values="net_revenue", aggfunc="sum", fill_value=0.0)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    im = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10, fontweight="bold")
    ax.set_title("Net Revenue Matrix: Region x Sales Channel", fontsize=13, fontweight="bold", pad=12)
    ax.grid(False)

    max_val = pivot.values.max() if pivot.values.size else 1.0
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            txt_color = "white" if val > max_val * 0.58 else "#111111"
            ax.text(j, i, f"${val / 1_000:,.0f}K", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.ax.yaxis.set_major_formatter(mtick.FuncFormatter(_currency_fmt))
    fig.tight_layout()
    p3 = fig_path / "03_channel_region_heatmap.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # 4. Category Revenue vs Profit Comparison
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 5.0))
    cat_sorted = category_df.sort_values("net_revenue", ascending=False).reset_index(drop=True)
    x_cat = np.arange(len(cat_sorted))
    w = 0.36
    ax_l.bar(x_cat - w / 2, cat_sorted["net_revenue"], width=w, color="#1b6ca8", label="Net Revenue")
    ax_l.bar(x_cat + w / 2, cat_sorted["profit"], width=w, color="#27ae60", label="Gross Profit")
    ax_l.set_xticks(x_cat)
    ax_l.set_xticklabels(cat_sorted["category"], rotation=15, ha="right", fontsize=9.5)
    ax_l.yaxis.set_major_formatter(mtick.FuncFormatter(_currency_fmt))
    ax_l.set_title("Revenue & Profit by Category", fontsize=12, fontweight="bold")
    ax_l.legend()

    seg_df = (
        completed.groupby("customer_segment", as_index=False)["net_revenue"]
        .sum()
        .sort_values("net_revenue", ascending=False)
    )
    ax_r.pie(
        seg_df["net_revenue"],
        labels=seg_df["customer_segment"],
        autopct="%1.1f%%",
        startangle=135,
        colors=["#2c7bb6", "#00a6ca", "#fdae61"],
        wedgeprops={"width": 0.48, "edgecolor": "white"},
        textprops={"fontsize": 10, "fontweight": "bold"},
    )
    ax_r.set_title("Revenue Mix by Customer Segment", fontsize=12, fontweight="bold")

    fig.tight_layout()
    p4 = fig_path / "04_category_performance_mix.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    return saved
