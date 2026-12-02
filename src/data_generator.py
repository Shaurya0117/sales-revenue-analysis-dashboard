"""Synthetic multi-source retail sales data generator (CSV, Excel, and SQLite)."""

from __future__ import annotations

from contextlib import closing
import sqlite3
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


PRODUCTS_SPEC = [
    # product_id, product_name, category, sub_category, unit_price, unit_cost, popularity_weight
    ("PRD-101", "AeroBook Pro 15 Laptop", "Electronics", "Laptops", 1199.00, 790.00, 1.35),
    ("PRD-102", "SoundPulse ANC Headphones", "Electronics", "Audio", 249.00, 128.00, 2.20),
    ("PRD-103", "UltraView 27\" 4K Monitor", "Electronics", "Monitors", 429.00, 255.00, 1.45),
    ("PRD-104", "SmartWatch Apex Series 5", "Electronics", "Wearables", 319.00, 175.00, 1.85),
    ("PRD-105", "ErgoLift Standing Desk", "Furniture", "Desks", 549.00, 325.00, 1.15),
    ("PRD-106", "CloudMesh Ergonomic Chair", "Furniture", "Chairs", 389.00, 215.00, 1.55),
    ("PRD-107", "Nordic Oak Bookcase", "Furniture", "Storage", 279.00, 168.00, 0.90),
    ("PRD-108", "Modular Conference Table", "Furniture", "Tables", 799.00, 510.00, 0.55),
    ("PRD-109", "LaserJet Pro Multifunction", "Office Supplies", "Printers", 349.00, 225.00, 1.10),
    ("PRD-110", "Premium Paper & Binder Kit", "Office Supplies", "Stationery", 42.00, 18.00, 3.40),
    ("PRD-111", "DockStation USB-C Hub", "Office Supplies", "Accessories", 89.00, 39.00, 2.80),
    ("PRD-112", "Wireless Mechanical Keyboard", "Office Supplies", "Peripherals", 139.00, 68.00, 2.40),
    ("PRD-113", "Enterprise Cloud Suite (1Y)", "Software & Cloud", "SaaS", 599.00, 110.00, 1.25),
    ("PRD-114", "Endpoint Shield Security", "Software & Cloud", "Security", 189.00, 38.00, 1.90),
    ("PRD-115", "BI Analytics Seat License", "Software & Cloud", "Analytics", 299.00, 58.00, 1.40),
    ("PRD-116", "Thermal Label Printer", "Office Supplies", "Printers", 179.00, 102.00, 1.20),
]

REGIONS = ["North", "South", "East", "West", "Central"]
REGION_WEIGHTS = [0.25, 0.21, 0.23, 0.19, 0.12]

CHANNELS = ["Online Direct", "Retail Store", "B2B Wholesale", "Marketplace"]
CHANNEL_WEIGHTS = [0.36, 0.24, 0.22, 0.18]

SEGMENTS = ["Consumer", "Small Business", "Enterprise"]
SEGMENT_WEIGHTS = [0.48, 0.32, 0.20]

PAYMENT_METHODS = ["Credit Card", "UPI / Instant", "Wire Transfer", "Corporate Net-30"]


def build_products_df() -> pd.DataFrame:
    """Create the master product catalog DataFrame."""
    return pd.DataFrame(
        PRODUCTS_SPEC,
        columns=[
            "product_id",
            "product_name",
            "category",
            "sub_category",
            "unit_price",
            "unit_cost",
            "popularity_weight",
        ],
    )


def generate_sales_datasets(
    raw_dir: str | Path,
    n_orders: int = 16000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic sales orders, product catalog, and targets across CSV, Excel, and SQLite.

    Returns:
        (orders_df, products_df, targets_df)
    """
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    products_df = build_products_df()
    prod_probs = products_df["popularity_weight"].to_numpy()
    prod_probs = prod_probs / prod_probs.sum()

    # Date span: 24 months (2025-01-01 to 2026-11-30) with growth trend and Q4 seasonality
    all_dates = pd.date_range("2025-01-01", "2026-11-30", freq="D")
    day_idx = np.arange(len(all_dates))
    month_num = all_dates.month.to_numpy()
    seasonal = 1.0 + 0.18 * np.isin(month_num, [10, 11, 12]) + 0.08 * np.isin(month_num, [3, 6, 9])
    growth = 1.0 + 0.38 * (day_idx / len(all_dates))
    date_weights = seasonal * growth * np.where(all_dates.day_of_week < 5, 1.12, 0.82)
    date_weights = date_weights / date_weights.sum()

    chosen_dates = pd.to_datetime(rng.choice(all_dates, size=n_orders, p=date_weights))
    chosen_dates = pd.Series(chosen_dates).sort_values().reset_index(drop=True)

    prod_indices = rng.choice(len(products_df), size=n_orders, p=prod_probs)
    chosen_products = products_df.iloc[prod_indices].reset_index(drop=True)

    regions = rng.choice(REGIONS, size=n_orders, p=REGION_WEIGHTS)
    channels = rng.choice(CHANNELS, size=n_orders, p=CHANNEL_WEIGHTS)
    segments = rng.choice(SEGMENTS, size=n_orders, p=SEGMENT_WEIGHTS)

    # B2B Wholesale and Enterprise customers order larger quantities
    base_qty = rng.integers(1, 5, size=n_orders)
    b2b_boost = np.where((channels == "B2B Wholesale") | (segments == "Enterprise"), rng.integers(2, 9, size=n_orders), 1)
    quantity = np.where(chosen_products["category"].to_numpy() == "Software & Cloud", np.maximum(1, base_qty), base_qty * b2b_boost)

    # Discount levels vary by channel and Q4 promos
    is_q4 = chosen_dates.dt.month.isin([10, 11, 12]).to_numpy()
    discount_pct = np.where(
        channels == "B2B Wholesale",
        rng.choice([0.05, 0.10, 0.15, 0.20], size=n_orders, p=[0.25, 0.40, 0.25, 0.10]),
        rng.choice([0.00, 0.05, 0.10, 0.15], size=n_orders, p=[0.48, 0.27, 0.18, 0.07]),
    )
    discount_pct = np.clip(discount_pct + np.where(is_q4, 0.03, 0.0), 0.0, 0.25).round(2)

    unit_price = chosen_products["unit_price"].to_numpy()
    unit_cost = chosen_products["unit_cost"].to_numpy()

    gross_sales = np.round(unit_price * quantity, 2)
    net_revenue = np.round(gross_sales * (1.0 - discount_pct), 2)
    cogs = np.round(unit_cost * quantity, 2)
    profit = np.round(net_revenue - cogs, 2)

    # Realistic return flags (~3.8% overall, slightly higher on Marketplace & Electronics)
    return_prob = np.where(channels == "Marketplace", 0.055, 0.032)
    return_prob = np.where(chosen_products["category"].to_numpy() == "Software & Cloud", 0.015, return_prob)
    is_returned = rng.random(n_orders) < return_prob
    order_status = np.where(is_returned, "Returned", "Completed")

    # Payment method correlated with segment
    payment_method = np.where(
        segments == "Enterprise",
        rng.choice(["Corporate Net-30", "Wire Transfer", "Credit Card"], size=n_orders, p=[0.55, 0.30, 0.15]),
        rng.choice(["Credit Card", "UPI / Instant", "Wire Transfer"], size=n_orders, p=[0.52, 0.40, 0.08]),
    )

    customer_ids = [f"CUST-{cid:04d}" for cid in rng.integers(1001, 3401, size=n_orders)]
    order_ids = [f"ORD-{20250000 + i + 1}" for i in range(n_orders)]

    orders_df = pd.DataFrame(
        {
            "order_id": order_ids,
            "order_date": chosen_dates.dt.strftime("%Y-%m-%d"),
            "customer_id": customer_ids,
            "customer_segment": segments,
            "region": regions,
            "sales_channel": channels,
            "payment_method": payment_method,
            "product_id": chosen_products["product_id"].to_numpy(),
            "quantity": quantity,
            "unit_price": unit_price,
            "discount_pct": discount_pct,
            "gross_sales": gross_sales,
            "net_revenue": net_revenue,
            "cogs": cogs,
            "profit": profit,
            "order_status": order_status,
        }
    )

    # Monthly regional targets (~2% stretch above realized seasonal baseline)
    completed = orders_df[orders_df["order_status"] == "Completed"].copy()
    completed["year_month"] = pd.to_datetime(completed["order_date"]).dt.to_period("M").astype(str)
    actual_monthly = (
        completed.groupby(["year_month", "region"], as_index=False)["net_revenue"]
        .sum()
        .rename(columns={"net_revenue": "actual_revenue"})
    )
    target_noise = rng.uniform(0.95, 1.09, size=len(actual_monthly))
    actual_monthly["revenue_target"] = np.round(actual_monthly["actual_revenue"] * target_noise, 2)
    targets_df = actual_monthly[["year_month", "region", "revenue_target"]].copy()

    # Export 1: CSV orders feed
    orders_df.to_csv(raw_path / "sales_orders.csv", index=False)

    # Export 2: Excel multi-sheet workbook (Catalog + Targets)
    excel_path = raw_path / "product_catalog.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        products_df.drop(columns=["popularity_weight"]).to_excel(writer, sheet_name="products", index=False)
        targets_df.to_excel(writer, sheet_name="monthly_targets", index=False)

    # Export 3: SQLite warehouse database
    db_path = raw_path / "sales_warehouse.db"
    if db_path.exists():
        db_path.unlink()
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            orders_df.to_sql("sales_orders", conn, index=False, if_exists="replace")
            products_df.drop(columns=["popularity_weight"]).to_sql("products", conn, index=False, if_exists="replace")
            targets_df.to_sql("monthly_targets", conn, index=False, if_exists="replace")

    return orders_df, products_df.drop(columns=["popularity_weight"]), targets_df
