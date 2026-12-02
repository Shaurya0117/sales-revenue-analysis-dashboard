"""Unified ingestion layer supporting CSV, Excel (.xlsx), and SQLite database sources."""

from __future__ import annotations

from contextlib import closing
import io
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Tuple

import numpy as np
import pandas as pd


REQUIRED_ENRICHED_COLS = [
    "order_id",
    "order_date",
    "region",
    "sales_channel",
    "customer_segment",
    "product_name",
    "category",
    "sub_category",
    "quantity",
    "gross_sales",
    "net_revenue",
    "cogs",
    "profit",
    "order_status",
]


def _normalize_sales_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize uploaded or external sales tables into the dashboard canonical schema."""
    out = df.copy()
    col_map: Dict[str, str] = {}
    lower_cols = {c.lower().strip(): c for c in out.columns}

    aliases = {
        "order_id": ["order_id", "order id", "invoice_id", "invoice", "txn_id", "id"],
        "order_date": ["order_date", "order date", "date", "txn_date", "invoice_date", "sales_date"],
        "customer_id": ["customer_id", "customer id", "cust_id", "client_id"],
        "customer_segment": ["customer_segment", "segment", "customer segment", "tier"],
        "region": ["region", "territory", "market", "area", "zone", "country"],
        "sales_channel": ["sales_channel", "channel", "sales channel", "source", "platform"],
        "product_id": ["product_id", "product id", "sku", "item_id"],
        "product_name": ["product_name", "product name", "product", "item", "item_name"],
        "category": ["category", "product_category", "dept", "department"],
        "sub_category": ["sub_category", "sub-category", "subcategory", "sub category"],
        "quantity": ["quantity", "qty", "units", "units_sold"],
        "unit_price": ["unit_price", "price", "unit price"],
        "discount_pct": ["discount_pct", "discount", "discount_rate"],
        "gross_sales": ["gross_sales", "gross sales", "sales", "gross_amount"],
        "net_revenue": ["net_revenue", "revenue", "net revenue", "total_sales", "amount", "sales"],
        "cogs": ["cogs", "cost", "total_cost"],
        "profit": ["profit", "net_profit", "margin", "gross_profit"],
        "order_status": ["order_status", "status", "state"],
    }

    for canonical, candidates in aliases.items():
        if canonical in out.columns:
            continue
        for cand in candidates:
            if cand in lower_cols and lower_cols[cand] not in col_map:
                col_map[lower_cols[cand]] = canonical
                break

    if col_map:
        out = out.rename(columns=col_map)

    if "order_date" in out.columns:
        out["order_date"] = pd.to_datetime(out["order_date"], errors="coerce")
        out = out.dropna(subset=["order_date"]).copy()
    else:
        raise ValueError("Dataset must include a date column (e.g., 'order_date' or 'date').")

    if "net_revenue" not in out.columns:
        if "gross_sales" in out.columns:
            out["net_revenue"] = pd.to_numeric(out["gross_sales"], errors="coerce").fillna(0.0)
        elif "unit_price" in out.columns and "quantity" in out.columns:
            out["net_revenue"] = (
                pd.to_numeric(out["unit_price"], errors="coerce").fillna(0.0)
                * pd.to_numeric(out["quantity"], errors="coerce").fillna(1.0)
            )
        else:
            raise ValueError("Dataset must include a revenue/sales column (e.g., 'net_revenue' or 'sales').")

    out["net_revenue"] = pd.to_numeric(out["net_revenue"], errors="coerce").fillna(0.0)
    if "gross_sales" not in out.columns:
        out["gross_sales"] = out["net_revenue"]
    else:
        out["gross_sales"] = pd.to_numeric(out["gross_sales"], errors="coerce").fillna(out["net_revenue"])

    if "quantity" not in out.columns:
        out["quantity"] = 1
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce").fillna(1).astype(int)

    if "profit" not in out.columns:
        if "cogs" in out.columns:
            out["cogs"] = pd.to_numeric(out["cogs"], errors="coerce").fillna(out["net_revenue"] * 0.65)
            out["profit"] = out["net_revenue"] - out["cogs"]
        else:
            out["cogs"] = np.round(out["net_revenue"] * 0.62, 2)
            out["profit"] = np.round(out["net_revenue"] - out["cogs"], 2)
    else:
        out["profit"] = pd.to_numeric(out["profit"], errors="coerce").fillna(0.0)
        if "cogs" not in out.columns:
            out["cogs"] = np.round(out["net_revenue"] - out["profit"], 2)

    defaults = {
        "order_id": [f"ORD-{i+1}" for i in range(len(out))],
        "customer_id": "CUST-UNKNOWN",
        "customer_segment": "General",
        "region": "National",
        "sales_channel": "Direct",
        "product_id": "PRD-000",
        "product_name": "Standard Item",
        "category": "General",
        "sub_category": "General",
        "discount_pct": 0.0,
        "order_status": "Completed",
    }
    for col, default_val in defaults.items():
        if col not in out.columns:
            out[col] = default_val

    out["year_month"] = out["order_date"].dt.to_period("M").astype(str)
    out["quarter"] = out["order_date"].dt.to_period("Q").astype(str)
    return out


def load_from_csv(csv_path: str | Path, products_excel_path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load orders from CSV and optionally enrich with product catalog from Excel."""
    orders = pd.read_csv(csv_path)
    if products_excel_path and Path(products_excel_path).exists():
        products = pd.read_excel(products_excel_path, sheet_name="products")
        if "product_id" in orders.columns and "product_id" in products.columns:
            overlap = [c for c in ["product_name", "category", "sub_category", "unit_price", "unit_cost"] if c in orders.columns and c in products.columns]
            products_clean = products.drop(columns=[c for c in overlap if c != "unit_cost"], errors="ignore")
            orders = orders.merge(products_clean, on="product_id", how="left")
    return _normalize_sales_schema(orders)


def load_from_excel(excel_path: str | Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load sales or catalog tables from an Excel workbook."""
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    return _normalize_sales_schema(df)


def load_from_sqlite(
    db_path: str | Path,
    query: str = """
        SELECT
            o.*,
            p.product_name,
            p.category,
            p.sub_category,
            p.unit_cost
        FROM sales_orders o
        LEFT JOIN products p ON o.product_id = p.product_id
    """,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load sales orders and monthly targets directly from a SQLite warehouse."""
    with closing(sqlite3.connect(db_path)) as conn:
        sales_df = pd.read_sql_query(query, conn)
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table'", conn
        )["name"].tolist()
        if "monthly_targets" in tables:
            targets_df = pd.read_sql_query("SELECT * FROM monthly_targets", conn)
        else:
            targets_df = pd.DataFrame(columns=["year_month", "region", "revenue_target"])
    return _normalize_sales_schema(sales_df), targets_df


def load_multi_source(raw_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Demonstrate true multi-source ingestion: orders from CSV, catalog & targets from Excel, verified against SQLite."""
    raw_path = Path(raw_dir)
    csv_orders = pd.read_csv(raw_path / "sales_orders.csv")
    excel_products = pd.read_excel(raw_path / "product_catalog.xlsx", sheet_name="products")
    excel_targets = pd.read_excel(raw_path / "product_catalog.xlsx", sheet_name="monthly_targets")

    with closing(sqlite3.connect(raw_path / "sales_warehouse.db")) as conn:
        db_order_count = pd.read_sql_query("SELECT COUNT(*) AS cnt FROM sales_orders", conn).iloc[0]["cnt"]

    merged = csv_orders.merge(excel_products[["product_id", "product_name", "category", "sub_category", "unit_cost"]], on="product_id", how="left")
    normalized = _normalize_sales_schema(merged)
    metadata = {
        "csv_rows": len(csv_orders),
        "excel_products": len(excel_products),
        "excel_targets": len(excel_targets),
        "sqlite_rows": int(db_order_count),
    }
    return normalized, excel_targets, metadata


def load_uploaded_file(uploaded_file: BinaryIO, filename: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest user-uploaded CSV, Excel (.xlsx/.xls), or SQLite (.db/.sqlite) file in Streamlit."""
    suffix = Path(filename).suffix.lower()
    raw_bytes = uploaded_file.read()

    if suffix == ".csv":
        df = pd.read_csv(io.BytesIO(raw_bytes))
        return _normalize_sales_schema(df), pd.DataFrame(columns=["year_month", "region", "revenue_target"])

    if suffix in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(io.BytesIO(raw_bytes))
        sheet = "sales_orders" if "sales_orders" in xl.sheet_names else xl.sheet_names[0]
        df = pd.read_excel(xl, sheet_name=sheet)
        targets = pd.read_excel(xl, sheet_name="monthly_targets") if "monthly_targets" in xl.sheet_names else pd.DataFrame(columns=["year_month", "region", "revenue_target"])
        return _normalize_sales_schema(df), targets

    if suffix in {".db", ".sqlite", ".sqlite3"}:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        try:
            with closing(sqlite3.connect(tmp_path)) as conn:
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)["name"].tolist()
                if "sales_orders" in tables and "products" in tables:
                    return load_from_sqlite(tmp_path)
                main_table = tables[0]
                df = pd.read_sql_query(f'SELECT * FROM "{main_table}"', conn)
                return _normalize_sales_schema(df), pd.DataFrame(columns=["year_month", "region", "revenue_target"])
        finally:
            tmp_path.unlink(missing_ok=True)

    raise ValueError(f"Unsupported file format '{suffix}'. Please upload CSV, Excel (.xlsx), or SQLite (.db).")
